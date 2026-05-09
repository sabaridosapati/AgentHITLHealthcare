"""
LangGraph Agent with:
  1. Tool Failure Recovery  — Reflection/Retry loop (up to MAX_RETRIES attempts)
  2. Human-in-the-Loop Gate — pauses before any destructive MCP tool call

Graph topology
──────────────
START ──► agent ──► [route_after_agent]
                         │ non-destructive tool call
                         ▼
                       tools ──► [route_after_tools]
                         │ error + retries left        │ success / retries exhausted
                         ▼                             ▼
                       reflect ──────────────────► agent
                         │ destructive tool call
                         ▼
                      hitl_gate ──► [route_after_hitl]
                         │ approved                │ rejected
                         ▼                         ▼
                       tools                     reject ──► agent
                         │
                         ▼
                      [route_after_tools] (same error logic as above)
"""

import json
from typing import Annotated, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from mcp_tools import ALL_TOOLS, DESTRUCTIVE_TOOLS

# ── Constants ─────────────────────────────────────────────────────────────────

MAX_RETRIES = 3

SYSTEM_PROMPT = """You are a helpful assistant with access to a file system and a database.

Available tools
  READ-ONLY  : read_file(path), search_files(query), db_query(table, record_id?)
  DESTRUCTIVE: write_file(path, content), delete_file(path),
               db_update(table, record_id, updates), db_delete(table, record_id)

Destructive tools always require explicit human approval before they run.

Recovery rules when a tool returns an error
  • FileNotFoundError  → call search_files(query) to locate the correct path, then retry
  • RecordNotFoundError→ call db_query(table) (no record_id) to list available IDs, then retry
  • TableNotFoundError → available tables are 'users' and 'orders'
  • Never repeat the exact same failing call."""


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:       Annotated[list[BaseMessage], add_messages]
    retry_count:    int           # cumulative retries in this run
    pending_action: dict | None   # set by hitl_gate, consumed by route_after_hitl


# ── LLM ──────────────────────────────────────────────────────────────────────

_llm = ChatAnthropic(model="claude-opus-4-7", temperature=0)
_llm_with_tools = _llm.bind_tools(ALL_TOOLS)


# ── Nodes ─────────────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> AgentState:
    """Core reasoning step — the LLM decides what to do next."""
    msgs = state["messages"]
    # Prepend system prompt once
    if not any(isinstance(m, SystemMessage) for m in msgs):
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + list(msgs)
    response = _llm_with_tools.invoke(msgs)
    return {"messages": [response], "pending_action": None}


def hitl_gate_node(state: AgentState) -> AgentState:
    """
    Human-in-the-Loop gate.
    Finds the first destructive tool call in the latest AIMessage,
    prints a summary, and blocks on user input.
    """
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return state

    for tc in last.tool_calls:
        if tc["name"] in DESTRUCTIVE_TOOLS:
            desc = _describe_action(tc["name"], tc["args"])
            _divider()
            print("⚠️   HUMAN APPROVAL REQUIRED")
            _divider()
            print(f"  Tool  : {tc['name']}")
            print(f"  Action: {desc}")
            print(f"  Args  :\n{json.dumps(tc['args'], indent=6)}")
            _divider()
            raw     = input("  Approve this action? (yes / no): ").strip().lower()
            approved = raw in ("yes", "y")
            print(f"  → {'✅  Approved' if approved else '❌  Rejected'}")
            _divider()
            return {
                "pending_action": {
                    "tool_name": tc["name"],
                    "tool_id":   tc["id"],
                    "approved":  approved,
                }
            }
    return state


def rejection_node(state: AgentState) -> AgentState:
    """
    Inject ToolMessages for every pending tool call so the conversation
    remains valid (every tool_call_id must have a matching ToolMessage).
    """
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        return state

    tool_msgs = []
    for tc in last.tool_calls:
        if tc["name"] in DESTRUCTIVE_TOOLS:
            body = {"status": "rejected",
                    "message": f"'{tc['name']}' was REJECTED by the user. "
                               "Do NOT retry this destructive action. "
                               "Inform the user and suggest read-only alternatives."}
        else:
            body = {"status": "skipped",
                    "message": f"'{tc['name']}' was skipped because the batch was rejected."}
        tool_msgs.append(ToolMessage(content=json.dumps(body), tool_call_id=tc["id"]))

    return {"messages": tool_msgs, "pending_action": None}


def reflect_node(state: AgentState) -> AgentState:
    """
    Reflection step after a tool error.
    Extracts the error text from the most recent ToolMessages and injects
    a HumanMessage that nudges the agent to try a different strategy.
    """
    msgs         = state["messages"]
    retry_count  = state.get("retry_count", 0)
    errors: list[str] = []

    for msg in reversed(msgs):
        if isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if data.get("status") == "error":
                    errors.append(data.get("error", "Unknown error"))
            except Exception:
                pass
        elif isinstance(msg, AIMessage):
            break   # only inspect the last tool batch

    error_lines = "\n".join(f"  • {e}" for e in errors) or "  • Unknown error"

    nudge = HumanMessage(content=(
        f"[Reflection — attempt {retry_count + 1} of {MAX_RETRIES}]\n\n"
        f"Your last tool call(s) failed:\n{error_lines}\n\n"
        "Diagnose the failure and choose a DIFFERENT strategy:\n"
        "  - File not found?    → call search_files() with a keyword, then use the returned path\n"
        "  - Record not found?  → call db_query(table) without record_id to list all IDs\n"
        "  - Wrong table name?  → valid tables are 'users' and 'orders'\n\n"
        "Do NOT repeat the exact same failing tool call."
    ))
    return {"messages": [nudge], "retry_count": retry_count + 1}


# ── Routers ───────────────────────────────────────────────────────────────────

def route_after_agent(state: AgentState) -> Literal["hitl_gate", "tools", "end"]:
    """Branch on whether tool calls exist and whether any are destructive."""
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return "end"
    if any(tc["name"] in DESTRUCTIVE_TOOLS for tc in last.tool_calls):
        return "hitl_gate"
    return "tools"


def route_after_hitl(state: AgentState) -> Literal["tools", "reject"]:
    pending = state.get("pending_action") or {}
    return "tools" if pending.get("approved") else "reject"


def route_after_tools(state: AgentState) -> Literal["reflect", "agent"]:
    """
    Scan the most recent ToolMessage batch for errors.
    If an error is found AND we have retries left, go to reflect; otherwise agent.
    """
    msgs        = state["messages"]
    retry_count = state.get("retry_count", 0)

    if retry_count >= MAX_RETRIES:
        return "agent"   # retries exhausted — let the agent report failure

    for msg in reversed(msgs):
        if isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if data.get("status") == "error":
                    return "reflect"
            except Exception:
                pass
        elif isinstance(msg, AIMessage):
            break

    return "agent"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("agent",    agent_node)
    builder.add_node("hitl_gate", hitl_gate_node)
    builder.add_node("tools",    ToolNode(ALL_TOOLS))
    builder.add_node("reflect",  reflect_node)
    builder.add_node("reject",   rejection_node)

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent", route_after_agent,
        {"hitl_gate": "hitl_gate", "tools": "tools", "end": END},
    )
    builder.add_conditional_edges(
        "hitl_gate", route_after_hitl,
        {"tools": "tools", "reject": "reject"},
    )
    builder.add_edge("reject", "agent")

    builder.add_conditional_edges(
        "tools", route_after_tools,
        {"reflect": "reflect", "agent": "agent"},
    )
    builder.add_edge("reflect", "agent")

    return builder.compile()


# ── Runner ────────────────────────────────────────────────────────────────────

def run_agent(user_input: str) -> AgentState:
    graph = build_graph()
    initial: AgentState = {
        "messages":       [HumanMessage(content=user_input)],
        "retry_count":    0,
        "pending_action": None,
    }
    print(f"\n{'='*60}")
    print(f"  USER: {user_input}")
    print(f"{'='*60}")

    final = graph.invoke(initial)

    for msg in reversed(final["messages"]):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            print(f"\n  ASSISTANT: {msg.content}\n")
            break

    return final


# ── Helpers ───────────────────────────────────────────────────────────────────

def _divider():
    print("─" * 60)


def _describe_action(name: str, args: dict) -> str:
    if name == "delete_file":
        return f"Permanently delete file  '{args.get('path')}'"
    if name == "write_file":
        return (f"Write {len(str(args.get('content', '')))} bytes "
                f"→ '{args.get('path')}'")
    if name == "db_update":
        return (f"Update record '{args.get('record_id')}' "
                f"in '{args.get('table')}' with {args.get('updates')}")
    if name == "db_delete":
        return (f"Permanently delete record '{args.get('record_id')}' "
                f"from table '{args.get('table')}'")
    return str(args)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  SCENARIO 1 — Tool failure recovery")
    print("  Agent asked for a wrong path → reflection → search → retry")
    print("="*60)
    run_agent("Read the file at /home/user/quarterly_report.txt")

    print("\n" + "="*60)
    print("  SCENARIO 2 — HITL gate (file deletion)")
    print("  Agent will need human approval before deleting")
    print("="*60)
    run_agent("Delete the file /home/user/notes.md")

    print("\n" + "="*60)
    print("  SCENARIO 3 — HITL gate (database update)")
    print("  Agent will need human approval before modifying a DB record")
    print("="*60)
    run_agent("Update user 2's role to 'admin' in the database")

    print("\n" + "="*60)
    print("  SCENARIO 4 — Clean read (no errors, no HITL)")
    print("="*60)
    run_agent("Show me all orders in the database")
