# LangGraph Agent with MCP Tool Recovery and HITL Gate

A LangGraph agent that connects to a mock MCP (Model Context Protocol) server simulating a file system and database. The agent handles tool failures gracefully and requires human approval before executing destructive operations.

---

## Features

| Feature | Description |
|---|---|
| **Tool Failure Recovery** | Reflection/Retry loop — on error, the agent reasons about the failure and tries an alternative strategy (e.g. searches for a file instead of failing on a wrong path) |
| **Human-in-the-Loop Gate** | Pauses before any destructive action (file delete/write, DB update/delete) and waits for explicit human approval |
| **Mock MCP Server** | In-memory file system and relational database exposed as LangChain tools |

---

## Project Structure

```
Assign2/
├── agent.py          # LangGraph agent — graph definition, nodes, routers, demo runner
├── mcp_tools.py      # Mock MCP server — file system and database tools
├── requirements.txt  # Python dependencies
└── README.md
```

---

## Architecture

### Graph Topology

```
START ──► agent ──► route_after_agent
                         │
              ┌──────────┼──────────────┐
              │ destructive             │ read-only      │ no tool call
              ▼ tool call               ▼                ▼
          hitl_gate                   tools            END
              │
       ┌──────┴──────┐
       │ approved     │ rejected
       ▼              ▼
     tools          reject ──► agent
       │
  route_after_tools
       │
  ┌────┴────┐
  │ error    │ success
  ▼          ▼
reflect     agent
  │
  ▼
agent  (retry with alternative strategy)
```

### Nodes

| Node | Role |
|---|---|
| `agent` | LLM reasoning step — decides which tool to call or produces a final answer |
| `hitl_gate` | Prints a human-readable action summary and blocks on `yes/no` input |
| `tools` | LangGraph `ToolNode` — executes the tool calls from the last `AIMessage` |
| `reflect` | Extracts error text and injects a guidance message so the agent tries a different path |
| `reject` | Injects `ToolMessage` rejections so the conversation remains structurally valid |

### State Fields

```python
class AgentState(TypedDict):
    messages:       list[BaseMessage]  # full conversation + tool results
    retry_count:    int                # cumulative retries this run (max 3)
    pending_action: dict | None        # destructive action awaiting HITL decision
```

---

## Mock MCP Server

### File System (`MOCK_FILESYSTEM`)

| Path | Contents |
|---|---|
| `/home/user/report.txt` | Q4 2024 sales report |
| `/home/user/config.json` | Database connection config |
| `/var/log/app.log` | Application logs |
| `/home/user/notes.md` | Project notes |

### Database (`MOCK_DATABASE`)

| Table | Records |
|---|---|
| `users` | IDs 1 (Alice/admin), 2 (Bob/user), 3 (Charlie/user) |
| `orders` | IDs 101, 102, 103 with product and status info |

### Available Tools

| Tool | Type | Description |
|---|---|---|
| `read_file(path)` | Read-only | Read file contents by absolute path |
| `search_files(query)` | Read-only | Search files by path or content keyword |
| `write_file(path, content)` | **Destructive** | Create or overwrite a file |
| `delete_file(path)` | **Destructive** | Permanently delete a file |
| `db_query(table, record_id?)` | Read-only | Query a table or a specific record |
| `db_update(table, record_id, updates)` | **Destructive** | Update fields on a record |
| `db_delete(table, record_id)` | **Destructive** | Permanently delete a record |

---

## Setup

### Prerequisites

- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)

### Install

```bash
pip install -r requirements.txt
```

### Configure

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Run

```bash
python agent.py
```

The demo runs four scenarios automatically:

| Scenario | What it tests |
|---|---|
| `Read /home/user/quarterly_report.txt` | Wrong path → reflection → `search_files` → correct path |
| `Delete /home/user/notes.md` | HITL gate — type `yes` or `no` |
| `Update user 2's role to admin` | HITL gate — type `yes` or `no` |
| `Show me all orders` | Clean read-only path, no errors, no HITL |

### Example output — Tool Failure Recovery

```
============================================================
  USER: Read the file at /home/user/quarterly_report.txt
============================================================

[Reflection — attempt 1 of 3]
Your last tool call(s) failed:
  • FileNotFoundError: No file at '/home/user/quarterly_report.txt'.
    Tip: use search_files() to discover the correct path.

Diagnose the failure and choose a DIFFERENT strategy:
  - File not found? → call search_files() with a keyword, then use the returned path
  ...

  ASSISTANT: I found the file at /home/user/report.txt. Here are the contents:
  Q4 2024 Sales Report — Total Revenue: $1.2M, Growth: 15%
```

### Example output — HITL Gate

```
============================================================
  USER: Delete the file /home/user/notes.md
============================================================
────────────────────────────────────────────────────────────
⚠️   HUMAN APPROVAL REQUIRED
────────────────────────────────────────────────────────────
  Tool  : delete_file
  Action: Permanently delete file  '/home/user/notes.md'
  Args  :
        {
              "path": "/home/user/notes.md"
        }
────────────────────────────────────────────────────────────
  Approve this action? (yes / no): no
  → ❌  Rejected

  ASSISTANT: The deletion was not approved. The file /home/user/notes.md
  has not been removed. Let me know if you'd like to do something else.
```

---

## Extending the Agent

**Add a new tool** — define it in `mcp_tools.py` with `@tool`, add it to `ALL_TOOLS`, and add it to `DESTRUCTIVE_TOOLS` if it modifies state.

**Change retry limit** — edit `MAX_RETRIES` at the top of `agent.py`.

**Swap the LLM** — change the model string in `agent.py`:
```python
_llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
```

**Connect a real MCP server** — replace the `@tool` functions in `mcp_tools.py` with calls to your actual MCP client.
