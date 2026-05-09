"""
Mock MCP (Model Context Protocol) Server
Simulates a file system and a relational database with tools the agent can call.
"""

import json
from langchain_core.tools import tool

# ── Mock state ────────────────────────────────────────────────────────────────

MOCK_FILESYSTEM: dict[str, str] = {
    "/home/user/report.txt":   "Q4 2024 Sales Report\nTotal Revenue: $1.2M\nGrowth: 15%",
    "/home/user/config.json":  json.dumps({"db_host": "localhost", "db_port": 5432, "debug": False}),
    "/var/log/app.log":        "2024-01-01 10:00 INFO  Server started\n2024-01-01 10:05 ERROR Connection timeout",
    "/home/user/notes.md":     "# Project Notes\n- Complete Q4 report\n- Review DB config",
}

MOCK_DATABASE: dict[str, dict] = {
    "users": {
        "1": {"name": "Alice",   "email": "alice@example.com",   "role": "admin"},
        "2": {"name": "Bob",     "email": "bob@example.com",     "role": "user"},
        "3": {"name": "Charlie", "email": "charlie@example.com", "role": "user"},
    },
    "orders": {
        "101": {"user_id": "1", "product": "Widget A", "amount": 99.99,  "status": "completed"},
        "102": {"user_id": "2", "product": "Widget B", "amount": 49.99,  "status": "pending"},
        "103": {"user_id": "1", "product": "Widget C", "amount": 149.99, "status": "processing"},
    },
}

# ── File-system tools ─────────────────────────────────────────────────────────

@tool
def read_file(path: str) -> str:
    """Read the contents of a file at the given absolute path."""
    if path in MOCK_FILESYSTEM:
        return json.dumps({"status": "success", "path": path, "content": MOCK_FILESYSTEM[path]})
    return json.dumps({
        "status": "error",
        "error": f"FileNotFoundError: No file at '{path}'. "
                 "Tip: use search_files() to discover the correct path.",
    })


@tool
def search_files(query: str) -> str:
    """Search for files whose path or content contains *query*. Returns matching paths."""
    hits = [
        {"path": p, "preview": c[:80] + ("…" if len(c) > 80 else "")}
        for p, c in MOCK_FILESYSTEM.items()
        if query.lower() in p.lower() or query.lower() in c.lower()
    ]
    if hits:
        return json.dumps({"status": "success", "count": len(hits), "matches": hits})
    return json.dumps({"status": "error", "error": f"No files found matching '{query}'."})


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a file. [DESTRUCTIVE]"""
    MOCK_FILESYSTEM[path] = content
    return json.dumps({"status": "success", "message": f"Wrote {len(content)} bytes to '{path}'."})


@tool
def delete_file(path: str) -> str:
    """Permanently delete a file. Cannot be undone. [DESTRUCTIVE]"""
    if path not in MOCK_FILESYSTEM:
        return json.dumps({"status": "error", "error": f"FileNotFoundError: '{path}' does not exist."})
    del MOCK_FILESYSTEM[path]
    return json.dumps({"status": "success", "message": f"'{path}' permanently deleted."})


# ── Database tools ────────────────────────────────────────────────────────────

@tool
def db_query(table: str, record_id: str = "") -> str:
    """Query the database. Omit record_id to list all rows in a table."""
    if table not in MOCK_DATABASE:
        return json.dumps({
            "status": "error",
            "error": f"TableNotFoundError: '{table}' does not exist. "
                     f"Available tables: {list(MOCK_DATABASE.keys())}",
        })
    if record_id:
        if record_id not in MOCK_DATABASE[table]:
            return json.dumps({
                "status": "error",
                "error": f"RecordNotFoundError: record '{record_id}' not in '{table}'. "
                         f"Known IDs: {list(MOCK_DATABASE[table].keys())}",
            })
        return json.dumps({"status": "success", "record_id": record_id,
                           "data": MOCK_DATABASE[table][record_id]})
    return json.dumps({"status": "success", "table": table,
                       "count": len(MOCK_DATABASE[table]), "data": MOCK_DATABASE[table]})


@tool
def db_update(table: str, record_id: str, updates: dict) -> str:
    """Update fields on a database record. [DESTRUCTIVE]"""
    if table not in MOCK_DATABASE:
        return json.dumps({"status": "error", "error": f"TableNotFoundError: '{table}'."})
    if record_id not in MOCK_DATABASE[table]:
        return json.dumps({"status": "error",
                           "error": f"RecordNotFoundError: '{record_id}' in '{table}'."})
    old = dict(MOCK_DATABASE[table][record_id])
    MOCK_DATABASE[table][record_id].update(updates)
    return json.dumps({"status": "success",
                       "message": f"Updated record '{record_id}' in '{table}'.",
                       "before": old, "after": MOCK_DATABASE[table][record_id]})


@tool
def db_delete(table: str, record_id: str) -> str:
    """Permanently delete a record from the database. Cannot be undone. [DESTRUCTIVE]"""
    if table not in MOCK_DATABASE:
        return json.dumps({"status": "error", "error": f"TableNotFoundError: '{table}'."})
    if record_id not in MOCK_DATABASE[table]:
        return json.dumps({"status": "error",
                           "error": f"RecordNotFoundError: '{record_id}' in '{table}'."})
    deleted = MOCK_DATABASE[table].pop(record_id)
    return json.dumps({"status": "success",
                       "message": f"Record '{record_id}' deleted from '{table}'.",
                       "deleted": deleted})


# ── Exports ───────────────────────────────────────────────────────────────────

ALL_TOOLS = [read_file, search_files, write_file, delete_file, db_query, db_update, db_delete]

DESTRUCTIVE_TOOLS = {"write_file", "delete_file", "db_update", "db_delete"}
