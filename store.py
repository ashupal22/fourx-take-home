"""Conversations on disk, in SQLite (conversations.db).

Every message is one row, written and committed the moment it exists, in a
provider-neutral format:

    {"role": "user", "content": "post invoice-01"}
    {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "args", ...}]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": {...}}

There is no separate "pending approval" record: an assistant tool call with no tool
result after it *is* the pending work, so it survives a restart for free.

A conversation is open in one window at a time. Two windows would interleave their
messages and break the history, so the second one is refused.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).with_name("conversations.db")


class InUse(Exception):
    """The conversation is already open in another window."""


def exclusive_lock(path: Path, timeout: float) -> sqlite3.Connection:
    """Lock `path` until the returned connection is closed, waiting up to `timeout` seconds.

    It's an SQLite lock on an empty file, so it works on macOS, Linux and Windows, and the
    OS releases it if the process dies, even with kill -9. Raises TimeoutError if it's taken.
    """
    path.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(path, timeout=timeout, isolation_level=None)
    try:
        conn.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:  # "database is locked"
        conn.close()
        raise TimeoutError(f"{path} is locked") from None
    return conn


class Conversation:
    def __init__(self, name: str, db_path: Path = DB_PATH):
        self.name = name
        key = hashlib.sha256(name.encode()).hexdigest()[:16]
        try:
            self.lock = exclusive_lock(db_path.parent / ".locks" / f"conversation-{key}.lock", timeout=0)
        except TimeoutError:
            raise InUse(f'Conversation "{name}" is already open in another window.') from None
        self.db = sqlite3.connect(db_path)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS conversations ("
            " name TEXT PRIMARY KEY, provider TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS messages ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT NOT NULL,"
            " data TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);"
        )
        row = self.db.execute("SELECT provider FROM conversations WHERE name = ?", (name,)).fetchone()
        self.is_new = row is None
        self.provider = row[0] if row else None
        self.messages = [
            json.loads(data)
            for (data,) in self.db.execute(
                "SELECT data FROM messages WHERE conversation = ? ORDER BY id", (name,)
            )
        ]

    def close(self) -> None:
        self.db.close()
        self.lock.close()

    def set_provider(self, provider: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO conversations (name, provider) VALUES (?, ?)"
                " ON CONFLICT(name) DO UPDATE SET provider = excluded.provider",
                (self.name, provider),
            )
        self.provider = provider

    def append(self, message: dict) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO messages (conversation, data) VALUES (?, ?)",
                (self.name, json.dumps(message)),
            )
        self.messages.append(message)

    def unanswered_tool_calls(self) -> list[dict]:
        """Tool calls from the latest assistant message that have no result yet, in order."""
        for i in range(len(self.messages) - 1, -1, -1):
            msg = self.messages[i]
            if msg["role"] == "assistant":
                answered = {m["tool_call_id"] for m in self.messages[i + 1 :] if m["role"] == "tool"}
                return [c for c in msg.get("tool_calls", []) if c["id"] not in answered]
        return []
