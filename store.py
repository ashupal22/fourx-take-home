"""Conversations on disk, in SQLite (conversations.db).

Every message is one row, written and committed the moment it exists, in a
provider-neutral format:

    {"role": "user", "content": "post invoice-01"}
    {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "args", ...}]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": {...}}

There is no separate "pending approval" record: an assistant tool call with no tool
result after it *is* the pending work, so it survives a restart for free.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).with_name("conversations.db")


class Conversation:
    def __init__(self, name: str, db_path: Path = DB_PATH):
        self.name = name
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
