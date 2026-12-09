"""SQLite persistence: conversations, append-only messages, feedback.

Messages are *append-only* (an UPDATE trigger aborts any edit). That is a
correctness requirement, not just hygiene: Claude Fable 5.1 binds each thinking
block to the exact conversation prefix that produced it, so editing history
would invalidate later thinking blocks and restart the prompt cache.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY,
    owner           TEXT NOT NULL,
    title           TEXT NOT NULL,
    title_generated INTEGER NOT NULL DEFAULT 0,
    system_prompt   TEXT NOT NULL,
    persona_version TEXT NOT NULL,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_conv_owner_updated ON conversations(owner, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_id         TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    kind            TEXT NOT NULL CHECK (kind IN ('chat', 'summary', 'notice')),
    content         TEXT NOT NULL,
    stop_reason     TEXT,
    model           TEXT,
    usage           TEXT,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_msg_conv ON messages(conversation_id, id);

CREATE TRIGGER IF NOT EXISTS messages_append_only
BEFORE UPDATE ON messages
BEGIN
    SELECT RAISE(ABORT, 'messages are append-only');
END;

CREATE TABLE IF NOT EXISTS feedback (
    message_id      INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    rating          INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    comment         TEXT,
    created_at      REAL NOT NULL
);
"""


@dataclass
class Conversation:
    id: str
    owner: str
    title: str
    title_generated: bool
    system_prompt: str
    persona_version: str
    created_at: float
    updated_at: float

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "created_at": self.created_at, "updated_at": self.updated_at}


@dataclass
class MessageRow:
    id: int
    conversation_id: str
    turn_id: str
    role: str
    kind: str
    content: Any
    stop_reason: str | None
    model: str | None
    usage: dict[str, Any] | None
    created_at: float
    feedback: int | None = field(default=None)


class NotFound(LookupError):
    pass


class Store:
    """Thread-safe SQLite store; async methods run blocking calls in a worker thread."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ sync
    def _q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _tx(self, statements: list[tuple[str, tuple]]) -> list[int]:
        ids: list[int] = []
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                for sql, params in statements:
                    cur.execute(sql, params)
                    ids.append(cur.lastrowid or 0)
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
        return ids

    @staticmethod
    def _conv(r: sqlite3.Row) -> Conversation:
        return Conversation(
            id=r["id"], owner=r["owner"], title=r["title"], title_generated=bool(r["title_generated"]),
            system_prompt=r["system_prompt"], persona_version=r["persona_version"],
            created_at=r["created_at"], updated_at=r["updated_at"],
        )

    @staticmethod
    def _msg(r: sqlite3.Row) -> MessageRow:
        keys = r.keys()
        return MessageRow(
            id=r["id"], conversation_id=r["conversation_id"], turn_id=r["turn_id"], role=r["role"],
            kind=r["kind"], content=json.loads(r["content"]), stop_reason=r["stop_reason"], model=r["model"],
            usage=json.loads(r["usage"]) if r["usage"] else None, created_at=r["created_at"],
            feedback=r["rating"] if "rating" in keys else None,
        )

    def ping(self) -> bool:
        return self._q("SELECT 1")[0][0] == 1

    def create_conversation(self, owner: str, system_prompt: str, persona_version: str, title: str = "New chat") -> Conversation:
        now = time.time()
        cid = uuid.uuid4().hex
        self._tx([(
            "INSERT INTO conversations (id, owner, title, title_generated, system_prompt, persona_version, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (cid, owner, title, 0, system_prompt, persona_version, now, now),
        )])
        return self.get_conversation(cid, owner)

    def get_conversation(self, cid: str, owner: str) -> Conversation:
        rows = self._q("SELECT * FROM conversations WHERE id=? AND owner=?", (cid, owner))
        if not rows:
            raise NotFound("conversation not found")
        return self._conv(rows[0])

    def list_conversations(self, owner: str, limit: int = 100, offset: int = 0) -> list[Conversation]:
        rows = self._q(
            "SELECT * FROM conversations WHERE owner=? ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (owner, limit, offset),
        )
        return [self._conv(r) for r in rows]

    def set_title(self, cid: str, owner: str, title: str, generated: bool) -> None:
        self._tx([(
            "UPDATE conversations SET title=?, title_generated=? WHERE id=? AND owner=?",
            (title, 1 if generated else 0, cid, owner),
        )])

    def delete_conversation(self, cid: str, owner: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM conversations WHERE id=? AND owner=?", (cid, owner))
            return cur.rowcount > 0

    def append_messages(self, cid: str, msgs: list[dict[str, Any]]) -> list[int]:
        """Atomically append messages (each: turn_id, role, kind, content, [stop_reason, model, usage])."""
        now = time.time()
        stmts: list[tuple[str, tuple]] = []
        for m in msgs:
            stmts.append((
                "INSERT INTO messages (conversation_id, turn_id, role, kind, content, stop_reason, model, usage, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    cid, m["turn_id"], m["role"], m["kind"], json.dumps(m["content"], ensure_ascii=False),
                    m.get("stop_reason"), m.get("model"),
                    json.dumps(m["usage"]) if m.get("usage") else None, now,
                ),
            ))
        stmts.append(("UPDATE conversations SET updated_at=? WHERE id=?", (now, cid)))
        return self._tx(stmts)[:-1]

    def messages(self, cid: str) -> list[MessageRow]:
        rows = self._q(
            "SELECT m.*, f.rating AS rating FROM messages m LEFT JOIN feedback f ON f.message_id = m.id"
            " WHERE m.conversation_id=? ORDER BY m.id",
            (cid,),
        )
        return [self._msg(r) for r in rows]

    def set_feedback(self, message_id: int, owner: str, rating: int, comment: str | None) -> str:
        rows = self._q(
            "SELECT m.conversation_id, m.role FROM messages m JOIN conversations c ON c.id = m.conversation_id"
            " WHERE m.id=? AND c.owner=?",
            (message_id, owner),
        )
        if not rows or rows[0]["role"] != "assistant":
            raise NotFound("message not found")
        cid = rows[0]["conversation_id"]
        self._tx([(
            "INSERT INTO feedback (message_id, conversation_id, rating, comment, created_at) VALUES (?,?,?,?,?)"
            " ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating, comment=excluded.comment,"
            " created_at=excluded.created_at",
            (message_id, cid, rating, comment, time.time()),
        )])
        return cid

    def feedback_counts(self) -> dict[str, int]:
        rows = self._q("SELECT rating, COUNT(*) AS n FROM feedback GROUP BY rating")
        out = {"up": 0, "down": 0}
        for r in rows:
            out["up" if r["rating"] == 1 else "down"] = r["n"]
        return out

    # ----------------------------------------------------------------- async
    async def a(self, fn_name: str, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(getattr(self, fn_name), *args, **kwargs)
