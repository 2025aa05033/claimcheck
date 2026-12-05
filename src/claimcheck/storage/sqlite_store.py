"""SQLite persistence: sessions (task state as JSON), messages and per-turn traces.

Standard library only, nothing to install, and the file survives restarts, so a conversation
can be resumed from its session id (FR11). Each call opens its own short-lived connection, which
keeps the store safe to share between the API's and the UI's worker threads; WAL mode lets
readers and a writer work at the same time.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from claimcheck.dialogue.state import TaskState

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    state_json  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_session ON messages (session_id, id);
CREATE TABLE IF NOT EXISTS traces (
    trace_id    TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    timestamp   TEXT NOT NULL,
    data_json   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_by_session ON traces (session_id, turn);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class SQLiteStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    # SessionStore interface (used by ConversationManager) ------------------------------------

    def load(self, session_id: str) -> TaskState | None:
        with self._connect() as db:
            row = db.execute("SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return TaskState.model_validate_json(row["state_json"]) if row else None

    def save(self, state: TaskState) -> None:
        now = _now()
        with self._connect() as db:
            db.execute(
                """INSERT INTO sessions (session_id, state_json, created_at, updated_at) VALUES (?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET state_json = excluded.state_json,
                                                         updated_at = excluded.updated_at""",
                (state.session_id, state.model_dump_json(), now, now),
            )

    def append_message(self, session_id: str, turn: int, role: str, text: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO messages (session_id, turn, role, text, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, turn, role, text, _now()),
            )

    def log_trace(self, trace: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO traces (trace_id, session_id, turn, timestamp, data_json)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    trace["trace_id"],
                    trace["session_id"],
                    trace["turn"],
                    trace["timestamp"],
                    json.dumps(trace),
                ),
            )

    # Reading back (API, UI, evaluation, report) ----------------------------------------------

    def exists(self, session_id: str) -> bool:
        with self._connect() as db:
            return (
                db.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                is not None
            )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT s.session_id, s.created_at, s.updated_at,
                          (SELECT COUNT(*) FROM messages m
                           WHERE m.session_id = s.session_id AND m.role = 'user') AS turns
                   FROM sessions s ORDER BY s.updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT turn, role, text, created_at FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def traces(self, session_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT data_json FROM traces"
        args: tuple = ()
        if session_id:
            query += " WHERE session_id = ?"
            args = (session_id,)
        with self._connect() as db:
            rows = db.execute(query + " ORDER BY timestamp, turn", args).fetchall()
        return [json.loads(r["data_json"]) for r in rows]

    def transcript(self, session_id: str, title: str | None = None) -> str:
        """The conversation as Markdown, for the report's transcripts."""
        lines = [f"# {title or 'Transcript ' + session_id}", ""]
        for m in self.messages(session_id):
            who = "User" if m["role"] == "user" else "ClaimCheck"
            text = m["text"].replace("\n", "  \n")
            lines += [f"**{who}** (turn {m['turn']}):  ", text, ""]
        return "\n".join(lines)
