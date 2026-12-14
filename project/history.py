from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Dict, List, Optional

from . import config


class ChatHistory:
    """Durable store of chat turns: the user's message + the full processing trace."""

    def __init__(self, db_path=None):
        self.db_path = str(db_path or (config.DATA_DIR / "chat_history.db"))
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS turns (
                   id TEXT PRIMARY KEY,
                   created REAL,
                   message TEXT,
                   mode TEXT,
                   kind TEXT,
                   tier TEXT,
                   answer TEXT,
                   events_json TEXT
               )"""
        )
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(turns)").fetchall()}
        if "session" not in cols:                       # migrate pre-session databases
            self._conn.execute("ALTER TABLE turns ADD COLUMN session TEXT")
        self._conn.commit()

    def save(self, turn_id: str, message: str, events: List[Dict],
             session: Optional[str] = None) -> None:
        result = next((e for e in reversed(events) if e.get("type") == "result"), {})
        answer = result.get("answer")
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO turns "
                "(id, created, message, mode, kind, tier, answer, events_json, session) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (turn_id, time.time(), message, result.get("mode"), result.get("kind"),
                 result.get("tier"), "" if answer is None else str(answer),
                 json.dumps(events), session or turn_id),
            )
            self._conn.commit()

    def list(self, limit: int = 100) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created, message, mode, kind, tier, answer, session "
                "FROM turns ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get(self, turn_id: str) -> Optional[Dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["events"] = json.loads(d.pop("events_json") or "[]")
        return d

    # ---- conversations (sessions) --------------------------------------- #
    def sessions(self, limit: int = 100) -> List[Dict]:
        """One row per conversation: its first message as the title."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT COALESCE(session, id) AS session, MIN(created) AS started, "
                "MAX(created) AS updated, COUNT(*) AS turns, "
                "(SELECT t2.message FROM turns t2 WHERE COALESCE(t2.session, t2.id) = "
                " COALESCE(t.session, t.id) ORDER BY t2.created LIMIT 1) AS title "
                "FROM turns t GROUP BY COALESCE(session, id) ORDER BY updated DESC LIMIT ?",
                (limit,)).fetchall()
        return [dict(r) for r in rows]

    def session_turns(self, session: str) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE COALESCE(session, id)=? ORDER BY created",
                (session,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["events"] = json.loads(d.pop("events_json") or "[]")
            out.append(d)
        return out

    def context(self, session: Optional[str], n: int = 3) -> List[Dict]:
        """Last n exchanges of a conversation, for resolving follow-up questions."""
        if not session:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT message, answer FROM turns WHERE session=? ORDER BY created DESC LIMIT ?",
                (session, n)).fetchall()
        return [{"user": r["message"], "answer": r["answer"] or ""} for r in reversed(rows)]

    def delete_session(self, session: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM turns WHERE COALESCE(session, id)=?", (session,))
            self._conn.commit()
        return cur.rowcount


_HISTORY: Optional[ChatHistory] = None


def get_history() -> ChatHistory:
    global _HISTORY
    if _HISTORY is None:
        _HISTORY = ChatHistory()
    return _HISTORY
