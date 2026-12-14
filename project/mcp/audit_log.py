from __future__ import annotations

import json
import sqlite3
import threading
from typing import List, Optional

from .. import config


class AuditLog:
    def __init__(self, db_path=None):
        self.db_path = str(db_path or config.AUDIT_DB_PATH)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS audit (
                   seq INTEGER PRIMARY KEY AUTOINCREMENT,
                   task_id TEXT,
                   task_type TEXT,
                   model_used TEXT,
                   tier TEXT,
                   escalated INTEGER,
                   confidence_composite REAL,
                   reason TEXT,
                   final_answer TEXT,
                   record_json TEXT
               )"""
        )
        self._conn.commit()

    def log(self, record: dict) -> int:
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO audit
                   (task_id, task_type, model_used, tier, escalated,
                    confidence_composite, reason, final_answer, record_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    record.get("task_id"),
                    record.get("task_type"),
                    record.get("model_used"),
                    record.get("tier"),
                    1 if record.get("escalated") else 0,
                    record.get("confidence_composite"),
                    record.get("reason"),
                    record.get("final_answer"),
                    json.dumps(record),
                ),
            )
            self._conn.commit()
            return cur.lastrowid

    def get(self, task_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM audit WHERE task_id=? ORDER BY seq DESC LIMIT 1",
                (task_id,)).fetchone()
        return json.loads(row["record_json"]) if row else None

    def list_all(self, limit: int = 100) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_json FROM audit ORDER BY seq DESC LIMIT ?",
                (limit,)).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def summary(self) -> dict:
        with self._lock:
            row = self._conn.execute(
                """SELECT COUNT(*) n,
                          SUM(escalated) esc,
                          AVG(confidence_composite) avg_conf
                   FROM audit""").fetchone()
        n = row["n"] or 0
        return {
            "total_decisions": n,
            "escalated": row["esc"] or 0,
            "escalation_rate": round((row["esc"] or 0) / n, 4) if n else 0.0,
            "avg_confidence": round(row["avg_conf"] or 0.0, 4),
        }
