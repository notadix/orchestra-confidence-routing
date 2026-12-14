"""Data management for demos: back up the data folder, and reset chat history
(or all learned state) through the live stores - no files are deleted while
the server holds them open.

    python -m project.admin backup
    python -m project.admin reset --scope history     # clear conversations only
    python -m project.admin reset --scope all         # also learning, audit, metrics
"""
from __future__ import annotations

import argparse
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Dict

from . import config

BACKUP_DIR = config.DATA_DIR / "backups"


def backup() -> str:
    """Zip every file in the data folder (except older backups). Returns the zip path."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    out = BACKUP_DIR / f"orchestra-data-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in config.DATA_DIR.rglob("*"):
            if f.is_file() and BACKUP_DIR not in f.parents:
                z.write(f, f.relative_to(config.DATA_DIR))
    return str(out)


def _clear(db: Path, *tables: str) -> int:
    if not db.exists():
        return 0
    n = 0
    with sqlite3.connect(str(db)) as c:
        for t in tables:
            try:
                n += c.execute(f"DELETE FROM {t}").rowcount      # table names are constants above
            except sqlite3.OperationalError:
                pass
    return n


def reset(scope: str = "history") -> Dict:
    """scope='history': conversations only. scope='all': also learned memory
    (re-seeded), trust, learned gates, audit log, metrics and uploaded documents.
    Always takes a backup first."""
    if scope not in ("history", "all"):
        raise ValueError("scope must be 'history' or 'all'")
    report = {"backup": backup(), "scope": scope}
    report["turns_deleted"] = _clear(config.DATA_DIR / "chat_history.db", "turns")
    if scope == "all":
        report["audit_deleted"] = _clear(config.AUDIT_DB_PATH, "audit")
        report["trust_deleted"] = _clear(config.TRUST_DB_PATH, "trust")
        report["gate_examples_deleted"] = _clear(config.DATA_DIR / "thresholds.db", "obs")
        report["metrics_deleted"] = _clear(config.DATA_DIR / "metrics.db", "metrics")
        from .learning import get_store, seed_store
        store = get_store()
        report["memory_deleted"] = store.clear()
        seed_store(store)                       # keep the 25 starter exemplars
        from .tools.assist import get_documents
        get_documents().clear_all()
        from .router.thresholds import get_threshold_learner
        get_threshold_learner()._cache = None
    return report


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backup")
    r = sub.add_parser("reset")
    r.add_argument("--scope", choices=("history", "all"), default="history")
    args = ap.parse_args()
    print(backup() if args.cmd == "backup" else reset(args.scope))


if __name__ == "__main__":
    main()
