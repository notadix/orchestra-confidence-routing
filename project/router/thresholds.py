from __future__ import annotations

import sqlite3
import threading
from typing import Dict, Iterable, List, Optional, Tuple

from .. import config

# Learned, per-task-type confidence gates.
#
# Every time we find out whether a *local* answer was right (graded eval task,
# or thumbs-up/down on an answer the gate kept local) we log
# (task_type, composite, correct). For each task type with enough evidence we
# pick the LOWEST gate t such that local answers with composite >= t were right
# at least TARGET_PRECISION of the time. Low gate = more tasks stay free and
# local; types where the local model is unreliable get a high gate (or never
# stay local). Types without enough data use the global CONF_THRESHOLD.

MIN_OBS = 6
TARGET_PRECISION = 0.9
MIN_KEPT = 3
GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]    # 0.30 .. 0.95


def fit_thresholds(obs: Iterable[Tuple[str, float, bool]],
                   default: float = None,
                   target: float = TARGET_PRECISION) -> Dict[str, float]:
    """Pure function: observations -> {task_type: learned gate}."""
    default = config.CONF_THRESHOLD if default is None else default
    by_type: Dict[str, List[Tuple[float, bool]]] = {}
    for t, c, ok in obs:
        by_type.setdefault(t, []).append((float(c), bool(ok)))
    out: Dict[str, float] = {}
    for ttype, rows in by_type.items():
        if len(rows) < MIN_OBS:
            continue
        chosen = None
        for g in GRID:
            kept = [ok for c, ok in rows if c >= g]
            if len(kept) >= MIN_KEPT and sum(kept) / len(kept) >= target:
                chosen = g
                break
        # no gate is safe for this type -> keep it effectively cloud-only
        out[ttype] = chosen if chosen is not None else 1.01
    return out


class ThresholdLearner:
    def __init__(self, db_path=None):
        self._conn = sqlite3.connect(str(db_path or (config.DATA_DIR / "thresholds.db")),
                                     check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS obs (task_type TEXT, composite REAL, correct INTEGER, source TEXT)")
        self._conn.commit()
        self._cache: Optional[Dict[str, float]] = None

    def observe(self, task_type: str, composite: float, correct: bool, source: str = "eval") -> None:
        with self._lock:
            self._conn.execute("INSERT INTO obs VALUES (?,?,?,?)",
                               (task_type or "general", float(composite), 1 if correct else 0, source))
            self._conn.commit()
            self._cache = None

    def observations(self) -> List[Tuple[str, float, bool]]:
        with self._lock:
            rows = self._conn.execute("SELECT task_type, composite, correct FROM obs").fetchall()
        return [(t, c, bool(k)) for t, c, k in rows]

    def thresholds(self) -> Dict[str, float]:
        if self._cache is None:
            self._cache = fit_thresholds(self.observations())
        return self._cache

    def get(self, task_type: str) -> float:
        return self.thresholds().get(task_type or "general", config.CONF_THRESHOLD)

    def snapshot(self) -> Dict[str, Dict]:
        obs = self.observations()
        counts: Dict[str, int] = {}
        for t, _, _ in obs:
            counts[t] = counts.get(t, 0) + 1
        th = self.thresholds()
        return {t: {"threshold": th.get(t, config.CONF_THRESHOLD), "learned": t in th,
                    "observations": n} for t, n in sorted(counts.items())}


_LEARNER: Optional[ThresholdLearner] = None


def get_threshold_learner() -> ThresholdLearner:
    global _LEARNER
    if _LEARNER is None:
        _LEARNER = ThresholdLearner()
    return _LEARNER
