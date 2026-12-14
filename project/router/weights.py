"""Learned confidence weights.

The composite gate uses hand-set weights (consistency 0.40, verifier 0.35,
trust 0.25). This fits them from data instead: a logistic regression that
predicts P(local answer is correct) from the three signals, trained on graded
outcomes. The output is a calibrated probability, so the gate becomes
"keep local when P(correct) >= t". Plain gradient descent - no extra dependency.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

FEATURES = ("consistency", "verifier", "trust")


def _sigmoid(z: float) -> float:
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class LogisticGate:
    def __init__(self, weights: Sequence[float] = (0.0, 0.0, 0.0), bias: float = 0.0):
        self.w = list(weights)
        self.b = bias

    def prob(self, row: Dict) -> float:
        return _sigmoid(self.b + sum(w * float(row[f]) for w, f in zip(self.w, FEATURES)))

    def fit(self, rows: List[Dict], label: str = "local_correct",
            epochs: int = 3000, lr: float = 0.5, l2: float = 0.01) -> "LogisticGate":
        xs = [[float(r[f]) for f in FEATURES] for r in rows]
        ys = [1.0 if r[label] else 0.0 for r in rows]
        n = max(1, len(rows))
        for _ in range(epochs):
            gw = [0.0] * len(FEATURES)
            gb = 0.0
            for x, y in zip(xs, ys):
                err = _sigmoid(self.b + sum(w * v for w, v in zip(self.w, x))) - y
                for k, v in enumerate(x):
                    gw[k] += err * v
                gb += err
            self.w = [w - lr * (g / n + l2 * w) for w, g in zip(self.w, gw)]
            self.b -= lr * gb / n
        return self

    def as_dict(self) -> Dict:
        return {"weights": dict(zip(FEATURES, (round(w, 3) for w in self.w))), "bias": round(self.b, 3)}


def pick_threshold(probs_labels: Iterable[Tuple[float, bool]], target: float = 0.9,
                   min_kept: int = 3) -> float:
    """Lowest probability cut-off whose kept-local answers are >= target correct."""
    pl = sorted(probs_labels, reverse=True)
    best = 1.01
    kept_ok = kept = 0
    for p, ok in pl:
        kept += 1
        kept_ok += 1 if ok else 0
        if kept >= min_kept and kept_ok / kept >= target:
            best = p
    return best
