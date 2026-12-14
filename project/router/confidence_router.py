from __future__ import annotations

import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .. import config
from ..llm import LLMResponse, get_local_provider, get_escalation_providers
from ..tools import wrap_with_tools


class TrustStore:
    def __init__(self, db_path=None):
        self.db_path = str(db_path or config.TRUST_DB_PATH)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS trust (
                   task_type TEXT PRIMARY KEY,
                   successes REAL NOT NULL DEFAULT 1.0,
                   attempts  REAL NOT NULL DEFAULT 2.0
               )"""
        )
        self._conn.commit()

    def get(self, task_type: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT successes, attempts FROM trust WHERE task_type=?",
                (task_type,)).fetchone()
        if not row:
            return config.DEFAULT_TRUST
        successes, attempts = row
        return successes / attempts if attempts else config.DEFAULT_TRUST

    def update(self, task_type: str, success: bool) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT successes, attempts FROM trust WHERE task_type=?",
                (task_type,)).fetchone()
            if row:
                successes, attempts = row
            else:
                successes, attempts = 1.0, 2.0
            successes += 1.0 if success else 0.0
            attempts += 1.0
            self._conn.execute(
                "INSERT OR REPLACE INTO trust (task_type, successes, attempts) "
                "VALUES (?,?,?)", (task_type, successes, attempts))
            self._conn.commit()

    def snapshot(self) -> dict:
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_type, successes, attempts FROM trust").fetchall()
        return {r[0]: round(r[1] / r[2], 3) for r in rows}


@dataclass
class ConfidenceScore:
    consistency: float
    verifier: float
    trust: float
    composite: float
    majority_answer: str
    n_samples: int
    agreement_ratio: float

    def as_dict(self) -> dict:
        return {
            "consistency": round(self.consistency, 4),
            "verifier": round(self.verifier, 4),
            "trust": round(self.trust, 4),
            "composite": round(self.composite, 4),
            "agreement_ratio": round(self.agreement_ratio, 4),
            "n_samples": self.n_samples,
        }


@dataclass
class RoutingDecision:
    task_id: str
    task_type: str
    chosen_tier: str
    chosen_model: str
    escalated: bool
    confidence: ConfidenceScore
    final_answer: str
    reason: str
    responses: List[LLMResponse] = field(default_factory=list)
    local_answer: Optional[str] = None       # what the local tier said, even if escalated
    local_composite: Optional[float] = None
    gate: Optional[float] = None

    def audit_record(self) -> dict:
        return {
            "local_answer": self.local_answer,
            "local_composite": None if self.local_composite is None else round(self.local_composite, 4),
            "gate": self.gate,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "model_used": self.chosen_model,
            "tier": self.chosen_tier,
            "escalated": self.escalated,
            "confidence_composite": round(self.confidence.composite, 4),
            "confidence_breakdown": self.confidence.as_dict(),
            "reason": self.reason,
            "final_answer": self.final_answer,
        }


def _normalize(ans: str) -> str:
    s = ans.strip().lower().strip("\"'").rstrip(".,;:!")
    return " ".join(s.split())


def _rescue_candidates(text: str) -> List[str]:
    cands: List[str] = []
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if nums:
        cands += [nums[-1], nums[0]]
    m = re.search(r"[\w.\-]+@[\w.\-]+", text)
    if m:
        cands.append(m.group(0))
    cands += re.findall(r"[A-Z_]{2,}", text)
    toks = text.strip().split()
    if toks:
        cands.append(toks[-1].strip(".,;:!\"'"))
    seen, out = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _rescue(text: str, verifier_fn: Callable[[str], bool]) -> Optional[str]:
    for c in _rescue_candidates(text):
        if verifier_fn(c):
            return c
    return None


def _answerize(text: str, verifier_fn: Callable[[str], bool]) -> str:
    r = _rescue(text, verifier_fn)
    return r if r is not None else text.strip()


def compute_consistency(responses: List[LLMResponse]) -> (float, str, float):
    if not responses:
        return 0.0, "", 0.0
    norm = [_normalize(r.text) for r in responses]
    counts = Counter(norm)
    majority_norm, majority_count = counts.most_common(1)[0]
    agreement = majority_count / len(norm)
    majority_answer = next(
        (r.text for r in responses if _normalize(r.text) == majority_norm),
        responses[0].text)
    return agreement, majority_answer, agreement


class ConfidenceRouter:
    def __init__(self, trust_store: Optional[TrustStore] = None):
        self.trust = trust_store or TrustStore()
        self.local = get_local_provider()
        self.escalation_ladder = [wrap_with_tools(p) for p in get_escalation_providers()]
        self.w = config.CONF_WEIGHTS
        self.threshold = config.CONF_THRESHOLD

    def gate(self, task_type: str) -> float:
        """Confidence gate for this task type: learned from graded outcomes when
        there is enough evidence, else the global CONF_THRESHOLD."""
        if not config.LEARNED_THRESHOLDS:
            return self.threshold
        from .thresholds import get_threshold_learner
        return get_threshold_learner().get(task_type)

    def score(self, responses: List[LLMResponse], verifier_pass: bool,
              task_type: str) -> ConfidenceScore:
        consistency, majority, agreement = compute_consistency(responses)
        verifier = 1.0 if verifier_pass else 0.0
        trust = self.trust.get(task_type)
        composite = (self.w["consistency"] * consistency
                     + self.w["verifier"] * verifier
                     + self.w["trust"] * trust)
        return ConfidenceScore(
            consistency=consistency, verifier=verifier, trust=trust,
            composite=composite, majority_answer=majority,
            n_samples=len(responses), agreement_ratio=agreement)

    def route(
        self,
        task_id: str,
        task_type: str,
        prompt: str,
        verifier_fn: Callable[[str], bool],
        n_samples: int = None,
    ) -> RoutingDecision:
        n_samples = n_samples or config.N_CONSISTENCY_SAMPLES

        local_responses = self.local.generate(prompt, temperature=0.7, n=n_samples)
        answers = [_answerize(r.text, verifier_fn) for r in local_responses]
        counts = Counter(_normalize(a) for a in answers)
        majority_norm, majority_count = counts.most_common(1)[0]
        consistency = majority_count / len(answers)
        local_majority = next(
            (a for a in answers if _normalize(a) == majority_norm), answers[0])
        local_verifier_pass = verifier_fn(local_majority)
        verifier = 1.0 if local_verifier_pass else 0.0
        trust = self.trust.get(task_type)
        composite = (self.w["consistency"] * consistency
                     + self.w["verifier"] * verifier
                     + self.w["trust"] * trust)
        score = ConfidenceScore(
            consistency=consistency, verifier=verifier, trust=trust,
            composite=composite, majority_answer=local_majority,
            n_samples=len(local_responses), agreement_ratio=consistency)

        gate = self.gate(task_type)
        extra = dict(local_answer=local_majority, local_composite=score.composite, gate=gate)
        if score.composite >= gate:
            reason = (
                f"Kept LOCAL tier: composite confidence "
                f"{score.composite:.2f} >= threshold {gate:.2f} "
                f"(consistency={score.consistency:.2f}, "
                f"verifier={'pass' if local_verifier_pass else 'fail'}, "
                f"trust={score.trust:.2f}).")
            return RoutingDecision(
                task_id=task_id, task_type=task_type, chosen_tier="local",
                chosen_model=local_responses[0].model, escalated=False,
                confidence=score, final_answer=local_majority, reason=reason,
                responses=local_responses, **extra)

        if not self.escalation_ladder:
            reason = (
                f"Local-only mode: composite confidence {score.composite:.2f} < "
                f"threshold {gate:.2f}, but cloud escalation is disabled; "
                f"returning the local answer.")
            return RoutingDecision(
                task_id=task_id, task_type=task_type, chosen_tier="local",
                chosen_model=local_responses[0].model, escalated=False,
                confidence=score, final_answer=local_majority, reason=reason,
                responses=local_responses, **extra)

        local_real = not any(r.is_mock for r in local_responses)
        esc_responses = []
        for provider in self.escalation_ladder:
            esc_responses = provider.generate(prompt, temperature=0.3, n=1)
            if esc_responses[0].is_mock and local_real:
                continue            # that tier is unreachable (network / quota / bad request)
            esc_answer = esc_responses[0].text
            esc_verifier_pass = verifier_fn(esc_answer)
            esc_score = self.score(esc_responses, esc_verifier_pass, task_type)
            if esc_verifier_pass or esc_score.composite >= gate:
                reason = (
                    f"Escalated to {provider.tier}: local composite "
                    f"{score.composite:.2f} < threshold {gate:.2f}; "
                    f"{provider.tier} verifier="
                    f"{'pass' if esc_verifier_pass else 'fail'}.")
                return RoutingDecision(
                    task_id=task_id, task_type=task_type, chosen_tier=provider.tier,
                    chosen_model=esc_responses[0].model, escalated=True,
                    confidence=esc_score, final_answer=esc_answer, reason=reason,
                    responses=local_responses + esc_responses, **extra)

        if not esc_responses or (esc_responses[0].is_mock and local_real):
            reason = (f"Cloud tiers unavailable: returned the local answer "
                      f"(composite {score.composite:.2f}) as best effort.")
            return RoutingDecision(
                task_id=task_id, task_type=task_type, chosen_tier="local",
                chosen_model=local_responses[0].model, escalated=False,
                confidence=score, final_answer=local_majority, reason=reason,
                responses=local_responses, **extra)
        last = esc_responses[0]
        reason = (
            f"Escalated to {last.tier} (ladder exhausted): no tier passed the "
            f"verifier; returning strongest-tier answer as best effort.")
        return RoutingDecision(
            task_id=task_id, task_type=task_type, chosen_tier=last.tier,
            chosen_model=last.model, escalated=True, confidence=esc_score,
            final_answer=last.text, reason=reason,
            responses=local_responses + esc_responses, **extra)
