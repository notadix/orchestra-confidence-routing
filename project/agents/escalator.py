from __future__ import annotations

from typing import Optional

from .state import AgentState, make_prompt
from .verifier import build_verifier_fn
from ..llm import get_escalation_providers
from ..mcp import AuditLog


class EscalatorAgent:
    def __init__(self, audit: Optional[AuditLog] = None):
        self.audit = audit or AuditLog()
        self.ladder = get_escalation_providers()

    def __call__(self, state: AgentState) -> AgentState:
        task = state["task"]
        prompt = make_prompt(task, state.get("plan"))
        verifier_fn = build_verifier_fn(task)

        best_answer = state.get("final_answer", "")

        if not self.ladder:
            log = list(state.get("handoff_log", []))
            log.append("escalator -> accept (local-only, no cloud tier)")
            return {
                "final_answer": best_answer,
                "candidate": best_answer,
                "escalated": bool(state.get("escalated")),
                "verified": verifier_fn(best_answer),
                "handoff_log": log,
                "next": "accept",
            }

        chosen = None
        for provider in reversed(self.ladder):
            resp = provider.generate(prompt, temperature=0.2, n=1)[0]
            if verifier_fn(resp.text):
                chosen = resp
                best_answer = resp.text
                break
            chosen = resp

        record = dict(state.get("decision", {}))
        record.update({
            "task_id": task["id"],
            "task_type": task["task_type"],
            "model_used": chosen.model if chosen else record.get("model_used"),
            "tier": chosen.tier if chosen else record.get("tier"),
            "escalated": True,
            "reason": (record.get("reason", "") +
                       " | Escalator safety-net invoked after verifier failure."),
            "final_answer": best_answer,
        })
        self.audit.log(record)

        log = list(state.get("handoff_log", []))
        log.append(f"escalator -> accept ({chosen.tier if chosen else 'n/a'})")

        return {
            "final_answer": best_answer,
            "candidate": best_answer,
            "decision": record,
            "escalated": True,
            "verified": verifier_fn(best_answer),
            "handoff_log": log,
            "next": "accept",
        }


def escalator_agent(state: AgentState) -> AgentState:
    global _DEFAULT_ESCALATOR
    try:
        _DEFAULT_ESCALATOR
    except NameError:
        _DEFAULT_ESCALATOR = EscalatorAgent()
    return _DEFAULT_ESCALATOR(state)
