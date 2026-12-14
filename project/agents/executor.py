from __future__ import annotations

from typing import Optional

from .state import AgentState, make_prompt
from .verifier import build_verifier_fn
from ..router import ConfidenceRouter
from ..mcp import AuditLog


class ExecutorAgent:
    def __init__(self, router: Optional[ConfidenceRouter] = None,
                 audit: Optional[AuditLog] = None, memory=None):
        self.router = router or ConfidenceRouter()
        self.audit = audit or AuditLog()
        self.memory = memory

    def __call__(self, state: AgentState) -> AgentState:
        task = state["task"]
        prompt = make_prompt(task, state.get("plan"))
        verifier_fn = build_verifier_fn(task)

        if self.memory is not None:
            try:
                ctx = self.memory.retrieve(task.get("prompt", ""), k=2)
                if ctx:
                    prompt += "\nRelevant prior context:\n" + "\n".join(ctx)
            except Exception:
                pass

        decision = self.router.route(
            task_id=task["id"],
            task_type=task["task_type"],
            prompt=prompt,
            verifier_fn=verifier_fn,
        )

        success = verifier_fn(decision.final_answer)
        self.router.trust.update(task["task_type"], success and not decision.escalated)

        record = decision.audit_record()
        self.audit.log(record)

        if self.memory is not None:
            try:
                self.memory.store(task, decision.final_answer)
            except Exception:
                pass

        log = list(state.get("handoff_log", []))
        log.append(f"executor -> verifier ({decision.chosen_tier})")

        return {
            "candidate": decision.final_answer,
            "final_answer": decision.final_answer,
            "decision": record,
            "escalated": decision.escalated,
            "handoff_log": log,
            "next": "verifier",
        }


def executor_agent(state: AgentState) -> AgentState:
    global _DEFAULT_EXECUTOR
    try:
        _DEFAULT_EXECUTOR
    except NameError:
        _DEFAULT_EXECUTOR = ExecutorAgent()
    return _DEFAULT_EXECUTOR(state)
