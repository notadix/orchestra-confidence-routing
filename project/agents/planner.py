from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from .. import config
from ..llm import get_local_provider
from .state import AgentState


_TASK_TYPE_KEYWORDS = {
    "email": "communication", "send": "communication", "slack": "communication",
    "invoice": "finance", "payment": "finance", "refund": "finance",
    "expense": "finance", "budget": "finance",
    "candidate": "hr", "onboard": "hr", "leave": "hr", "payroll": "hr",
    "lead": "sales", "deal": "crm", "opportunity": "sales",
    "ticket": "support", "escalat": "support",
    "report": "analytics", "summary": "analytics", "extract": "data_extraction",
    "schedule": "operations", "update": "data_update",
}

CANONICAL_TYPES = {
    "communication", "finance", "hr", "sales", "crm", "support",
    "analytics", "data_extraction", "operations", "data_update", "general",
    # general-assistant categories used by the chat
    "math", "knowledge", "writing", "coding", "conversation",
}

# whole words (plus common endings) - plain substring matching sent "leader"
# to sales ("lead") and "ideal" to crm ("deal")
_KW_RE = {kw: re.compile(r"\b" + kw + r"(?:s|es|e|ed|ing|ation|ations|ment|ments)?\b")
          for kw in _TASK_TYPE_KEYWORDS}


def _classify(task: Dict) -> str:
    if task.get("task_type"):
        return task["task_type"]
    text = (task.get("prompt", "") + " " + task.get("domain", "")).lower()
    for kw, ttype in _TASK_TYPE_KEYWORDS.items():
        if _KW_RE[kw].search(text):
            return ttype
    return "general"


def _heuristic_plan(prompt: str, constraints: List[str]) -> List[str]:
    plan = [
        f"Interpret the request: {prompt[:80]}",
        "Identify the relevant records / API endpoints for this environment",
    ]
    if constraints:
        plan.append("Apply business rules: " + "; ".join(constraints[:3]))
    plan.append("Produce the final answer value")
    return plan


def _llm_plan(task: Dict) -> Optional[List[str]]:
    """Task-specific ordered steps from the strongest available model (the
    Executor puts them in the local model's prompt). None if no model answers."""
    from ..llm import get_escalation_providers
    providers = get_escalation_providers() or [get_local_provider()]
    constraints = task.get("constraints", [])
    prompt = (
        "Break the task below into 2 to 5 short, ordered steps that lead to its final answer. "
        "Each step is one imperative sentence. Do not solve it. Reply ONLY with a JSON array "
        'of strings, e.g. ["Find ...", "Compute ...", "Return ..."].\n'
        f"Task: {task.get('prompt', '')}\n"
        + (f"Constraints: {'; '.join(constraints)}\n" if constraints else "")
    )
    for provider in providers:
        try:
            resp = provider.generate(prompt, temperature=0.0, n=1, max_tokens=200)[0]
        except Exception:
            continue
        if resp.is_mock:
            continue
        text = resp.text
        i, j = text.find("["), text.rfind("]")
        if i == -1 or j <= i:
            continue
        try:
            steps = json.loads(text[i:j + 1])
        except Exception:
            continue
        steps = [str(x).strip() for x in steps if str(x).strip()][:5]
        if len(steps) >= 2:
            return steps
    return None


def _extract_json(text: str) -> Optional[dict]:
    i = text.find("{")
    j = text.rfind("}")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        obj = json.loads(text[i:j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _llm_classify(task: Dict) -> Optional[str]:
    provider = get_local_provider()
    if not getattr(provider, "_available", False):
        return None
    prompt = (
        "Classify the task into exactly one category and reply with only that word.\n"
        f"Categories: {sorted(CANONICAL_TYPES)}\n"
        f"Task: {task.get('prompt', '')}\n"
        f"Domain: {task.get('domain', 'general')}\n"
        "Category:"
    )
    try:
        resp = provider.generate(prompt, temperature=0.0, n=1, max_tokens=6)[0]
    except Exception:
        return None
    if resp.is_mock:
        return None
    word = resp.text.strip().lower().split()[0].strip(".,:\"'") if resp.text.strip() else ""
    return word if word in CANONICAL_TYPES else None


def planner_agent(state: AgentState) -> AgentState:
    task = dict(state["task"])
    prompt = task.get("prompt", "")
    constraints = task.get("constraints", [])

    # explicit keywords ("refund" -> finance) beat the small local model's guess;
    # ask the LLM only when no keyword matched
    ttype = _classify(task)
    if ttype == "general" and config.LLM_PLANNER:
        ttype = _llm_classify(task) or "general"
    task["task_type"] = ttype
    # a real, task-specific plan when a model is available; the fixed template otherwise
    plan = (_llm_plan(task) if config.LLM_PLAN else None) or _heuristic_plan(prompt, constraints)

    log = list(state.get("handoff_log", []))
    log.append("planner -> executor")

    return {
        "task": task,
        "plan": plan,
        "handoff_log": log,
        "next": "executor",
    }
