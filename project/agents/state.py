from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    task: Dict[str, Any]
    plan: List[str]
    candidate: str
    decision: Dict[str, Any]
    verified: bool
    final_answer: str
    escalated: bool
    handoff_log: List[str]
    next: str


def make_prompt(task: Dict[str, Any], plan: Optional[List[str]] = None) -> str:
    constraints = task.get("constraints", [])
    constraint_block = ""
    if constraints:
        constraint_block = "\nConstraints:\n" + "\n".join(
            f"- {c}" for c in constraints)
    plan_block = ""
    if plan:
        plan_block = "\nPlan:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan))

    expect = task.get("expected", "")
    difficulty = task.get("difficulty", 0.3)
    markers = f"[[EXPECT:{expect}]] [[DIFFICULTY:{difficulty}]]"

    return (
        f"You are a business-workflow automation agent. Complete the task and "
        f"return ONLY the final answer value, nothing else.\n"
        f"Task ({task.get('domain','general')} / {task.get('task_type','general')}): "
        f"{task.get('prompt','')}"
        f"{constraint_block}{plan_block}\n{markers}"
    )
