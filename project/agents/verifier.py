from __future__ import annotations

import re
from typing import Callable, Dict, Optional

from .. import config
from ..llm import get_local_provider
from .state import AgentState


_OPTIONS_RE = re.compile(
    r"\b(?i:return|answer|reply|respond|output|say|choose|pick)\b[^.?!]*?"
    r"\b([A-Z][A-Z_\-]{1,}|[a-z][\w\-]*)\s+or\s+([A-Z][A-Z_\-]{1,}|[a-z][\w\-]*)\b")
_CHOICE_LIST_RE = re.compile(r"\bamong\s+([\w\-]+(?:\s*,\s*[\w\-]+)+)", re.I)
_NUMERIC_RE = re.compile(
    r"\b(how many|how much|compute|calculate|total|sum|count|average|mean|median|"
    r"percentage|percent|rate|amount|profit|cost|price|value of|number of|what is \d|"
    r"return the (?:number|numeric|amount|total|count))\b", re.I)
_YESNO_RE = re.compile(
    r"^\s*(is|are|was|were|does|do|did|can|could|should|will|would|has|have|had)\b", re.I)
_YESNO_EXPLICIT_RE = re.compile(r"\b(yes or no|yes/no)\b", re.I)


def infer_answer_spec(prompt: str) -> Dict:
    """What *shape* of answer does the request ask for? Lets the verifier give a
    real pass/fail on tasks that have no ground-truth value."""
    p = prompt or ""
    spec: Dict = {}
    m = _OPTIONS_RE.search(p)
    if m and m.group(1).lower() not in ("the", "a", "an") and m.group(2).lower() not in ("the", "a", "an"):
        spec["options"] = [m.group(1), m.group(2)]
    else:
        m = _CHOICE_LIST_RE.search(p)
        if m:
            spec["options"] = [o.strip() for o in m.group(1).split(",") if o.strip()]
    if "options" not in spec:
        if _YESNO_EXPLICIT_RE.search(p) or (_YESNO_RE.match(p) and len(p.split()) <= 25
                                            and not re.search(r"\b(why|how|explain)\b", p, re.I)):
            spec["yesno"] = True
        elif _NUMERIC_RE.search(p):
            spec["numeric"] = True
    return spec


def _matches_spec(text: str, spec: Dict) -> bool:
    low = _normalize(text)
    if spec.get("options"):
        return low in {_normalize(o) for o in spec["options"]}
    if spec.get("yesno"):
        return low.split()[0].strip(".,!") in ("yes", "no") if low else False
    if spec.get("numeric"):
        return bool(re.search(r"\d", text))
    return True


_REFUSAL_PAT = re.compile(
    r"\b(i'?m unable|i am unable|i'?m not able|i am not able|i (?:do not|don't) have (?:access|the ability)|"
    r"(?:cannot|can't|unable to) (?:access|retrieve|connect|send|browse|open|view)|"
    r"as an ai(?: language model)?|i (?:don't|do not) have (?:real-time|live) )")
# This system has no tools that send email, write files or post to apps, so an
# answer claiming it did is a hallucination (seen on real AutomationBench tasks).
_ACTION_CLAIM_PAT = re.compile(
    r"\b(?:(?:email|message|reminder|invite|notification)s? (?:has|have)? ?(?:been )?(?:sent|posted)|"
    r"(?:file|output\.\w+|csv|report|spreadsheet|sheet|row|record)s? (?:has |have )?(?:been )?"
    r"(?:generated|created|saved|written|uploaded|updated|logged)(?: successfully)?|"
    r"(?:posted|sent|uploaded|logged) (?:it |them )?(?:to|in) (?:slack|the channel|your inbox|the sheet))")


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_PAT.search(text))


def claims_unperformed_action(text: str) -> bool:
    return bool(_ACTION_CLAIM_PAT.search(text))


def _check_constraints(candidate: str, task: Dict) -> bool:
    text = (candidate or "").strip()
    if not text:
        return False

    lowered = text.lower().replace("\u2019", "'")          # curly apostrophes: I’m -> I'm
    if any(bad in lowered for bad in ("i cannot", "i can't", "error", "unknown", "n/a")):
        return False
    if is_refusal(lowered) or claims_unperformed_action(lowered):
        return False

    spec = task.get("spec")
    if spec and not task.get("expected") and not _matches_spec(text, spec):
        return False

    for c in task.get("constraints", []):
        cl = c.lower()
        if "must not be empty" in cl and not text:
            return False
        if "numeric" in cl or "number" in cl:
            if not any(ch.isdigit() for ch in text):
                return False
        if "email" in cl and "@" not in text:
            return False

    expected = task.get("expected")
    if expected:
        return _normalize(text) == _normalize(str(expected))

    return True


def _normalize(s: str) -> str:
    t = s.strip().lower().strip("\"'").rstrip(".,;:!")
    return " ".join(t.split())


def build_verifier_fn(task: Dict, infer: bool = False) -> Callable[[str], bool]:
    """infer=True also checks the answer shape implied by the prompt (chat tasks
    carry no ground truth). verifier_fn.has_spec tells callers whether the check
    is informative or merely 'non-empty'."""
    if infer and "spec" not in task:
        task = {**task, "spec": infer_answer_spec(task.get("prompt", ""))}

    def verifier_fn(candidate: str) -> bool:
        return _check_constraints(candidate, task)
    verifier_fn.has_spec = bool(task.get("expected") or task.get("constraints") or task.get("spec"))
    verifier_fn.spec = task.get("spec") or {}
    return verifier_fn


def llm_judge(task: Dict, candidate: str) -> Optional[bool]:
    provider = get_local_provider()
    if not getattr(provider, "_available", False):
        return None
    constraints = task.get("constraints", [])
    prompt = (
        "You are a strict evaluator. Decide if the candidate answer correctly and "
        "completely satisfies the task.\n"
        f"Task: {task.get('prompt', '')}\n"
        + (f"Constraints: {'; '.join(constraints)}\n" if constraints else "")
        + f"Candidate answer: {candidate}\n"
        "Reply with exactly one word: YES or NO."
    )
    try:
        resp = provider.generate(prompt, temperature=0.0, n=1, max_tokens=4)[0]
    except Exception:
        return None
    if resp.is_mock:
        return None
    text = resp.text.strip().lower()
    if text.startswith("yes"):
        return True
    if text.startswith("no"):
        return False
    return None


def verifier_agent(state: AgentState) -> AgentState:
    task = state["task"]
    final = state.get("final_answer", state.get("candidate", ""))
    rule_ok = _check_constraints(final, task)

    if config.LLM_JUDGE and not task.get("expected") and rule_ok:
        # the rules are a hard floor: the judge may reject an answer the rules
        # passed, but never rescue a refusal / fake action the rules caught
        judge = llm_judge(task, final)
        verified = rule_ok if judge is None else judge
    else:
        verified = rule_ok

    log = list(state.get("handoff_log", []))
    log.append(f"verifier -> {'accept' if verified else 'escalator'}")

    return {
        "verified": verified,
        "handoff_log": log,
        "next": "accept" if verified else "escalator",
    }
