from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from . import config
from .agents.planner import CANONICAL_TYPES, _classify
from .agents.state import make_prompt
from .agents.verifier import build_verifier_fn
from .graph import Pipeline
from .llm import estimate_cost, get_local_provider, get_escalation_providers
from .router import RoutingDecision


def _extract_json_array(text: str) -> Optional[list]:
    i = text.find("[")
    j = text.rfind("]")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        obj = json.loads(text[i : j + 1])
        return obj if isinstance(obj, list) else None
    except Exception:
        return None


def _decompose_provider():
    esc = get_escalation_providers()
    if esc:
        return esc[0]
    return get_local_provider()


_QWORDS = (r"what|what's|whats|how|who|why|when|where|which|whose|is|are|can|does|do|"
           r"tell|give|explain|describe|define|list|write|compute|calculate|find|"
           r"decide|summari[sz]e|translate|convert|compare|name|add|multiply|subtract|divide|compose|draft|create|generate")
_SPLIT_RE = re.compile(
    r";|\?\s+(?=\S)|\.\s+(?=[A-Z])|\balso\b|\band then\b|\band separately\b|\n+|"
    rf",?\s*\band\s+(?=(?:{_QWORDS})\b)", re.I)
# "1) ...", "2. ...", "- ...", "• ..." list markers
_LIST_RE = re.compile(r"(?:^|\s)(?:\(?\d{1,2}[.)]|[-*•])\s+(?=[A-Za-z])")


def split_clauses(msg: str) -> List[str]:
    """Heuristic splitter that keeps each clause's question word, e.g.
    'what is X and what is the sum of 2 and 5' -> ['what is X', 'what is the sum of 2 and 5'].
    Numbered/bulleted lists split only when there are at least two markers."""
    msg = msg or ""
    if len(_LIST_RE.findall(msg)) >= 2:
        msg = _LIST_RE.sub("\n", msg)
    parts = [c.strip(" .,;") for c in _SPLIT_RE.split(msg)]
    return [c for c in parts if len(c) > 6 and len(c.split()) >= 2]


_DECOMP_CACHE: "OrderedDict[str, str]" = OrderedDict()
_DECOMP_LOCK = threading.Lock()


def decompose(prompt: str, use_llm: bool = True) -> List[Dict]:
    """Split a multi-part request into self-contained subtasks. Each subtask
    carries its own kind/knowledge/difficulty so it can be routed independently.
    use_llm=False (local-only mode) uses the heuristic clause splitter only.
    LLM plans are cached per message, so a repeated request skips the planner call."""
    if not use_llm:
        return _split_fallback(prompt)
    key = prompt.strip().lower()
    with _DECOMP_LOCK:
        if key in _DECOMP_CACHE:
            _DECOMP_CACHE.move_to_end(key)
            return json.loads(_DECOMP_CACHE[key])
    subs = _decompose_llm(prompt)
    if subs is None:
        return _split_fallback(prompt)
    with _DECOMP_LOCK:
        _DECOMP_CACHE[key] = json.dumps(subs)
        if len(_DECOMP_CACHE) > 256:
            _DECOMP_CACHE.popitem(last=False)
    return subs


def _split_fallback(prompt: str) -> List[Dict]:
    # planner unavailable -> split the clauses ourselves instead of running the
    # whole multi-part message as one task (which produced one-word answers)
    clauses = split_clauses(prompt)
    if len(clauses) >= 2:
        return [{"prompt": c, "difficulty": 0.5} for c in clauses[: config.MAX_PARALLEL_SUBTASKS]]
    return [{"prompt": prompt, "difficulty": 0.5}]


def _decompose_llm(prompt: str) -> Optional[List[Dict]]:
    provider = _decompose_provider()
    q = (
        "You are a task planner for an AI assistant. Split the user's request into its "
        "separate, independent parts (2 to 6), one subtask per question or job. A list that shares one "
        "verb counts as several jobs ('write a poem, a story and add 3 and 4' = a poem, a story, and the addition). Keep the "
        "user's wording, and make every subtask SELF-CONTAINED (replace pronouns like "
        "'it'/'they' with what they refer to). Do not invent extra subtasks.\n"
        "For each subtask give:\n"
        '- "kind": "short" if it has one exact, checkable answer (arithmetic, a yes/no, '
        'picking one option, extracting a value), otherwise "open" (explanations, facts, '
        "dates, definitions, writing, advice).\n"
        '- "knowledge": true if it needs real-world factual knowledge.\n'
        '- "difficulty": 0.0 (trivial for a small 3B model) to 1.0 (hard).\n'
        f'- "type": one of {", ".join(sorted(CANONICAL_TYPES))}.\n'
        f"REQUEST: {prompt}\n\n"
        "Respond with ONLY a JSON array, no prose. Example:\n"
        '[{"subtask":"What is the sum of 10 and 20?","kind":"short","knowledge":false,"difficulty":0.1},'
        '{"subtask":"When did the French Revolution begin?","kind":"open","knowledge":true,"difficulty":0.4}]'
    )
    try:
        resp = provider.generate(q, temperature=0.0, n=1, max_tokens=500)[0]
        arr = None if resp.is_mock else _extract_json_array(resp.text)
    except Exception:
        arr = None
    if arr:
        subs = []
        for item in arr[: config.MAX_PARALLEL_SUBTASKS]:
            if isinstance(item, dict) and item.get("subtask"):
                try:
                    d = float(item.get("difficulty", 0.5))
                except (TypeError, ValueError):
                    d = 0.5
                sub = {"prompt": str(item["subtask"]).strip(),
                       "difficulty": max(0.0, min(1.0, d))}
                if str(item.get("kind", "")).lower() in ("short", "open"):
                    sub["kind"] = str(item["kind"]).lower()
                if "knowledge" in item:
                    sub["knowledge"] = bool(item["knowledge"])
                if str(item.get("type", "")).lower() in CANONICAL_TYPES:
                    sub["type"] = str(item["type"]).lower()
                subs.append(sub)
        if subs:
            return subs
    return None


def _run_cloud_direct(pipeline: Pipeline, task: Dict) -> Dict:
    ladder = pipeline.router.escalation_ladder
    provider = ladder[-1] if ladder else pipeline.router.local
    vfn = build_verifier_fn(task)
    resp = provider.generate(make_prompt(task, None), temperature=0.3, n=1)[0]
    ok = vfn(resp.text)
    score = pipeline.router.score([resp], ok, task["task_type"])
    decision = RoutingDecision(
        task_id=task["id"], task_type=task["task_type"], chosen_tier=resp.tier,
        chosen_model=resp.model, escalated=True, confidence=score,
        final_answer=resp.text,
        reason="Assigned directly to the costly cloud agent (high subtask difficulty).",
        responses=[resp])
    rec = decision.audit_record()
    pipeline.audit.log(rec)
    return rec


def run(prompt: str) -> Dict:
    pipeline = Pipeline()
    subs = decompose(prompt)
    t0 = time.perf_counter()

    def run_one(pair):
        idx, s = pair
        start = time.perf_counter() - t0
        lane = "cloud" if s["difficulty"] >= config.HARD_DIFFICULTY else "local"
        task = {
            "id": f"sub-{idx + 1}",
            "task_type": _classify({"prompt": s["prompt"], "domain": ""}),
            "prompt": s["prompt"],
            "constraints": [],
            "difficulty": s["difficulty"],
        }
        if lane == "cloud" and pipeline.router.escalation_ladder:
            rec = _run_cloud_direct(pipeline, task)
            escalated = True
        else:
            state = pipeline.run(task)
            rec = state.get("decision", {})
            escalated = bool(state.get("escalated"))
        end = time.perf_counter() - t0
        approx_in = max(1, len(s["prompt"]) // 4)
        cost = estimate_cost(rec.get("tier", "local"), approx_in, 8)
        return {
            "index": idx + 1,
            "prompt": s["prompt"],
            "difficulty": round(s["difficulty"], 2),
            "lane": lane,
            "task_type": task["task_type"],
            "tier": rec.get("tier"),
            "model": rec.get("model_used"),
            "answer": rec.get("final_answer"),
            "confidence": rec.get("confidence_composite"),
            "confidence_breakdown": rec.get("confidence_breakdown"),
            "escalated": escalated,
            "reason": rec.get("reason"),
            "start_s": round(start, 2),
            "end_s": round(end, 2),
            "duration_s": round(end - start, 2),
            "cost_usd": round(cost, 6),
        }

    workers = min(config.MAX_PARALLEL_SUBTASKS, max(1, len(subs)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, enumerate(subs)))

    wall = time.perf_counter() - t0
    sequential = sum(r["duration_s"] for r in results)
    results.sort(key=lambda r: r["index"])
    return {
        "prompt": prompt,
        "n_subtasks": len(results),
        "subtasks": results,
        "aggregate": " ; ".join(f"[{r['index']}] {r['answer']}" for r in results),
        "wall_time_s": round(wall, 2),
        "sequential_time_s": round(sequential, 2),
        "speedup": round(sequential / wall, 2) if wall else 1.0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in results), 6),
        "cloud_subtasks": sum(1 for r in results if r["lane"] == "cloud"),
        "local_subtasks": sum(1 for r in results if r["lane"] == "local"),
    }
