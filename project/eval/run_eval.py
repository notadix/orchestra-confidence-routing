from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from .. import config
from ..graph import Pipeline
from ..memory import ChromaStore
from ..llm import estimate_cost


HERE = Path(__file__).resolve().parent


def load_tasks(path: str = None, limit: int = None, source: str = "sample") -> List[Dict]:
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tasks = data["tasks"] if isinstance(data, dict) else data
        return tasks[:limit] if limit else tasks
    from .datasets import load as load_source
    return load_source(source, limit)


def expected_calibration_error(confidences: List[float],
                               correctness: List[int],
                               n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    n = len(confidences)
    bins = [[] for _ in range(n_bins)]
    for c, y in zip(confidences, correctness):
        idx = min(n_bins - 1, int(c * n_bins))
        bins[idx].append((c, y))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        acc = sum(y for _, y in b) / len(b)
        ece += (len(b) / n) * abs(acc - avg_conf)
    return ece


def _grade(final: str, expected: str) -> bool:
    """Tolerant grading: numbers compare numerically (200 == 200.00), text is
    compared case/punctuation-insensitively."""
    import re
    f = (final or "").strip().lower().strip(" .\"'`*")
    e = (expected or "").strip().lower().strip(" .\"'`*")
    if f == e:
        return True
    try:
        fv = float(re.sub(r"[,$%\s]", "", f))
        ev = float(re.sub(r"[,$%\s]", "", e))
        return abs(fv - ev) <= max(0.01, 0.001 * abs(ev))
    except ValueError:
        return False


def _real_backends_available() -> bool:
    from ..llm import get_local_provider, get_escalation_providers
    if getattr(get_local_provider(), "_available", False):
        return True
    return any(getattr(p, "_client", None) is not None or getattr(p, "_model", None) is not None
               for p in get_escalation_providers())


def run(tasks: List[Dict], use_memory: bool = True, blind: Optional[bool] = None) -> Dict:
    """blind=True (default with real models): the pipeline never sees the answer
    key - the verifier only checks the answer *shape* - and the key is used only
    to grade afterwards. blind=False is 'oracle' mode (the verifier compares to
    the key), needed by the deterministic mock simulator."""
    from ..agents.verifier import infer_answer_spec
    if blind is None:
        blind = _real_backends_available()
    memory = ChromaStore() if use_memory else None
    pipeline = Pipeline(memory=memory)

    rows = []
    total_cost = 0.0
    baseline_cost = 0.0
    confidences, correctness = [], []
    n_escalated = 0
    n_success = 0
    n_graded = 0

    for task in tasks:
        run_task = dict(task)
        if blind:
            run_task.pop("expected", None)
            run_task["spec"] = infer_answer_spec(task.get("prompt", ""))
        state = pipeline.run(run_task)
        decision = state.get("decision", {})
        breakdown = decision.get("confidence_breakdown", {})
        conf = decision.get("confidence_composite", 0.0)
        final = state.get("final_answer", "")
        expected = str(task.get("expected", "")).strip().lower()
        graded = bool(expected)
        ok = _grade(final, expected) if graded else None
        # graded local answer -> labelled example for the learned per-type gate
        if blind and expected and decision.get("local_answer") is not None:
            from ..router.thresholds import get_threshold_learner
            get_threshold_learner().observe(
                task.get("task_type", "general"), decision.get("local_composite") or 0.0,
                _grade(str(decision["local_answer"]), expected), "eval")

        run_cost = sum(r.cost_usd for r in _responses_of(pipeline, task, state))
        total_cost += run_cost

        approx_in = max(1, len(task.get("prompt", "")) // 4)
        approx_out = 8
        baseline_cost += estimate_cost("groq", approx_in, approx_out)

        n_escalated += 1 if state.get("escalated") else 0
        if graded:
            n_graded += 1
            n_success += 1 if ok else 0
            confidences.append(float(conf))
            correctness.append(1 if ok else 0)

        rows.append({
            "task_id": task["id"],
            "domain": task.get("domain"),
            "tier": decision.get("tier"),
            "escalated": bool(state.get("escalated")),
            "confidence": round(float(conf), 3),
            "consistency": breakdown.get("consistency"),
            "trust": breakdown.get("trust"),
            "final": final,
            "expected": task.get("expected"),
            "correct": ok,
            "graded": graded,
        })

    n = len(tasks)
    metrics = {
        "mode": "blind" if blind else "oracle",
        "n_tasks": n,
        "n_graded": n_graded,
        # None when no task had an answer key (routing/cost are still measured)
        "success_rate": round(n_success / n_graded, 4) if n_graded else None,
        "escalation_rate": round(n_escalated / n, 4) if n else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "baseline_always_escalate_cost_usd": round(baseline_cost, 6),
        "cost_saving_vs_baseline": (
            round(1 - (total_cost / baseline_cost), 4) if baseline_cost else 0.0),
        "ece": round(expected_calibration_error(confidences, correctness), 4) if n_graded else None,
        "avg_confidence": round(sum(r["confidence"] for r in rows) / n, 4) if n else 0.0,
    }
    out = {"metrics": metrics, "rows": rows,
           "trust_snapshot": pipeline.trust.snapshot(),
           "audit_summary": pipeline.audit.summary(),
           "memory_items": memory.count() if memory else 0,
           "backend": _backend_note()}
    try:
        name = "last_eval.json" if n_graded else "last_eval_ungraded.json"
        (config.DATA_DIR / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception:
        pass
    return out


def _responses_of(pipeline, task, state) -> list:
    decision = state.get("decision", {})
    tier = decision.get("tier", "local")
    approx_in = max(1, len(task.get("prompt", "")) // 4)
    approx_out = 8

    class _R:
        def __init__(self, tier):
            self.cost_usd = estimate_cost(tier, approx_in, approx_out)
    reps = []
    if state.get("escalated"):
        reps.append(_R(tier))
    else:
        reps.append(_R("local"))
    return reps


def _backend_note() -> str:
    real = []
    if os.getenv("GROQ_API_KEY"):
        real.append("Groq")
    from ..llm import get_local_provider
    if getattr(get_local_provider(), "_available", False):     # running, not just installed
        real.append("Ollama")
    return ("Real backends: " + ", ".join(real)) if real else \
        "No real backends configured; running in deterministic mock mode."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None, help="path to a tasks JSON file")
    ap.add_argument("--source", default="sample",
                    help="sample | automationbench | agenticdatabench")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--json", action="store_true", help="print raw JSON only")
    ap.add_argument("--oracle", action="store_true",
                    help="let the verifier see the answer key (old behaviour; mock mode uses it automatically)")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks, args.limit, args.source)
    result = run(tasks, use_memory=not args.no_memory, blind=False if args.oracle else None)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    m = result["metrics"]
    print()
    print("Confidence-Calibrated Adaptive Orchestration - Evaluation")
    print(result["backend"])
    print(f"Mode: {m['mode']} " + ("(answer key used only for grading)" if m["mode"] == "blind"
                                  else "(verifier compares against the answer key)"))
    print()
    print(f"Tasks evaluated         {m['n_tasks']}")
    if m["success_rate"] is None:
        print("Task success rate       n/a (no answer keys - routing and cost only)")
    else:
        print(f"Task success rate       {m['success_rate']*100:.1f}%  ({m['n_graded']} graded)")
    print(f"Escalation rate         {m['escalation_rate']*100:.1f}%")
    print(f"Average confidence      {m['avg_confidence']:.3f}")
    print(f"Expected calib. error   {m['ece']:.4f}" if m["ece"] is not None else "Expected calib. error   n/a")
    print(f"Framework cost (est.)   ${m['total_cost_usd']:.6f}")
    print(f"Always-escalate cost    ${m['baseline_always_escalate_cost_usd']:.6f}")
    print(f"Cost saving vs baseline  {m['cost_saving_vs_baseline']*100:.1f}%")
    print(f"Memory items stored     {result['memory_items']}")
    print()
    print(f"Trust by task type: {result['trust_snapshot']}")
    print(f"Audit summary: {result['audit_summary']}")
    print()
    print(f"{'task':<12}{'domain':<12}{'tier':<8}{'esc':<5}{'conf':<7}{'result':<7}")
    for r in result["rows"]:
        print(f"{r['task_id']:<12}{str(r['domain']):<12}{str(r['tier']):<8}"
              f"{('yes' if r['escalated'] else 'no'):<5}{r['confidence']:<7}"
              f"{('-' if r['correct'] is None else 'pass' if r['correct'] else 'fail'):<7}")
    print()
    print("Inspect any decision over MCP:  python -m project.mcp.audit_server")


if __name__ == "__main__":
    main()
