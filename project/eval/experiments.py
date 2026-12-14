"""Research study for the routing framework.

1. collect_signals(): for every graded task, sample the local tier (self-
   consistency), run the BLIND verifier (answer shape only - never the key),
   read the learned trust, and also ask the cloud tier. Grading uses the key.
2. Offline policy replay on those logged signals: baselines, an ablation of the
   three confidence signals, and learned per-type gates (2-fold cross-validated).
3. learning_curve(): replay the same chat questions several rounds through the
   real ChatEngine and measure how local-rate / cost change as it learns.

Results are written to data/study.json (read by the analytics page) and plots
to eval/plots/.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from .. import config
from ..agents.state import make_prompt
from ..agents.verifier import build_verifier_fn, infer_answer_spec
from ..llm import estimate_cost
from ..router import ConfidenceRouter
from ..router.confidence_router import _answerize, _normalize
from ..router.thresholds import fit_thresholds, get_threshold_learner
from ..router.weights import LogisticGate, pick_threshold
from .run_eval import _grade, expected_calibration_error, load_tasks

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
STUDY_PATH = config.DATA_DIR / "study.json"


def collect_signals(tasks: List[Dict], log_observations: bool = True) -> List[Dict]:
    router = ConfidenceRouter()
    cloud = router.escalation_ladder[0] if router.escalation_ladder else None
    n = config.N_CONSISTENCY_SAMPLES
    learner = get_threshold_learner()
    rows = []
    for task in tasks:
        blind = {k: v for k, v in task.items() if k != "expected"}
        blind["spec"] = infer_answer_spec(task.get("prompt", ""))
        vfn = build_verifier_fn(blind)
        prompt = make_prompt(blind)
        expected = str(task.get("expected", ""))
        approx_in = max(1, len(prompt) // 4)

        with ThreadPoolExecutor(max_workers=n) as ex:
            locs = [f.result()[0] for f in [ex.submit(router.local.generate, prompt, 0.7, 1) for _ in range(n)]]
        answers = [_answerize(r.text, vfn) for r in locs]
        norm = [_normalize(a) for a in answers]
        major = max(set(norm), key=norm.count)
        consistency = norm.count(major) / len(norm)
        loc_major = next(a for a in answers if _normalize(a) == major)
        verifier = 1.0 if vfn(loc_major) else 0.0
        ttype = task.get("task_type", "general")
        trust = router.trust.get(ttype)
        loc_correct = _grade(loc_major, expected)

        if cloud is not None:
            cl = cloud.generate(prompt, temperature=0.2, n=1)[0]
            cl_ans = _answerize(cl.text, vfn)
            cl_correct = _grade(cl_ans, expected)
            cl_cost = estimate_cost(cloud.tier, approx_in, max(8, len(cl.text) // 4))
        else:
            cl_ans, cl_correct, cl_cost = loc_major, loc_correct, 0.0

        composite = (config.CONF_WEIGHTS["consistency"] * consistency
                     + config.CONF_WEIGHTS["verifier"] * verifier
                     + config.CONF_WEIGHTS["trust"] * trust)
        if log_observations and expected:
            learner.observe(ttype, composite, loc_correct, "study")
        rows.append({
            "task_id": task.get("id"), "task_type": ttype,
            "difficulty": float(task.get("difficulty", 0.5)),
            "consistency": consistency, "verifier": verifier, "trust": trust,
            "local_answer": loc_major, "cloud_answer": cl_ans, "expected": expected,
            "local_correct": loc_correct, "cloud_correct": cl_correct,
            "cloud_cost": cl_cost,
        })
    return rows


def _composite(r: Dict, w: Dict[str, float]) -> float:
    total = sum(w.values()) or 1.0
    return (w["consistency"] * r["consistency"] + w["verifier"] * r["verifier"]
            + w["trust"] * r["trust"]) / total


def _evaluate(rows: List[Dict], keep_local) -> Dict:
    """keep_local(row) -> (bool, confidence)."""
    n = len(rows)
    correct = escalated = 0
    cost = 0.0
    confs, oks = [], []
    for r in rows:
        keep, conf = keep_local(r)
        ok = r["local_correct"] if keep else r["cloud_correct"]
        correct += ok
        if not keep:
            escalated += 1
            cost += r["cloud_cost"]
        confs.append(min(1.0, max(0.0, conf)))
        oks.append(1 if (r["local_correct"] if keep else r["cloud_correct"]) else 0)
    cloud_all = sum(r["cloud_cost"] for r in rows) or 1e-12
    return {
        "success_rate": round(correct / n, 4) if n else 0.0,
        "escalation_rate": round(escalated / n, 4) if n else 0.0,
        "cost_usd": round(cost, 6),
        "cost_saving": round(1 - cost / cloud_all, 4),
        "ece": round(expected_calibration_error(confs, oks), 4),
    }


def _gate_policy(w: Dict[str, float], threshold: float):
    def f(r):
        c = _composite(r, w)
        return c >= threshold, c
    return f


def baselines(rows: List[Dict]) -> Dict:
    rnd = random.Random(config.RANDOM_SEED)
    coin = {r["task_id"]: rnd.random() < 0.5 for r in rows}
    return {
        "always_local": _evaluate(rows, lambda r: (True, 0.5)),
        "always_cloud": _evaluate(rows, lambda r: (False, 0.9)),
        "random_route": _evaluate(rows, lambda r: (coin[r["task_id"]], 0.5)),
        # RouteLLM / FrugalGPT-style: route on an estimated difficulty only
        "difficulty_router": _evaluate(rows, lambda r: (r["difficulty"] < config.HARD_DIFFICULTY,
                                                        1 - r["difficulty"])),
        "composite_gate": _evaluate(rows, _gate_policy(config.CONF_WEIGHTS, config.CONF_THRESHOLD)),
    }


def ablation(rows: List[Dict]) -> Dict:
    W = config.CONF_WEIGHTS
    t = config.CONF_THRESHOLD
    one = lambda k: {"consistency": 0, "verifier": 0, "trust": 0, k: 1}
    drop = lambda k: {**W, k: 0}
    return {
        "all_three (ours)": _evaluate(rows, _gate_policy(W, t)),
        "consistency_only": _evaluate(rows, _gate_policy(one("consistency"), t)),
        "verifier_only": _evaluate(rows, _gate_policy(one("verifier"), t)),
        "trust_only": _evaluate(rows, _gate_policy(one("trust"), t)),
        "without_consistency": _evaluate(rows, _gate_policy(drop("consistency"), t)),
        "without_verifier": _evaluate(rows, _gate_policy(drop("verifier"), t)),
        "without_trust": _evaluate(rows, _gate_policy(drop("trust"), t)),
    }


def learned_gates_cv(rows: List[Dict]) -> Dict:
    """2-fold cross-validation: learn per-type gates on one half, apply to the
    other half, so the gate is never tested on the data it learned from."""
    rnd = random.Random(config.RANDOM_SEED)
    idx = list(range(len(rows)))
    rnd.shuffle(idx)
    folds = [set(idx[::2]), set(idx[1::2])]
    W = config.CONF_WEIGHTS
    decided = {}
    for k in (0, 1):
        train = [rows[i] for i in range(len(rows)) if i in folds[k]]
        gates = fit_thresholds((r["task_type"], _composite(r, W), r["local_correct"]) for r in train)
        for i in folds[1 - k]:
            r = rows[i]
            g = gates.get(r["task_type"], config.CONF_THRESHOLD)
            c = _composite(r, W)
            decided[r["task_id"]] = (c >= g, c)
    return _evaluate(rows, lambda r: decided[r["task_id"]])


def learned_weights_cv(rows: List[Dict]) -> Dict:
    """2-fold CV of a logistic-regression gate: weights AND cut-off are learned on
    one half, applied to the other. Returns metrics plus the weights fitted on all rows."""
    rnd = random.Random(config.RANDOM_SEED)
    idx = list(range(len(rows)))
    rnd.shuffle(idx)
    folds = [set(idx[::2]), set(idx[1::2])]
    decided = {}
    for k in (0, 1):
        train = [rows[i] for i in range(len(rows)) if i in folds[k]]
        if not train:
            continue
        gate = LogisticGate().fit(train)
        cut = pick_threshold((gate.prob(r), bool(r["local_correct"])) for r in train)
        for i in folds[1 - k]:
            pr = gate.prob(rows[i])
            decided[rows[i]["task_id"]] = (pr >= cut, pr)
    metrics = _evaluate(rows, lambda r: decided.get(r["task_id"], (False, 0.5)))
    metrics["fitted_on_all"] = LogisticGate().fit(rows).as_dict() if rows else {}
    return metrics


def reliability_plot(rows: List[Dict]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    bins = [[] for _ in range(10)]
    for r in rows:
        c = _composite(r, config.CONF_WEIGHTS)
        bins[min(9, int(c * 10))].append((c, 1 if r["local_correct"] else 0))
    xs = [sum(c for c, _ in b) / len(b) for b in bins if b]
    ys = [sum(y for _, y in b) / len(b) for b in bins if b]
    PLOTS.mkdir(exist_ok=True)
    out = PLOTS / "reliability.png"
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    plt.plot(xs, ys, "o-", color="black", label="composite confidence")
    plt.xlabel("composite confidence of the local answer")
    plt.ylabel("fraction of local answers correct")
    plt.title("Reliability of the confidence gate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()
    return str(out)


def reliability_bins(rows: List[Dict]) -> List[Dict]:
    bins = [[] for _ in range(10)]
    for r in rows:
        c = _composite(r, config.CONF_WEIGHTS)
        bins[min(9, int(c * 10))].append((c, 1 if r["local_correct"] else 0))
    return [{"confidence": round(sum(c for c, _ in b) / len(b), 3),
             "accuracy": round(sum(y for _, y in b) / len(b), 3), "n": len(b)}
            for b in bins if b]


# ---- learning over time (real ChatEngine) --------------------------------- #
CURVE_QUESTIONS = [
    "What is the boiling point of water in Kelvin?",
    "Explain what an API is in two sentences.",
    "Who wrote the novel 1984?",
    "What does CPU stand for?",
    "Explain the difference between RAM and ROM briefly.",
    "What is the capital city of Canada?",
    "Summarise what photosynthesis does in one sentence.",
    "What year did the first moon landing happen?",
    "Explain what a firewall does in simple terms.",
    "What is the largest ocean on Earth?",
]


def learning_curve(rounds: int = 3, questions: List[str] = None) -> List[Dict]:
    from ..chat import get_engine
    eng = get_engine()
    qs = questions or CURVE_QUESTIONS
    out = []
    for rd in range(1, rounds + 1):
        local = cloud = hits = 0
        cost = 0.0
        t0 = time.time()
        for q in qs:
            res = next((e for e in eng.stream(q) if e["type"] == "result"), {})
            if res.get("escalated"):
                cloud += 1
            else:
                local += 1
            hits += 1 if res.get("learned_hit") else 0
            cost += float(res.get("cost_usd") or 0.0)
        out.append({"round": rd, "local_rate": round(local / len(qs), 3), "cloud_calls": cloud,
                    "memory_hits": hits, "cost_usd": round(cost, 6),
                    "avg_latency_s": round((time.time() - t0) / len(qs), 2)})
    return out


def learning_plot(curve: List[Dict]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    PLOTS.mkdir(exist_ok=True)
    out = PLOTS / "learning_curve.png"
    xs = [c["round"] for c in curve]
    # two panels, one measure each (no dual y-axis)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4))
    a1.bar(xs, [c["local_rate"] * 100 for c in curve], color="#22a08a")
    a1.set_title("answered locally (%)")
    a1.set_ylim(0, 100)
    a2.bar(xs, [c["cost_usd"] for c in curve], color="#c9812c")
    a2.set_title("cloud cost per round ($)")
    for a in (a1, a2):
        a.set_xticks(xs)
        a.set_xlabel("round (same questions asked again)")
    fig.suptitle("Learning over time")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return str(out)


def reanalyse(path: Path = STUDY_PATH) -> Dict:
    """Recompute every policy from the saved signals in study.json (no model calls)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["rows"]
    data.update({
        "baselines": baselines(rows), "ablation": ablation(rows),
        "learned_gates_cv": learned_gates_cv(rows), "learned_weights_cv": learned_weights_cv(rows),
        "reliability": reliability_bins(rows),
    })
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def run(tasks: List[Dict], curve_rounds: int = 3) -> Dict:
    rows = collect_signals(tasks)
    result = {
        "generated_at": time.time(),
        "mode": "blind signals (answer key used only for grading)",
        "n_tasks": len(rows),
        "baselines": baselines(rows),
        "ablation": ablation(rows),
        "learned_gates_cv": learned_gates_cv(rows),
        "learned_weights_cv": learned_weights_cv(rows),
        "learned_gates": get_threshold_learner().snapshot(),
        "reliability": reliability_bins(rows),
        "plot": reliability_plot(rows),
        "rows": rows,
    }
    if curve_rounds:
        curve = learning_curve(curve_rounds)
        result["learning_curve"] = curve
        result["learning_plot"] = learning_plot(curve)
    STUDY_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _table(title: str, d: Dict) -> None:
    print(title)
    print(f"  {'policy':<22}{'success':>9}{'escalate':>10}{'saving':>9}{'ece':>8}{'cost($)':>11}")
    for name, m in d.items():
        print(f"  {name:<22}{m['success_rate']*100:>8.1f}%{m['escalation_rate']*100:>9.1f}%"
              f"{m['cost_saving']*100:>8.1f}%{m['ece']:>8.3f}{m['cost_usd']:>11.6f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--source", default="sample")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=3, help="learning-curve rounds (0 to skip)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--reanalyse", action="store_true",
                    help="recompute all policies from the saved study.json (no model calls)")
    args = ap.parse_args()
    if args.reanalyse:
        result = reanalyse()
        _table("Routing strategies:", result["baselines"])
        _table("Ablation of the confidence signals:", result["ablation"])
        _table("Learned gates / learned weights (2-fold cross-validated):",
               {"learned_gates": result["learned_gates_cv"], "learned_weights": result["learned_weights_cv"]})
        print(f"  learned weights (all data): {result['learned_weights_cv'].get('fitted_on_all')}")
        return

    result = run(load_tasks(args.tasks, args.limit, args.source), curve_rounds=args.rounds)
    if args.json:
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        return
    print(f"\nStudy on {result['n_tasks']} graded tasks - {result['mode']}\n")
    _table("Routing strategies:", result["baselines"])
    _table("Ablation of the confidence signals:", result["ablation"])
    _table("Learned gates / learned weights (2-fold cross-validated):",
           {"learned_gates": result["learned_gates_cv"], "learned_weights": result["learned_weights_cv"]})
    print(f"  learned weights (all data): {result['learned_weights_cv'].get('fitted_on_all')}\n")
    if result.get("learning_curve"):
        print("Learning over time (same questions, repeated rounds):")
        for c in result["learning_curve"]:
            print(f"  round {c['round']}: local {c['local_rate']*100:.0f}%  cloud calls {c['cloud_calls']}  "
                  f"memory hits {c['memory_hits']}  cost ${c['cost_usd']:.6f}  avg {c['avg_latency_s']}s")
    print(f"\nSaved {STUDY_PATH}")


if __name__ == "__main__":
    main()
