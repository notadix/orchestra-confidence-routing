from project.eval.experiments import _evaluate, _gate_policy, ablation, baselines, learned_gates_cv
from project.router.thresholds import fit_thresholds


def _rows():
    return [
        {"task_id": "a", "task_type": "finance", "difficulty": 0.2,
         "consistency": 1.0, "verifier": 1.0, "trust": 0.5,
         "local_correct": True, "cloud_correct": True, "cloud_cost": 0.001},
        {"task_id": "b", "task_type": "finance", "difficulty": 0.8,
         "consistency": 0.33, "verifier": 0.0, "trust": 0.5,
         "local_correct": False, "cloud_correct": True, "cloud_cost": 0.001},
    ]


def test_composite_gate_routes_and_scores():
    m = _evaluate(_rows(), _gate_policy({"consistency": 0.4, "verifier": 0.35, "trust": 0.25}, 0.65))
    assert m["success_rate"] == 1.0
    assert m["escalation_rate"] == 0.5
    assert m["cost_saving"] == 0.5
    assert 0.0 <= m["ece"] <= 1.0


def test_baselines():
    b = baselines(_rows())
    assert b["always_local"]["success_rate"] == 0.5
    assert b["always_cloud"]["success_rate"] == 1.0
    assert b["always_cloud"]["escalation_rate"] == 1.0
    assert b["difficulty_router"]["escalation_rate"] == 0.5


def test_ablation_has_all_configs():
    a = ablation(_rows())
    assert {"all_three (ours)", "consistency_only", "verifier_only", "trust_only",
            "without_consistency", "without_verifier", "without_trust"} <= set(a)


def test_fit_thresholds_learns_low_gate_for_reliable_type():
    good = [("support", 0.5 + 0.05 * i, True) for i in range(8)]
    bad = [("analytics", 0.5 + 0.05 * i, i % 2 == 0) for i in range(8)]
    gates = fit_thresholds(good + bad)
    assert gates["support"] <= 0.5            # always right -> trust it early
    assert gates["analytics"] > gates["support"]


def test_fit_thresholds_needs_evidence():
    assert fit_thresholds([("hr", 0.9, True)] * 3) == {}


def test_learned_gates_cv_runs():
    rows = [dict(r, task_id=f"{r['task_id']}{i}") for i in range(6) for r in _rows()]
    m = learned_gates_cv(rows)
    assert 0.0 <= m["success_rate"] <= 1.0
