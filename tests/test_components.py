from project.router import TrustStore
from project.mcp import AuditLog
from project.agents.verifier import _check_constraints
from project.agents.planner import _classify
from project.eval.run_eval import expected_calibration_error
from project.llm.providers import _mock_generate
from project.memory import ChromaStore


def test_trust_store_math(tmp_path):
    ts = TrustStore(db_path=tmp_path / "t.db")
    assert ts.get("finance") == 0.5
    ts.update("finance", True)
    ts.update("finance", True)
    assert ts.get("finance") > 0.5
    ts2 = TrustStore(db_path=tmp_path / "t2.db")
    ts2.update("hr", False)
    assert ts2.get("hr") < 0.5


def test_audit_log(tmp_path):
    a = AuditLog(db_path=tmp_path / "a.db")
    a.log({"task_id": "T1", "task_type": "finance", "model_used": "m",
           "tier": "local", "escalated": False, "confidence_composite": 0.8,
           "confidence_breakdown": {}, "reason": "r", "final_answer": "42"})
    assert a.get("T1")["final_answer"] == "42"
    assert len(a.list_all()) == 1
    s = a.summary()
    assert s["total_decisions"] == 1 and s["escalated"] == 0


def test_verifier_constraints():
    assert _check_constraints("42", {"constraints": ["Answer must be numeric"], "expected": "42"})
    assert not _check_constraints("forty", {"constraints": ["Answer must be numeric"]})
    assert not _check_constraints("", {})
    assert not _check_constraints("I cannot help", {})
    assert _check_constraints("x@y.io", {"constraints": ["Answer must contain an email"]})


def test_planner_classify():
    assert _classify({"prompt": "process the invoice payment", "domain": ""}) == "finance"
    assert _classify({"prompt": "onboard the candidate", "domain": ""}) == "hr"
    assert _classify({"prompt": "nothing relevant", "domain": ""}) == "general"


def test_ece_bounds():
    assert expected_calibration_error([], []) == 0.0
    perfect = expected_calibration_error([0.95, 0.05], [1, 0])
    assert 0.0 <= perfect < 0.2


def test_mock_provider_deterministic():
    a = _mock_generate("[[EXPECT:42]] [[DIFFICULTY:0.1]] q", "groq", "m", 0.0, 0)
    b = _mock_generate("[[EXPECT:42]] [[DIFFICULTY:0.1]] q", "groq", "m", 0.0, 0)
    assert a == b


def test_memory_keyword_fallback():
    m = ChromaStore.__new__(ChromaStore)
    m._backend = "memory"
    m._fallback = []
    m.store({"id": "1", "prompt": "alpha beta gamma"}, "X")
    m.store({"id": "2", "prompt": "delta epsilon"}, "Y")
    assert m.count() == 2
    hits = m.retrieve("beta gamma", k=1)
    assert hits and "alpha beta gamma" in hits[0]
