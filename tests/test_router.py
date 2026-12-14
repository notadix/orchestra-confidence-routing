from project.router import ConfidenceRouter, TrustStore
from project.llm import LLMResponse


class Fake:
    def __init__(self, text, tier="local", model="fake"):
        self.text = text
        self.tier = tier
        self.model = model

    def generate(self, prompt, temperature=0.0, n=1):
        return [LLMResponse(text=self.text, model=self.model, tier=self.tier,
                            is_mock=True) for _ in range(n)]


def _router(tmp_path):
    r = ConfidenceRouter(trust_store=TrustStore(db_path=tmp_path / "trust.db"))
    return r


def test_keeps_local_when_confident(tmp_path):
    r = _router(tmp_path)
    r.local = Fake("42")
    r.escalation_ladder = [Fake("99", tier="groq")]
    d = r.route("t1", "general", "prompt", lambda a: a.strip() == "42", n_samples=3)
    assert d.chosen_tier == "local"
    assert d.final_answer == "42"
    assert d.escalated is False


def test_escalates_when_local_fails(tmp_path):
    r = _router(tmp_path)
    r.local = Fake("wrong")
    r.escalation_ladder = [Fake("42", tier="groq", model="cloud")]
    d = r.route("t2", "general", "prompt", lambda a: a.strip() == "42", n_samples=3)
    assert d.escalated is True
    assert d.chosen_tier == "groq"
    assert d.final_answer == "42"


def test_local_only_no_ladder(tmp_path):
    r = _router(tmp_path)
    r.local = Fake("maybe")
    r.escalation_ladder = []
    d = r.route("t3", "general", "prompt", lambda a: False, n_samples=3)
    assert d.escalated is False
    assert d.chosen_tier == "local"
