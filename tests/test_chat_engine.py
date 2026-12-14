"""Regression tests for the chat engine fixes (multi-part routing, calculator,
learned-cache safety, answer-shape verifier, sessions)."""
import pytest

from project import config
from project.agents.verifier import build_verifier_fn, infer_answer_spec
from project.chat import ChatEngine
from project.learning import Exemplar, safe_to_reuse
from project.llm.providers import LLMResponse
from project.orchestrator import split_clauses
from project.tools.registry import calculator


# ---- calculator tool ------------------------------------------------------ #
@pytest.mark.parametrize("prompt,expected", [
    ("what is the sum of 2 , 5, 19 and 102", "128"),
    ("what is 12*(3+4) - 5", "79"),
    ("what is 15% of 240", "36"),
    ("what is 18% GST on 2450?", "441"),        # the guided demo's first step
    ("12.5 percent tax on 800", "100"),
    ("what is 6 times 7", "42"),                 # operator words, not just symbols
    ("what is 5 plus 5 times 2", "15"),          # precedence kept
    ("12 divided by 4", "3"),
    ("2^10", "1024"),
    ("what is 7 x 8", "56"),
    ("Return the mean of 2, 4, 6 and 9.", "5.25"),
    ("what is the average of 10, 20 and 60", "30"),
])
def test_calculator_exact(prompt, expected):
    assert ChatEngine._try_arithmetic(prompt) == expected


@pytest.mark.parametrize("prompt", [
    "when did world war 1 happen",
    "what happened between 1914-1918",
    "how many times did india win the world cup in 1983 and 2011",
    "explain photosynthesis",
])
def test_calculator_ignores_non_arithmetic(prompt):
    assert ChatEngine._try_arithmetic(prompt) is None


def test_calculator_rejects_huge_exponents():
    with pytest.raises(ValueError):
        calculator({"expression": "9**9**9"})     # would otherwise hang the server
    assert calculator({"expression": "2**10"}) == "1024"


# ---- multi-part splitting -------------------------------------------------- #
def test_split_keeps_question_words():
    parts = split_clauses("what is an water bottle and what is the sum of 2 , 5, 19 and 102 "
                          "and when did world war 1 happen")
    assert parts == ["what is an water bottle", "what is the sum of 2 , 5, 19 and 102",
                     "when did world war 1 happen"]


def test_split_numbered_and_bulleted_lists():
    # regression: the calculator used to answer "17 squared" and drop the other three parts
    assert split_clauses("1) what is the capital of japan 2) convert 5 km to miles "
                         "3) write a two line poem about coffee 4) what is 17 squared") == [
        "what is the capital of japan", "convert 5 km to miles",
        "write a two line poem about coffee", "what is 17 squared"]
    assert split_clauses("- define AI\n- define ML") == ["define AI", "define ML"]


def test_split_leaves_single_questions_alone():
    assert split_clauses("tell me about cats and dogs") == ["tell me about cats and dogs"]
    assert split_clauses("what is the sum of 2 and 5") == ["what is the sum of 2 and 5"]


# ---- learned-cache safety -------------------------------------------------- #
def _ex(prompt, sim):
    return Exemplar("e1", "general", prompt, "5", "groq", 0.0, similarity=sim)


def test_cache_refuses_different_numbers():
    assert not safe_to_reuse("Return the mean of 2, 4, 6 and 9.",
                             _ex("Return the mean of 2, 4, 6 and 8.", 0.99), 0.90)


def test_cache_reuses_same_question():
    assert safe_to_reuse("return the mean of 2, 4, 6 and 8",
                         _ex("Return the mean of 2, 4, 6 and 8.", 0.95), 0.90)


def test_cache_refuses_different_topic_words():
    assert not safe_to_reuse("When did World War I end?",
                             _ex("When did World War I start?", 0.93), 0.90)


# ---- answer-shape verifier ------------------------------------------------- #
def test_infer_spec_options_numeric_yesno():
    assert infer_answer_spec("Stock is 5 and threshold 10. Return REORDER or HOLD.")["options"] == ["REORDER", "HOLD"]
    assert infer_answer_spec("How many legs does a spider have?") == {"numeric": True}
    assert infer_answer_spec("Is Paris the capital of France?") == {"yesno": True}
    assert infer_answer_spec("write a poem about rain") == {}


def test_verifier_checks_shape_without_ground_truth():
    v = build_verifier_fn({"prompt": "Return ELIGIBLE or NOT_ELIGIBLE.", "constraints": []}, infer=True)
    assert v.has_spec and v("ELIGIBLE") and not v("maybe")
    free = build_verifier_fn({"prompt": "write a poem", "constraints": []}, infer=True)
    assert not free.has_spec and free("any non-empty text")


# ---- engine end-to-end with stub models (no network, temp databases) ------- #
class _StubLocal:
    tier, model, _available = "local", "stub-local", True

    def generate(self, prompt, temperature=0.0, n=1, max_tokens=None):
        return [LLMResponse(text="A full sentence answer from the local model.", model=self.model,
                            tier=self.tier, is_mock=False) for _ in range(n)]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TRUST_DB_PATH", tmp_path / "trust.db")
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "audit.db")
    monkeypatch.setattr(config, "LEARNING_ENABLED", False)
    eng = ChatEngine()
    eng.cloud = []                              # offline: no escalation tiers
    eng.local_raw = eng.local = _StubLocal()
    return eng


def test_multi_part_answers_every_part_in_full(engine):
    events = list(engine.stream("what is an water bottle and what is the sum of 2 , 5, 19 and 102 "
                                "and when did world war 1 happen"))
    subs = sorted((e for e in events if e["type"] == "subtask_result"), key=lambda e: e["index"])
    assert len(subs) == 3
    assert subs[1]["answer"] == "128"
    # open questions get prose, not a single chopped-off word
    assert len(subs[0]["answer"].split()) > 3 and len(subs[2]["answer"].split()) > 3
    result = next(e for e in events if e["type"] == "result")
    assert result["mode"] == "decompose" and "128" in result["answer"]


def test_ids_unique_across_engines(engine):
    a = next(e for e in engine.stream("what is 2+2") if e["type"] == "start")["task_id"]
    b = next(e for e in engine.stream("what is 3+3") if e["type"] == "start")["task_id"]
    assert a != b and a.startswith("chat-")


def test_single_open_question_gets_prose(engine):
    res = next(e for e in engine.stream("explain photosynthesis") if e["type"] == "result")
    assert res["kind"] == "open" and len(res["answer"].split()) > 3


# ---- sessions --------------------------------------------------------------- #
def test_history_sessions_and_context(tmp_path):
    from project.history import ChatHistory
    h = ChatHistory(tmp_path / "hist.db")
    ev = lambda a: [{"type": "result", "answer": a, "mode": "route"}]
    h.save("t1", "when did ww1 start?", ev("1914"), session="s1")
    h.save("t2", "why did it start?", ev("an assassination"), session="s1")
    h.save("t3", "unrelated", ev("x"), session="s2")
    assert [c["user"] for c in h.context("s1")] == ["when did ww1 start?", "why did it start?"]
    assert {s["session"]: s["turns"] for s in h.sessions()} == {"s1": 2, "s2": 1}
    assert h.delete_session("s1") == 2 and h.context("s1") == []


@pytest.mark.parametrize("answer", [
    "I’m unable to complete this request because I don’t have access",   # curly apostrophes
    "I am not able to browse the internet",
    "output.csv generated successfully.",                                # action it cannot perform
    "The reminder emails have been sent.",
])
def test_verifier_rejects_refusals_and_fake_actions(answer):
    assert not build_verifier_fn({"prompt": "do the task", "constraints": []}, infer=True)(answer)


@pytest.mark.parametrize("answer", ["Canberra", "The report shows revenue grew 20%",
                                    "A CSV file is a comma-separated text format."])
def test_verifier_keeps_normal_answers(answer):
    assert build_verifier_fn({"prompt": "answer this", "constraints": []}, infer=True)(answer)
