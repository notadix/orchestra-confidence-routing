"""Tests for the feature build-out: assistant tools, learned gates, routing
modes, LangGraph chat workflow, streaming, documents, API hardening."""
import datetime as dt

import pytest
from fastapi.testclient import TestClient

from project import config
from project.chat import ChatEngine
from project.llm.providers import LLMResponse
from project.router.thresholds import ThresholdLearner
from project.tools.assist import (_search_terms, chunk_text, convert_units, date_tool,
                                  extract_text)


# ---- deterministic tools ------------------------------------------------------ #
@pytest.mark.parametrize("q,expected", [
    ("convert 5 km to miles", "3.1069 miles"),
    ("100 fahrenheit to celsius", "37.78 °C"),
    ("2 hours in minutes", "120 minutes"),
    ("1 gb in mb", "1024 mb"),
])
def test_unit_converter(q, expected):
    assert convert_units(q) == expected


def test_unit_converter_rejects_mismatched_dimensions():
    assert convert_units("5 km to kg") is None


def test_date_tool():
    today = dt.date(2026, 9, 24)
    assert date_tool("how many days until december 25", today) == "92 days"
    assert date_tool("what day of the week was 15 August 1947", today) == "Friday"   # not 'Aug' + 'ust'
    assert date_tool("days between 2026-01-01 and 2026-03-01", today) == "59 days"
    assert date_tool("tell me a joke", today) is None


def test_tool_order_dates_before_calculator():
    # '2026-01-01' must never be evaluated as a subtraction
    assert ChatEngine._try_tool("days between 2026-01-01 and 2026-03-01")[0] == "date tool"


def test_wikipedia_search_terms_strip_question_words():
    assert _search_terms("who is the current secretary-general of the united nations?") == \
        "secretary-general of united nations"


def test_document_text_and_chunks():
    assert extract_text("notes.txt", "hello world".encode()) == "hello world"
    chunks = chunk_text("a" * 2000, size=900, overlap=150)
    assert len(chunks) == 3 and all(len(c) <= 900 for c in chunks)


# ---- learned gates persist and learn -------------------------------------------- #
def test_threshold_learner_persists(tmp_path):
    db = tmp_path / "th.db"
    lr = ThresholdLearner(db)
    for i in range(8):
        lr.observe("support", 0.5 + 0.05 * i, True)
    assert lr.get("support") <= 0.5
    assert ThresholdLearner(db).get("support") == lr.get("support")      # survives restart
    assert lr.get("unseen_type") == config.CONF_THRESHOLD


# ---- engine with stub models: modes, workflow, streaming ------------------------ #
class _Stub:
    def __init__(self, tier, text):
        self.tier, self.model, self.text, self.calls = tier, f"stub-{tier}", text, 0
        self._available = True

    def generate(self, prompt, temperature=0.0, n=1, max_tokens=None):
        self.calls += 1
        return [LLMResponse(text=self.text, model=self.model, tier=self.tier, is_mock=False) for _ in range(n)]

    def stream(self, prompt, temperature=0.0, max_tokens=None):
        self.calls += 1
        for w in self.text.split(" "):
            yield w + " "


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TRUST_DB_PATH", tmp_path / "trust.db")
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "audit.db")
    monkeypatch.setattr(config, "LEARNING_ENABLED", False)
    monkeypatch.setattr(config, "LEARNED_THRESHOLDS", False)
    eng = ChatEngine()
    eng.local_raw = eng.local = _Stub("local", "A full answer from the local model about the topic.")
    eng.cloud = [_Stub("groq", "A detailed answer from the cloud model about the topic.")]
    return eng


def _run(eng, msg, **kw):
    return list(eng.stream(msg, **kw))


def test_chat_runs_through_langgraph(engine):
    _run(engine, "write a haiku about rain")
    assert engine._graph, "chat workflow should be a compiled LangGraph graph"


def test_local_mode_never_calls_cloud(engine):
    evs = _run(engine, "explain quantum entanglement in detail", mode="local")
    res = next(e for e in evs if e["type"] == "result")
    assert res["tier"] == "local" and engine.cloud[0].calls == 0


def test_cloud_mode_skips_local(engine):
    evs = _run(engine, "write a haiku about rain", mode="cloud")
    res = next(e for e in evs if e["type"] == "result")
    assert res["tier"] == "groq" and engine.local_raw.calls == 0


def test_single_open_answer_streams_deltas(engine):
    evs = _run(engine, "write a haiku about rain", mode="local")
    deltas = [e for e in evs if e["type"] == "delta"]
    res = next(e for e in evs if e["type"] == "result")
    assert len(deltas) > 3
    assert "".join(d["text"] for d in deltas).strip() == res["answer"]


def test_tools_answer_without_any_model(engine):
    evs = _run(engine, "convert 72 fahrenheit to celsius")
    res = next(e for e in evs if e["type"] == "result")
    assert res["answer"] == "22.22 °C" and res["model"] == "unit-converter-tool"
    assert engine.local_raw.calls == 0 and engine.cloud[0].calls == 0


def test_every_stream_ends_with_done(engine):
    for msg in ("what is 2+2", "write a haiku", "what is x and what is the sum of 1 and 2"):
        evs = _run(engine, msg)
        assert evs[0]["type"] == "start" and evs[-1]["type"] == "done"


# ---- API hardening ---------------------------------------------------------------- #
@pytest.fixture
def client():
    from project.api import app
    return TestClient(app)


def test_cors_only_allows_the_dev_frontend(client):
    assert client.get("/health", headers={"Origin": "https://evil.example"}).headers.get(
        "access-control-allow-origin") is None
    assert client.get("/health", headers={"Origin": "http://localhost:5173"}).headers.get(
        "access-control-allow-origin") == "http://localhost:5173"


def test_upload_rejects_bad_type_and_strips_paths(client, tmp_path, monkeypatch):
    r = client.post("/upload", data={"session": "t"}, files={"file": ("evil.exe", b"MZ")})
    assert r.status_code == 415
    r = client.post("/upload", data={"session": "pytest-docs"},
                    files={"file": ("../../secret.txt", b"The launch date is 14 March 2027.")})
    assert r.status_code == 200 and r.json()["file"] == "secret.txt"
    assert any(d["file"] == "secret.txt" for d in client.get("/documents?session=pytest-docs").json())
    client.delete("/documents?session=pytest-docs")
    assert client.get("/documents?session=pytest-docs").json() == []


def test_rate_limit_returns_429(client, monkeypatch):
    import project.api as api
    monkeypatch.setattr(api, "_RATE_LIMIT", 2)
    api._hits.clear()
    codes = [client.get("/compare?message=").status_code for _ in range(3)]
    assert codes[-1] == 429
    api._hits.clear()


def test_closing_the_stream_stops_generation(engine):
    """Pressing stop / closing the tab must stop the model, not just the UI."""
    import time as _t

    class SlowStream(_Stub):
        produced = 0

        def stream(self, prompt, temperature=0.0, max_tokens=None):
            for i in range(200):
                SlowStream.produced += 1
                _t.sleep(0.01)
                yield f"w{i} "

    engine.local_raw = engine.local = SlowStream("local", "x")
    gen = engine.stream("write a long story about the sea", mode="local")
    for ev in gen:
        if ev["type"] == "delta":
            break                       # the client goes away after the first words
    gen.close()
    _t.sleep(0.5)
    assert SlowStream.produced < 60, f"model kept generating: {SlowStream.produced} chunks"


def test_daily_budget_switches_auto_to_local(engine, monkeypatch):
    monkeypatch.setattr(config, "CLOUD_BUDGET_USD_PER_DAY", 0.001)
    engine._bump(total_cost_usd=0.002)                    # today's spend already over the cap
    evs = _run(engine, "explain quantum entanglement in detail")
    assert any(e["type"] == "notice" for e in evs)
    res = next(e for e in evs if e["type"] == "result")
    assert res["tier"] == "local" and engine.cloud[0].calls == 0


def test_clean_model_text_keeps_bracketed_links():
    from project.llm.providers import clean_model_text
    assert clean_model_text("see 【https://en.wikipedia.org/wiki/Paris】.") == "see (https://en.wikipedia.org/wiki/Paris)."
    assert clean_model_text("fact 【4†L1-L3】 ok") == "fact ok"


def test_refusals_are_not_learned():
    from project.chat import _worth_learning
    assert not _worth_learning("I’m sorry, but I can’t help with that.")
    assert not _worth_learning("I'm sorry—I'm not sure what you're looking for. Could you please clarify?")
    assert _worth_learning("Canberra is the capital of Australia.")


def test_time_sensitive_detection_and_staleness():
    import time
    from project.chat import _is_stale
    from project.learning import Exemplar
    from project.tools.assist import is_time_sensitive
    for q in ("latest news about India", "who won the match today", "current price of bitcoin", "weather in Delhi tonight"):
        assert is_time_sensitive(q), q
    for q in ("explain how a blockchain works", "what is the capital of Australia", "write a haiku"):
        assert not is_time_sensitive(q), q
    old = Exemplar("chat-1", "knowledge", "q", "a", "groq", time.time() - 90 * 86400)
    new = Exemplar("chat-2", "knowledge", "q", "a", "groq", time.time())
    seed = Exemplar("seed-1", "finance", "q", "a", "groq", 0.0)
    assert _is_stale(old) and not _is_stale(new) and not _is_stale(seed)


def test_command_plus_arithmetic_is_split_and_headings():
    from project.chat import _sub_heading
    from project.orchestrator import split_clauses
    assert split_clauses("write a poem and add the number 345 and 988") == ["write a poem", "add the number 345 and 988"]
    assert _sub_heading("Write a poem.") == "Write a poem"
    assert _sub_heading("What is DNS") == "What is DNS?"
