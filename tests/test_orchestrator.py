from project.orchestrator import _extract_json_array
from project.router.confidence_router import _rescue, _rescue_candidates, _answerize


def test_extract_json_array():
    txt = 'Here: [{"subtask":"a","difficulty":0.2},{"subtask":"b","difficulty":0.8}] done'
    arr = _extract_json_array(txt)
    assert isinstance(arr, list) and len(arr) == 2
    assert arr[0]["subtask"] == "a"
    assert _extract_json_array("no array here") is None


def test_rescue_extracts_numeric():
    vfn = lambda a: a.strip() == "40"
    assert _rescue("The maximum number in the list is 40.", vfn) == "40"


def test_rescue_extracts_email():
    vfn = lambda a: "@" in a
    assert _rescue("contact me at x@y.io please", vfn) == "x@y.io"


def test_rescue_returns_none_when_nothing_matches():
    vfn = lambda a: a.strip() == "impossible"
    assert _rescue("some unrelated text 123", vfn) is None


def test_answerize_falls_back_to_text():
    vfn = lambda a: False
    assert _answerize("just words", vfn) == "just words"


def test_rescue_candidates_include_uppercase_keyword():
    cands = _rescue_candidates("The decision is APPROVE based on policy")
    assert "APPROVE" in cands
