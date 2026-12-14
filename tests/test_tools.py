from project.tools.registry import calculator, list_ops, string_ops, default_registry
from project.tools.runner import _parse_action


def test_calculator():
    assert calculator({"expression": "120.50+33+46.50"}) == "200"
    assert calculator({"expression": "250-250*0.10"}) == "225"
    assert calculator("2**5") == "32"


def test_calculator_rejects_unsafe():
    tool = default_registry()["calculator"]
    assert tool.run("__import__('os')").startswith("error")
    assert tool.run('{"expression": "open(\'x\')"}').startswith("error")


def test_list_ops():
    assert list_ops({"op": "max", "values": [10, 20, 30, 40]}) == "40"
    assert list_ops({"op": "mean", "values": [2, 4, 6, 8]}) == "5"
    assert list_ops({"op": "dedup", "values": ["a", "b", "a", "c", "b"]}) == "3"
    assert list_ops({"op": "sum", "values": [100, 150, 200]}) == "450"


def test_string_ops():
    assert string_ops({"op": "upper", "text": "shipped"}) == "SHIPPED"
    assert string_ops({"op": "extract_email", "text": "mail x@y.io now"}) == "x@y.io"
    assert string_ops({"op": "length", "text": "abcd"}) == "4"


def test_registry_keys():
    assert set(default_registry()) == {"calculator", "list_ops", "string_ops"}


def test_parse_action():
    assert _parse_action('TOOL: calculator {"expression": "2+2"}')[0] == "tool"
    assert _parse_action("FINAL: 42") == ("final", "42", "")
    assert _parse_action("just an answer") is None


def test_date_offsets():
    import datetime as dt
    from project.tools.assist import date_tool
    today = dt.date(2026, 9, 25)
    assert date_tool("what is the date 100 days after 1 January 2026", today) == "Saturday, 11 April 2026"
    assert date_tool("what is the date 2 weeks from today", today) == "Friday, 09 October 2026"
    assert date_tool("what date was it 10 days before 1 March 2026", today) == "Thursday, 19 February 2026"
