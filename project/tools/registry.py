from __future__ import annotations

import ast
import json
import operator
import re
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Dict, List


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


def _safe_eval(expr: str):
    node = ast.parse(str(expr), mode="eval").body
    return _eval_node(node)


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numbers allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e9):
            raise ValueError("exponent too large")   # e.g. 9**9**9 would hang the server
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS:
        args = [_eval_node(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression")


def _as_args(args: Any) -> Dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        s = args.strip()
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            return {"value": s}
    return {"value": args}


def _to_number_list(values: Any) -> List[float]:
    if isinstance(values, str):
        values = [v for v in re.split(r"[,\s]+", values.strip("[](){} ")) if v]
    out = []
    for v in values or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def _fmt_number(x: float) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(round(x, 6))


def calculator(args: Any) -> str:
    a = _as_args(args)
    expr = a.get("expression", a.get("value", ""))
    return _fmt_number(_safe_eval(expr))


def list_ops(args: Any) -> str:
    a = _as_args(args)
    op = str(a.get("op", "")).lower()
    raw = a.get("values", a.get("value", []))
    if op in ("dedup", "unique", "count_unique"):
        items = raw if isinstance(raw, list) else re.split(r"[,\s]+", str(raw).strip("[](){} "))
        items = [str(x).strip() for x in items if str(x).strip()]
        return str(len(set(items)))
    nums = _to_number_list(raw)
    if not nums and op not in ("count",):
        raise ValueError("no numeric values")
    if op == "sum":
        return _fmt_number(sum(nums))
    if op in ("mean", "avg", "average"):
        return _fmt_number(statistics.mean(nums))
    if op == "max":
        return _fmt_number(max(nums))
    if op == "min":
        return _fmt_number(min(nums))
    if op == "count":
        items = raw if isinstance(raw, list) else re.split(r"[,\s]+", str(raw).strip("[](){} "))
        return str(len([x for x in items if str(x).strip()]))
    if op in ("sort", "sorted"):
        return "[" + ", ".join(_fmt_number(x) for x in sorted(nums)) + "]"
    raise ValueError(f"unknown list op '{op}'")


def string_ops(args: Any) -> str:
    a = _as_args(args)
    op = str(a.get("op", "")).lower()
    text = str(a.get("text", a.get("value", "")))
    if op == "upper":
        return text.upper()
    if op == "lower":
        return text.lower()
    if op in ("len", "length"):
        return str(len(text))
    if op in ("trim", "strip"):
        return text.strip()
    if op in ("extract_email", "email"):
        m = re.search(r"[\w.\-]+@[\w.\-]+", text)
        return m.group(0) if m else ""
    raise ValueError(f"unknown string op '{op}'")


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[[Any], str]

    def run(self, args: Any) -> str:
        try:
            return self.func(args)
        except Exception as exc:
            return f"error: {exc}"


def default_registry() -> Dict[str, Tool]:
    return {
        "calculator": Tool(
            "calculator",
            'arithmetic, e.g. TOOL: calculator {"expression": "120.50+33+46.50"}',
            calculator),
        "list_ops": Tool(
            "list_ops",
            'aggregate a list, e.g. TOOL: list_ops {"op": "max", "values": [10,20,30]} '
            '(ops: sum, mean, max, min, count, dedup, sort)',
            list_ops),
        "string_ops": Tool(
            "string_ops",
            'text ops, e.g. TOOL: string_ops {"op": "extract_email", "text": "..."} '
            '(ops: upper, lower, length, trim, extract_email)',
            string_ops),
    }
