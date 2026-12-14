from __future__ import annotations

import ast
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent

_AB_DOMAINS = ["finance", "hr", "marketing", "operations", "sales", "support", "simple"]
_AB_RAW = ("https://raw.githubusercontent.com/zapier/AutomationBench/HEAD/"
           "automationbench/domains/{domain}/tasks.py")


def load_sample(limit: Optional[int] = None) -> List[Dict]:
    data = json.loads((HERE / "sample_tasks.json").read_text(encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) else data
    return tasks[:limit] if limit else tasks


def _fetch(url: str, timeout: int = 15) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8")
    except Exception:
        return None


def _extract_ab_tasks(src: str, domain: str) -> List[Dict]:
    out = []
    try:
        tree = ast.parse(src)
    except Exception:
        return out
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = {}
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                keys[k.value] = v
        if "prompt" not in keys or "task" not in keys:
            continue
        user_text = _find_user_content(keys["prompt"])
        if not user_text:
            continue
        try:
            task_id = ast.literal_eval(keys["task"])
        except Exception:
            task_id = f"{domain}.task"
        answer = ""
        if "answer" in keys:
            try:
                answer = ast.literal_eval(keys["answer"]) or ""
            except Exception:
                answer = ""
        task = {
            "id": f"AB::{task_id}",
            "source": "AutomationBench",
            "domain": domain.capitalize(),
            "task_type": domain,
            "prompt": user_text,
            "constraints": [],
        }
        if answer:
            task["expected"] = str(answer)
        out.append(task)
    return out


def _find_user_content(prompt_node) -> Optional[str]:
    if not isinstance(prompt_node, (ast.List, ast.Tuple)):
        return None
    for msg in prompt_node.elts:
        if not isinstance(msg, ast.Dict):
            continue
        role = content = None
        for k, v in zip(msg.keys, msg.values):
            if isinstance(k, ast.Constant) and k.value == "role":
                role = getattr(v, "value", None)
            if isinstance(k, ast.Constant) and k.value == "content":
                try:
                    content = ast.literal_eval(v)
                except Exception:
                    content = None
        if role == "user" and content:
            return content
    return None


def load_automationbench(limit: Optional[int] = None) -> List[Dict]:
    tasks: List[Dict] = []
    for domain in _AB_DOMAINS:
        src = _fetch(_AB_RAW.format(domain=domain))
        if not src:
            continue
        tasks.extend(_extract_ab_tasks(src, domain))
        if limit and len(tasks) >= limit:
            break
    return tasks[:limit] if limit else tasks


_ADB_TASKS = ("https://raw.githubusercontent.com/AgenticDataBench/AgenticDataBench/"
              "HEAD/testbed/tasks/dev.jsonl")


def load_agenticdatabench(limit: Optional[int] = None) -> List[Dict]:
    """The 246 public AgenticDataBench tasks (testbed/tasks/dev.jsonl on GitHub).
    Their ground truth is output files produced by running analysis code over
    the benchmark's CSV datasets (27 GB, HuggingFace), so here they are loaded
    WITHOUT an answer key: routing and cost can be profiled, correctness cannot."""
    src = _fetch(_ADB_TASKS, timeout=30)
    if not src:
        return []
    out = []
    for line in src.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        prompt = row.get("question") or row.get("task") or row.get("prompt")
        if not prompt:
            continue
        tid = str(row.get("id", len(out)))
        out.append({
            "id": f"ADB::{tid}",
            "source": "AgenticDataBench",
            "domain": tid.rsplit("_", 1)[0].replace("_", " ").title(),
            "task_type": "analytics",
            "prompt": str(prompt),
            "constraints": [],
        })
        if limit and len(out) >= limit:
            break
    return out


def load(source: str = "sample", limit: Optional[int] = None) -> List[Dict]:
    source = (source or "sample").lower()
    if source in ("automationbench", "ab"):
        tasks = load_automationbench(limit)
        if tasks:
            return tasks
        print("AutomationBench fetch unavailable; falling back to curated sample set.")
        return load_sample(limit)
    if source in ("agenticdatabench", "adb"):
        tasks = load_agenticdatabench(limit)
        if tasks:
            return tasks
        print("AgenticDataBench fetch unavailable (large/gated); falling back to curated sample set.")
        return load_sample(limit)
    return load_sample(limit)
