from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .. import config
from ..llm import LLMResponse
from .registry import Tool, default_registry


def _tool_preamble(tools: Dict[str, Tool]) -> str:
    lines = [t.description for t in tools.values()]
    return (
        "You may use tools to compute exact answers. To call a tool, output a "
        "single line:\n  TOOL: <name> <json-args>\nWhen you have the answer, output:\n"
        "  FINAL: <answer>\nAvailable tools:\n- " + "\n- ".join(lines))


_TOOL_RE = re.compile(r"TOOL:\s*([a-zA-Z_]+)\s*(\{.*\}|\(.*\)|[^\n]*)", re.DOTALL)
_FINAL_RE = re.compile(r"FINAL:\s*(.+)", re.DOTALL)


def _parse_action(text: str) -> Optional[Tuple[str, str, str]]:
    m = _FINAL_RE.search(text)
    tool = _TOOL_RE.search(text)
    if tool and (not m or tool.start() < m.start()):
        name = tool.group(1).strip()
        args = tool.group(2).strip().strip("()")
        return ("tool", name, args)
    if m:
        return ("final", m.group(1).strip(), "")
    return None


class ToolAugmentedRunner:
    def __init__(self, provider, tools: Optional[Dict[str, Tool]] = None,
                 max_steps: Optional[int] = None):
        self.provider = provider
        self.tools = tools or default_registry()
        self.max_steps = max_steps or config.MAX_TOOL_STEPS

    @property
    def tier(self):
        return self.provider.tier

    @property
    def model(self):
        return self.provider.model

    def generate(self, prompt: str, temperature: float = 0.0,
                 n: int = 1, max_tokens: int = None) -> List[LLMResponse]:
        return [self._run_one(prompt, temperature, max_tokens) for _ in range(n)]

    def _run_one(self, prompt: str, temperature: float, max_tokens=None) -> LLMResponse:
        convo = _tool_preamble(self.tools) + "\n\n" + prompt
        last: Optional[LLMResponse] = None
        used_tool = False
        for _ in range(self.max_steps):
            resp = self.provider.generate(convo, temperature=temperature, n=1,
                                          max_tokens=max_tokens)[0]
            last = resp
            action = _parse_action(resp.text)
            if action is None:
                return resp
            kind, a, b = action
            if kind == "final":
                return _with_text(resp, a)
            observation = (self.tools[a].run(b) if a in self.tools
                           else f"error: unknown tool {a}")
            used_tool = True
            convo += (f"\n{resp.text}\nOBSERVATION: {observation}\n"
                      f"Now give the FINAL: answer using the observation.")
        if last is not None and used_tool:
            action = _parse_action(last.text)
            if action and action[0] == "final":
                return _with_text(last, action[1])
        return last


def _with_text(resp: LLMResponse, text: str) -> LLMResponse:
    return LLMResponse(
        text=text.strip(), model=resp.model, tier=resp.tier,
        tokens_in=resp.tokens_in, tokens_out=resp.tokens_out,
        latency_s=resp.latency_s, is_mock=resp.is_mock,
        temperature=resp.temperature)


def wrap_with_tools(provider):
    if not config.TOOLS_ENABLED:
        return provider
    return ToolAugmentedRunner(provider)
