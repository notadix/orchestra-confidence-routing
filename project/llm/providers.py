from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Iterator, List, Optional

from .. import config


@dataclass
class LLMResponse:
    text: str
    model: str
    tier: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    is_mock: bool = False
    temperature: float = 0.0

    @property
    def cost_usd(self) -> float:
        return estimate_cost(self.tier, self.tokens_in, self.tokens_out)


def estimate_cost(tier: str, tokens_in: int, tokens_out: int) -> float:
    price = config.PRICE_PER_1M.get(tier, config.PRICE_PER_1M["local"])
    return (tokens_in / 1_000_000) * price["in"] + (tokens_out / 1_000_000) * price["out"]


_CITE_RE = None
_URL_RE = None


def clean_model_text(text: str) -> str:
    """gpt-oss sometimes emits internal citation markers like 【source】 or
    【4†L1-L3】; they mean nothing to the reader, so drop them."""
    global _CITE_RE, _URL_RE
    if _CITE_RE is None:
        import re
        _CITE_RE = re.compile(r"\s?【[^】]{0,40}】")
        _URL_RE = re.compile(r"\s?【\s*(https?://[^】\s]+)\s*】")
    # a bracketed link is a real source: keep the link, drop only the brackets
    return _CITE_RE.sub("", _URL_RE.sub(r" (\1)", text or ""))


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _seeded_int(*parts: str) -> int:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _mock_generate(prompt: str, tier: str, model: str, temperature: float,
                   sample_idx: int) -> str:
    expect = _extract_marker(prompt, "EXPECT") or "OK"
    difficulty = float(_extract_marker(prompt, "DIFFICULTY") or 0.3)

    tier_skill = {"local": 0.62, "groq": 0.90}.get(tier, 0.62)
    p_correct = tier_skill * (1.0 - 0.55 * difficulty)
    noise = (_seeded_int(prompt, model, str(sample_idx)) % 1000) / 1000.0
    threshold = p_correct - temperature * 0.25 * ((sample_idx % 3) - 1)

    if noise <= threshold:
        return f"{expect}"
    distractor = _seeded_int(prompt, model, "wrong", str(sample_idx)) % 5
    return f"{expect}_alt{distractor}"


def _extract_marker(prompt: str, key: str) -> Optional[str]:
    tag = f"[[{key}:"
    i = prompt.find(tag)
    if i == -1:
        return None
    j = prompt.find("]]", i)
    if j == -1:
        return None
    return prompt[i + len(tag):j].strip()


def _strip_markers(prompt: str) -> str:
    import re
    return re.sub(r"\[\[[A-Z]+:[^\]]*\]\]\s*", "", prompt).strip()


class BaseProvider:
    tier: str = "local"
    model: str = "mock"

    def generate(self, prompt: str, temperature: float = 0.0,
                 n: int = 1, max_tokens: int = None) -> List[LLMResponse]:
        raise NotImplementedError

    def stream(self, prompt: str, temperature: float = 0.0,
               max_tokens: int = None) -> Iterator[str]:
        """Yield the answer in chunks as the model produces it. Default: one
        chunk from generate() (used by mocks and providers without streaming)."""
        r = self.generate(prompt, temperature=temperature, n=1, max_tokens=max_tokens)[0]
        if r.is_mock:
            raise RuntimeError("provider unavailable (mock)")
        yield r.text


def _available_ollama_models(client) -> List[str]:
    try:
        resp = client.list()
    except Exception:
        return []
    models = getattr(resp, "models", None)
    if models is None and isinstance(resp, dict):
        models = resp.get("models", [])
    names = []
    for m in models or []:
        name = getattr(m, "model", None) or getattr(m, "name", None)
        if name is None and isinstance(m, dict):
            name = m.get("model") or m.get("name")
        if name:
            names.append(name)
    return names


class OllamaProvider(BaseProvider):
    tier = "local"

    def __init__(self, model: str = None, host: str = None):
        self.model = model or config.LOCAL_MODEL
        self.host = host or config.OLLAMA_HOST
        self._client = None
        try:
            import ollama
            self._client = ollama.Client(host=self.host)
            available = _available_ollama_models(self._client)
            if available and self.model not in available:
                self.model = available[0]
            self._available = bool(available)
        except Exception:
            self._available = False

    def generate(self, prompt, temperature=0.0, n=1, max_tokens=None) -> List[LLMResponse]:
        out: List[LLMResponse] = []
        num_predict = max_tokens or config.LOCAL_NUM_PREDICT
        for i in range(n):
            t0 = time.perf_counter()
            if self._available:
                try:
                    resp = self._client.generate(
                        model=self.model, prompt=_strip_markers(prompt),
                        options={"temperature": temperature, "num_predict": num_predict},
                    )
                    text = (resp["response"] if isinstance(resp, dict)
                            else getattr(resp, "response", "")).strip()
                    out.append(LLMResponse(
                        text=text, model=self.model, tier=self.tier,
                        tokens_in=_approx_tokens(prompt),
                        tokens_out=_approx_tokens(text),
                        latency_s=time.perf_counter() - t0,
                        is_mock=False, temperature=temperature))
                    continue
                except Exception:
                    self._available = False
            text = _mock_generate(prompt, self.tier, self.model, temperature, i)
            out.append(LLMResponse(
                text=text, model=f"{self.model}(mock)", tier=self.tier,
                tokens_in=_approx_tokens(prompt), tokens_out=_approx_tokens(text),
                latency_s=time.perf_counter() - t0, is_mock=True,
                temperature=temperature))
        return out



    def stream(self, prompt, temperature=0.0, max_tokens=None):
        if not self._available:
            raise RuntimeError("ollama unavailable")
        for chunk in self._client.generate(
                model=self.model, prompt=_strip_markers(prompt), stream=True,
                options={"temperature": temperature,
                         "num_predict": max_tokens or config.LOCAL_NUM_PREDICT}):
            piece = chunk["response"] if isinstance(chunk, dict) else getattr(chunk, "response", "")
            if piece:
                yield piece


class GroqProvider(BaseProvider):
    tier = "groq"

    def __init__(self, model: str = None):
        self.model = model or config.GROQ_MODEL
        self._reasoning = "gpt-oss" in self.model
        self._client = None
        try:
            if config.GROQ_API_KEY:
                from groq import Groq
                self._client = Groq(api_key=config.GROQ_API_KEY)
        except Exception:
            self._client = None

    def generate(self, prompt, temperature=0.0, n=1, max_tokens=None) -> List[LLMResponse]:
        out: List[LLMResponse] = []
        for i in range(n):
            t0 = time.perf_counter()
            if self._client is not None:
                try:
                    kwargs = {"model": self.model, "temperature": temperature,
                              "messages": [{"role": "user", "content": _strip_markers(prompt)}]}
                    if self._reasoning:
                        # gpt-oss spends completion tokens on hidden reasoning; keep it
                        # short or small max_tokens budgets come back empty
                        kwargs["reasoning_effort"] = "low"
                    if max_tokens:
                        kwargs["max_completion_tokens"] = max_tokens + (256 if self._reasoning else 0)
                    resp = self._client.chat.completions.create(**kwargs)
                    text = clean_model_text(resp.choices[0].message.content or "").strip()
                    if not text and max_tokens:
                        # budget exhausted by reasoning: retry once without a cap
                        kwargs.pop("max_completion_tokens", None)
                        resp = self._client.chat.completions.create(**kwargs)
                        text = clean_model_text(resp.choices[0].message.content or "").strip()
                    if not text:
                        raise RuntimeError("empty completion")
                    usage = getattr(resp, "usage", None)
                    out.append(LLMResponse(
                        text=text, model=self.model, tier=self.tier,
                        tokens_in=getattr(usage, "prompt_tokens", _approx_tokens(prompt)),
                        tokens_out=getattr(usage, "completion_tokens", _approx_tokens(text)),
                        latency_s=time.perf_counter() - t0,
                        is_mock=False, temperature=temperature))
                    continue
                except Exception:
                    pass  # transient error -> mock for this call, keep client for next
            text = _mock_generate(prompt, self.tier, self.model, temperature, i)
            out.append(LLMResponse(
                text=text, model=f"{self.model}(mock)", tier=self.tier,
                tokens_in=_approx_tokens(prompt), tokens_out=_approx_tokens(text),
                latency_s=time.perf_counter() - t0, is_mock=True,
                temperature=temperature))
        return out



    def stream(self, prompt, temperature=0.0, max_tokens=None):
        if self._client is None:
            raise RuntimeError("groq unavailable")
        kwargs = {"model": self.model, "temperature": temperature, "stream": True,
                  "messages": [{"role": "user", "content": _strip_markers(prompt)}]}
        if self._reasoning:
            kwargs["reasoning_effort"] = "low"
        if max_tokens:
            kwargs["max_completion_tokens"] = max_tokens + (256 if self._reasoning else 0)
        for chunk in self._client.chat.completions.create(**kwargs):
            if not chunk.choices:
                continue
            piece = getattr(chunk.choices[0].delta, "content", None)
            if piece:
                yield piece


_LOCAL: Optional[BaseProvider] = None
_ESCALATION: Optional[List[BaseProvider]] = None


def get_local_provider() -> BaseProvider:
    global _LOCAL
    if _LOCAL is None:
        _LOCAL = OllamaProvider()
    return _LOCAL


def get_escalation_providers() -> List[BaseProvider]:
    global _ESCALATION
    if config.LOCAL_ONLY:
        return []
    if _ESCALATION is None:
        builders = {"groq": GroqProvider}
        _ESCALATION = [builders[t]() for t in config.ESCALATION_TIERS if t in builders]
    return _ESCALATION
