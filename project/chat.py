from __future__ import annotations

import itertools
import math
import queue
import re
import statistics
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterator, List, Optional, TypedDict

from . import config
from .agents.planner import CANONICAL_TYPES, _classify
from .agents.state import make_prompt
from .agents.verifier import build_verifier_fn
from .llm import LLMResponse, estimate_cost, get_local_provider, get_escalation_providers
from .llm.providers import clean_model_text
from .learning import get_store, safe_to_reuse, seed_store
from .mcp import AuditLog
from .router import ConfidenceRouter, TrustStore
from .router.confidence_router import _answerize, _normalize
from .tools import wrap_with_tools
from .tools.registry import _safe_eval
from .orchestrator import decompose, split_clauses
from .tools.assist import NEWS_RE, get_documents, is_time_sensitive, news_search, wikipedia_lookup


def _dedash(s):
    """Replace em/en dashes (and related punctuation) with plain hyphens."""
    if not isinstance(s, str):
        return s
    return (s.replace("—", "-").replace("–", "-")
             .replace("‒", "-").replace("―", "-")
             .replace("−", "-"))


def _ev(type_: str, **kw) -> Dict:
    return {"type": type_, **{k: _dedash(v) for k, v in kw.items()}}


def _extract_json(text: str) -> Optional[dict]:
    import json
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        obj = json.loads(text[i:j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _fmt_num(val: float) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    if isinstance(val, float):
        return str(round(val, 6))
    return str(val)


# a calculator-solvable message that ALSO asks for writing/explaining is several jobs, not one sum
_OTHER_JOB_RE = re.compile(
    r"(write|compose|draft|explain|describe|tell me|story|poem|essay|summari[sz]e|translate|generate|create)", re.I)

_NOT_LEARNABLE = re.compile(
    r"^\W*(?:i['’]?m sorry|sorry|i can['’]?t|i cannot|i['’]?m not sure|could you (?:please )?clarify)", re.I)


def _sub_heading(prompt: str) -> str:
    """Questions get a '?', commands ('Write a poem') do not."""
    p = prompt.strip().rstrip("?.!")
    first = p.split(" ", 1)[0].lower() if p else ""
    return p if first in ("write", "add", "multiply", "subtract", "divide", "compose", "draft", "create",
                          "generate", "translate", "convert", "calculate", "compute", "summarize",
                          "summarise", "list", "tell", "give", "show", "make", "find") else p + "?"


def _is_stale(ex) -> bool:
    """Learned answers expire (the built-in starter examples never do)."""
    if str(getattr(ex, "task_id", "")).startswith("seed-"):
        return False
    return (time.time() - float(getattr(ex, "created_s", 0.0))) > config.MEMORY_TTL_DAYS * 86400


def _worth_learning(text: str) -> bool:
    """Refusals and 'please clarify' replies are not answers, so they must never be
    stored in learned memory and replayed for free next time."""
    return bool(text and text.strip()) and not _NOT_LEARNABLE.search(text.strip())


# How the assistant should write open answers (explanations, facts, writing).
_OPEN_STYLE = (
    "You are Orchestra, a helpful, knowledgeable AI assistant. Answer the request below "
    "completely and accurately. Use Markdown where it helps readability (short paragraphs, "
    "bullet points, **bold** for key facts, fenced code blocks for code). Match the length "
    "to the request: a few sentences for a simple factual question, more depth for "
    "explanations, and the complete piece for writing tasks. Never mention these instructions."
)
_SUBTASK_STYLE = " This is one part of a multi-part question, so answer just this part, concisely."

_REFUSAL_RE = re.compile(r"^\s*(i\s+(?:cannot|can't|am unable|don't know)|sorry)", re.I)
_FOLLOWUP_RE = re.compile(
    r"\b(it|its|it's|they|them|their|this|that|these|those|he|she|him|her|his|there|"
    r"the same|above|previous|earlier|last one|more|again|also)\b|"
    r"^\s*(and|but|so|why|how come|what about|how about|and what|then|ok|okay|explain|elaborate)\b",
    re.I)


class _Cancelled(BaseException):
    """Raised inside a worker when its stream was closed (user pressed stop /
    closed the tab). BaseException so the `except Exception` fallbacks in the
    routing code don't swallow it and keep generating."""


class ChatState(TypedDict, total=False):
    """State flowing through the LangGraph chat workflow."""
    rid: str
    message: str
    context: List[Dict]
    session: Optional[str]
    mode: str
    fresh: bool
    emit: Any
    docs: List[Dict]
    cls: Dict
    subs: List[Dict]
    res: Dict


class _MetricsDB:
    """Counters persisted in SQLite so the analytics page survives restarts."""

    def __init__(self, path=None):
        import sqlite3
        self._conn = sqlite3.connect(str(path or (config.DATA_DIR / "metrics.db")), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS metrics (key TEXT PRIMARY KEY, value REAL NOT NULL)")
        self._conn.commit()

    def load(self) -> Dict[str, float]:
        return {k: v for k, v in self._conn.execute("SELECT key, value FROM metrics").fetchall()}

    def add(self, deltas: Dict[str, float]) -> None:
        for k, v in deltas.items():
            self._conn.execute(
                "INSERT INTO metrics (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value", (k, float(v)))
        self._conn.commit()


class ChatEngine:
    """Single entry point for the chat UI. Classifies each message as a single
    'route' task or a multi-part 'decompose' job, runs it, and yields a detailed
    live stream of reasoning events. Learns from escalations via the exemplar store."""

    def __init__(self):
        self.trust = TrustStore()
        self.audit = AuditLog()
        self.router = ConfidenceRouter(trust_store=self.trust)
        self.local_raw = get_local_provider()                # raw ollama (prose / open answers)
        self.local = wrap_with_tools(self.local_raw)         # tools help the weak local model on short tasks
        self.cloud = get_escalation_providers()              # raw: strong models, no tool overhead
        self.store = get_store()
        if config.LEARNING_ENABLED:
            seed_store(self.store)                           # strong out of the box
        self.metrics = {
            "requests": 0, "local_handled": 0, "escalated": 0,
            "cache_hits": 0, "primed": 0, "learned": 0,
            "total_cost_usd": 0.0, "total_latency_s": 0.0, "baseline_cost_usd": 0.0,
        }
        self._metrics_lock = threading.Lock()
        try:
            self._mdb = _MetricsDB()
            for k, v in self._mdb.load().items():
                if k in self.metrics:
                    self.metrics[k] = v
        except Exception:
            self._mdb = None
        self._seq = itertools.count(1)
        self._cls_cache: "OrderedDict[str, Dict]" = OrderedDict()   # repeat messages skip the LLM classifier
        self._cache_lock = threading.Lock()
        self._graph = None                     # compiled LangGraph workflow (built lazily)

    def _new_id(self) -> str:
        # time-based so ids never repeat across restarts (they key history,
        # audit records and learned exemplars)
        return f"chat-{int(time.time() * 1000):x}-{next(self._seq)}"

    def _bump(self, **kw) -> None:
        with self._metrics_lock:
            for k, v in kw.items():
                self.metrics[k] += v
            if self._mdb is not None:
                try:
                    extra = {f"spend:{time.strftime('%Y-%m-%d')}": kw["total_cost_usd"]} \
                        if kw.get("total_cost_usd") else {}
                    self._mdb.add({**kw, **extra})
                except Exception:
                    pass

    def spent_today(self) -> float:
        if self._mdb is None:
            return 0.0
        try:
            return float(self._mdb.load().get(f"spend:{time.strftime('%Y-%m-%d')}", 0.0))
        except Exception:
            return 0.0

    @property
    def _local_real(self) -> bool:
        return bool(getattr(self.local_raw, "_available", False))

    # ---- cloud helper ---------------------------------------------------- #
    def _cloud_generate(self, prompt: str, temperature: float, max_tokens: Optional[int]):
        """Try each cloud tier in order; return the first real (non-mock) answer.
        Falls back to the last mock only when nothing real is reachable."""
        last = None
        for prov in self.cloud:
            try:
                r = prov.generate(prompt, temperature=temperature, n=1, max_tokens=max_tokens)[0]
            except Exception:
                continue
            if not r.is_mock and r.text.strip():
                return r
            last = r
        return last

    def _generate_live(self, provider, prompt: str, temperature: float, max_tokens: Optional[int],
                       emit: Callable[[Dict], None], live: bool):
        """Generate with one provider. When `live`, stream tokens to the UI as
        'delta' events (the answer appears word by word)."""
        if not live:
            return provider.generate(prompt, temperature=temperature, n=1, max_tokens=max_tokens)[0]
        t0 = time.perf_counter()
        parts: List[str] = []
        try:
            for piece in provider.stream(prompt, temperature=temperature, max_tokens=max_tokens):
                parts.append(piece)
                emit({"type": "delta", "text": piece})
        except Exception:
            if not parts:          # never started: fall back to a normal call
                return provider.generate(prompt, temperature=temperature, n=1, max_tokens=max_tokens)[0]
        text = clean_model_text("".join(parts)).strip()
        return LLMResponse(text=text, model=provider.model, tier=provider.tier,
                           tokens_in=max(1, len(prompt) // 4), tokens_out=max(1, len(text) // 4),
                           latency_s=time.perf_counter() - t0, is_mock=False, temperature=temperature)

    def _cloud_live(self, prompt: str, temperature: float, max_tokens: Optional[int],
                    emit: Callable[[Dict], None], live: bool):
        """Like _cloud_generate, but can stream; clears partial text on fail-over."""
        last = None
        for prov in self.cloud:
            try:
                r = self._generate_live(prov, prompt, temperature, max_tokens, emit, live)
            except Exception:
                r = None
            if r is not None and not r.is_mock and r.text.strip():
                return r
            if live:
                emit({"type": "delta_reset"})
            last = r if r is not None else last
        return last

    # ---- deterministic tools ------------------------------------------- #
    @classmethod
    def _try_tool(cls, prompt: str):
        """(tool name, exact result) from the deterministic tools, or None.
        Dates go first so '2026-01-01' is never evaluated as a subtraction."""
        from .tools.assist import convert_units, date_tool
        for name, fn in (("date tool", date_tool), ("unit converter", convert_units),
                         ("calculator", cls._try_arithmetic)):
            try:
                v = fn(prompt)
            except Exception:
                v = None
            if v is not None:
                return name, v
        return None

    # ---- classification ------------------------------------------------ #
    _OPEN_RE = re.compile(
        r"^\s*(who|what|whats|what's|why|how|when|where|which|whom|whose|"
        r"explain|describe|tell|write|compose|draft|summar|define|definition|"
        r"list|name|give|provide|state|outline|discuss|compare|contrast|"
        r"suggest|recommend|elaborate|detail|overview|introduce|paragraph|essay)\b", re.I)
    # Signals a short, exactly-verifiable answer.
    _SHORT_RE = re.compile(
        r"\bcompute\b|\bcalculate\b|\btotal\b|\bsum\b|\bcount\b|\bmaximum\b|"
        r"\bminimum\b|\bmax\b|\bmin\b|\baverage\b|\bmean\b|\bpercent\b|\beligible\b|"
        r"\bapprove\b|\breturn (the|only)\b|\breturn [A-Z_]{2,} or\b|\bbreached\b|"
        r"\bwithin_sla\b|\byes or no\b", re.I)
    _KNOW_RE = re.compile(
        r"^\s*(who|what|whats|what's|why|when|where|which|whom|whose|"
        r"explain|describe|tell|define|definition|state|discuss|history|"
        r"summar|overview|introduce)\b", re.I)

    def _heuristic_class(self, message: str) -> Dict:
        m = message.strip()
        mode = "decompose" if len(split_clauses(m)) >= 2 else "route"
        if self._try_tool(m) is not None:
            kind, knowledge = "short", False
        elif self._SHORT_RE.search(m) and not self._KNOW_RE.match(m):
            kind, knowledge = "short", False
        else:
            # default to a full answer: a one-word reply to an open question
            # is exactly the "dumb assistant" failure we want to avoid
            kind, knowledge = "open", bool(self._KNOW_RE.match(m))
        diff = 0.3
        if kind == "open":
            diff = 0.7 if knowledge else 0.5
        elif len(m) > 120:
            diff = 0.6
        ttype = _classify({"prompt": m, "domain": ""})
        if ttype == "general":
            ttype = "math" if self._try_arithmetic(m) is not None else ("knowledge" if knowledge else "general")
        return {"mode": mode, "kind": kind, "difficulty": diff, "knowledge": knowledge, "task_type": ttype}

    def classify(self, message: str, allow_multi: bool = True, use_llm: bool = True) -> Dict:
        base = self._heuristic_class(message)
        if not allow_multi:
            base["mode"] = "route"
        if base["mode"] == "route" and self._try_tool(message) is not None and not _OTHER_JOB_RE.search(message):
            return base                                     # a deterministic tool answers it exactly
        if not self.cloud or not use_llm:
            return base
        key = f"{allow_multi}|{message.strip().lower()}"
        with self._cache_lock:
            if key in self._cls_cache:
                self._cls_cache.move_to_end(key)
                return dict(self._cls_cache[key])
        q = (
            "Classify the user request for an AI assistant router. Reply ONLY with compact JSON:\n"
            '{"mode":"single|multi","kind":"short|open","difficulty":0.0-1.0,"knowledge":true|false,"type":"<category>"}\n'
            "- mode multi = the message asks two or more separate questions/jobs.\n"
            "- kind short = ONE exact checkable value (arithmetic, yes/no, pick an option, extract a value).\n"
            "- kind open = anything needing sentences: explanations, facts, dates, definitions, "
            "writing, advice, reasoning, opinions.\n"
            "- knowledge = needs real-world factual knowledge.\n"
            "- difficulty = how hard for a small 3B local model (0 easy .. 1 hard).\n"
            f"- type = the task category, one of: {', '.join(sorted(CANONICAL_TYPES))}.\n"
            f"Request: {message}"
        )
        r = self._cloud_generate(q, temperature=0.0, max_tokens=80)
        obj = _extract_json(r.text) if (r is not None and not r.is_mock) else None
        if not obj:
            return base
        mode = "decompose" if str(obj.get("mode", "")).lower().startswith("mult") else "route"
        if base["mode"] == "decompose" and len(split_clauses(message)) >= 3:
            mode = "decompose"                              # clearly several questions
        if not allow_multi:
            mode = "route"
        kind = "open" if str(obj.get("kind", "")).lower() == "open" else "short"
        if str(obj.get("type", "")).strip().lower() == "conversation":
            kind = "open"                                   # greetings and thanks are chat, never a checkable value
        try:
            diff = max(0.0, min(1.0, float(obj.get("difficulty", base["difficulty"]))))
        except (TypeError, ValueError):
            diff = base["difficulty"]
        know = bool(obj.get("knowledge", base["knowledge"]))
        ttype = str(obj.get("type", "")).strip().lower()
        if ttype not in CANONICAL_TYPES:
            ttype = base["task_type"]
        out = {"mode": mode, "kind": kind, "difficulty": diff, "knowledge": know, "task_type": ttype}
        with self._cache_lock:
            self._cls_cache[key] = dict(out)
            if len(self._cls_cache) > 512:
                self._cls_cache.popitem(last=False)
        return out

    # ---- conversation context ------------------------------------------ #
    def _contextualize(self, message: str, context: List[Dict]) -> str:
        """Rewrite a follow-up ('why did it start?') into a standalone request
        using the recent conversation, so routing/caching see the full question."""
        if not context or not self.cloud:
            return message
        if len(message.split()) > 40 or not _FOLLOWUP_RE.search(message):
            return message
        convo = "\n".join(
            f"User: {c.get('user', '')}\nAssistant: {str(c.get('answer', ''))[:600]}"
            for c in context[-3:])
        q = (
            "Rewrite the user's LATEST message as a single standalone request that makes sense "
            "without the conversation, resolving pronouns and references. If it is already "
            "standalone, return it unchanged. Output ONLY the rewritten request.\n\n"
            f"Conversation:\n{convo}\n\nLatest message: {message}\n\nStandalone request:"
        )
        r = self._cloud_generate(q, temperature=0.0, max_tokens=120)
        if r is None or r.is_mock:
            return message
        out = r.text.strip().strip('"').strip()
        return out if 0 < len(out) < 600 else message

    # ---- dispatcher: cache -> short/open routing ----------------------- #
    def _route_with_learning(self, task: Dict, emit: Callable[[Dict], None]) -> Dict:
        prompt_core = task["prompt"]
        t0 = time.perf_counter()

        force = task.get("force", "auto")
        if force == "cloud":
            return self._route_cloud_only(task, emit, t0)

        # 1) consult the learned exemplar memory (applies to any kind); a
        # regenerate ("fresh") or a document-grounded question skips it
        timely = is_time_sensitive(prompt_core)
        if timely:
            task = {**task, "fresh_facts": True}            # changes over time: never remembered, never replayed
        use_memory = (config.LEARNING_ENABLED and not task.get("fresh") and not task.get("docs") and not timely)
        ex = self.store.nearest(prompt_core) if use_memory else None
        if use_memory and ex is not None and _is_stale(ex):
            ex = None                                       # old learned answers expire
        if use_memory and safe_to_reuse(prompt_core, ex, config.CACHE_SIM):
            emit(_ev("cache", hit=True, similarity=ex.similarity, source_task=ex.task_id,
                     note=f"same question already solved ({ex.similarity:.2f}); serving locally from learned memory"))
            rec = {
                "task_id": task["id"], "task_type": task["task_type"],
                "model_used": "local(learned-cache)", "tier": "local", "escalated": False,
                "confidence_composite": 0.99,
                "confidence_breakdown": {"consistency": 1.0, "verifier": 1.0, "trust": 1.0, "composite": 0.99},
                "reason": f"Served locally from learned exemplar {ex.task_id} (similarity {ex.similarity:.2f}). No cloud call.",
                "final_answer": ex.answer, "source_exemplar": ex.task_id,
            }
            self.audit.log(rec)
            self._bump(baseline_cost_usd=estimate_cost(
                self.cloud[0].tier if self.cloud else "groq",
                max(1, len(prompt_core) // 4) + 60, max(8, len(ex.answer) // 4)))
            dt = time.perf_counter() - t0
            self._bump(cache_hits=1, local_handled=1, total_latency_s=dt)
            return {**rec, "latency_s": round(dt, 2), "cost_usd": 0.0, "learned_hit": True,
                    "kind": "open" if len(ex.answer) > 40 else "short"}

        # deterministic tools first, whatever the classifier said
        if not task.get("docs") and self._try_tool(prompt_core) is not None:
            return self._route_short(task, emit, ex, t0)
        # "current / latest / now" questions: a model's training data is stale and
        # self-consistency cannot detect that (it confidently repeats the old
        # answer), so always answer these grounded on a fresh reference
        if timely:
            task = {**task, "kind": "open", "knowledge": True}
        if (not getattr(self.local_raw, "_available", True) and self.cloud
                and task.get("force") != "local" and task.get("kind") != "open"):
            # the local model is not running: a pretend answer ("OK") is worse than a real one
            task = {**task, "kind": "open", "knowledge": True}
        if task.get("knowledge") and task.get("kind") != "open":
            # recalling world facts (a population, a year) is unreliable on the 3B model and its
            # confidence does not show it, so factual questions take the open path (cloud + grounding)
            task = {**task, "kind": "open"}
        if task.get("kind") == "open":
            return self._route_open(task, emit, ex, t0)
        return self._route_short(task, emit, ex, t0)

    # ---- open / knowledge routing (prose answers) ---------------------- #
    def _route_open(self, task: Dict, emit, ex, t0: float) -> Dict:
        prompt_core = task["prompt"]
        difficulty = float(task.get("difficulty", 0.5))
        knowledge = bool(task.get("knowledge", False))
        cloud_ok = bool(self.cloud) and task.get("force") != "local"
        live = not task.get("is_subtask")                  # stream single answers word by word
        refs = self._references(task, emit)
        chat_hint = (" This is casual conversation: reply warmly in one or two short sentences."
                     if task.get("task_type") == "conversation" else "")
        today = time.strftime("%A, %d %B %Y")
        ask = (f"{_OPEN_STYLE} Today's date is {today}.{chat_hint}{_SUBTASK_STYLE if task.get('is_subtask') else ''}"
               f"{refs}\n\nRequest: {prompt_core}")
        approx_in = max(1, len(ask) // 4)
        # facts from the user's documents or today's web change - never cache them
        learnable = (not task.get("docs") and not task.get("fresh_facts")
                     and task.get("task_type") != "conversation")        # chit-chat is not knowledge to remember

        emit(_ev("stage", stage="planner", status="done"))
        emit(_ev("assess", difficulty=round(difficulty, 2), knowledge=knowledge,
                 note=("needs world knowledge / reasoning" if knowledge else "open-ended generation")))

        # capability estimate: can the small local model handle this well?
        local_fit = (1.0 - difficulty) * (0.6 if knowledge else 1.0)
        local_down = not getattr(self.local_raw, "_available", True)     # Ollama not running -> only a mock
        go_cloud = ((difficulty >= config.OPEN_LOCAL_MAX_DIFFICULTY) or knowledge or local_down) and cloud_ok
        bd = {"consistency": round(local_fit, 3), "verifier": 0.0,
              "trust": round(self.trust.get(task["task_type"]), 3), "composite": round(local_fit, 3)}
        emit(_ev("confidence", breakdown=bd, composite=round(local_fit, 3),
                 threshold=round(1.0 - config.OPEN_LOCAL_MAX_DIFFICULTY, 2),
                 verifier="n/a", kind="open"))

        local_text = None
        if not go_cloud:
            # simple enough (or local-only) -> local ollama, full prose
            emit(_ev("stage", stage="executor", status="active", note="answering locally with ollama"))
            resp = self._generate_live(self.local_raw, ask, 0.4, config.OPEN_NUM_PREDICT, emit, live)
            local_text = resp.text.strip()
            emit(_ev("stage", stage="executor", status="done"))
            emit(_ev("stage", stage="verifier", status="done"))
            ok = len(local_text) >= 2 and not _REFUSAL_RE.match(local_text)
            if ok or not cloud_ok:
                emit(_ev("decision", kept="local",
                         note=("local-only mode (forced) - answered by the local model"
                               if task.get("force") == "local" else
                               f"local-fit {local_fit:.2f} - the local model can handle this; kept free")))
                rec = self._record(task, "local", resp.model, False, local_fit, bd,
                                   "Kept local: simple open request within the local model's ability.", local_text)
                dt = time.perf_counter() - t0
                self._bump(local_handled=1, total_latency_s=dt)
                return {**rec, "latency_s": round(dt, 2), "cost_usd": 0.0, "kind": "open"}
            emit(_ev("decision", kept=None,
                     note="local answer was empty or a refusal - escalating to a stronger model"))
            if live:
                emit({"type": "delta_reset"})
        else:
            emit(_ev("stage", stage="verifier", status="done"))
            emit(_ev("decision", kept=None,
                     note=f"local-fit {local_fit:.2f} too low for a knowledge/complex request - routing to a stronger cloud model"))

        emit(_ev("stage", stage="escalator", status="active"))
        resp = self._cloud_live(ask, 0.4, config.CLOUD_NUM_PREDICT, emit, live)
        if (resp is None or resp.is_mock) and self._local_real:
            # every cloud tier failed (network / quota) - answer locally rather than show a mock
            emit(_ev("escalate", tier="local", model=self.local_raw.model, answer="(prose answer)",
                     verifier="n/a", note="cloud tiers unavailable - fell back to the local model"))
            if local_text is None:
                lr = self._generate_live(self.local_raw, ask, 0.4, config.OPEN_NUM_PREDICT, emit, live)
                local_text = lr.text.strip()
            rec = self._record(task, "local", self.local_raw.model, False, local_fit, bd,
                               "Cloud unavailable: answered with the local model as a fallback.", local_text)
            emit(_ev("stage", stage="escalator", status="done"))
            dt = time.perf_counter() - t0
            self._bump(local_handled=1, total_latency_s=dt)
            return {**rec, "latency_s": round(dt, 2), "cost_usd": 0.0, "kind": "open"}

        text = resp.text.strip()
        cost = estimate_cost(resp.tier, approx_in, max(1, len(text) // 4))
        emit(_ev("escalate", tier=resp.tier, model=resp.model, answer="(prose answer)",
                 verifier="n/a", note=f"{resp.tier} generated a full answer"))
        rec = self._record(task, resp.tier, resp.model, True, local_fit, bd,
                           f"Routed to {resp.tier}: open knowledge/complex request beyond the small local model.", text)
        self._bump(escalated=1, total_cost_usd=cost)
        if config.LEARNING_ENABLED and not resp.is_mock and learnable and _worth_learning(text):
            self.store.add(task["id"], task["task_type"], prompt_core, text, resp.tier, time.time())
            self._bump(learned=1)
            emit(_ev("learn", stored=True, task_id=task["id"], tier=resp.tier,
                     note="answer cached - the same question will be served locally next time"))
        emit(_ev("stage", stage="escalator", status="done"))
        dt = time.perf_counter() - t0
        self._bump(total_latency_s=dt)
        return {**rec, "latency_s": round(dt, 2), "cost_usd": round(cost, 6), "kind": "open"}

    def _references(self, task: Dict, emit) -> str:
        """Grounding text for the prompt: excerpts from the user's uploaded
        documents, and a Wikipedia summary for time-sensitive factual questions."""
        blocks = []
        docs = task.get("docs") or []
        if docs:
            excerpt = "\n\n".join(f"[{d['file']}] {d['text']}" for d in docs)
            blocks.append("Use these excerpts from the user's uploaded documents to answer, and say "
                          f"which file the answer comes from:\n{excerpt}")
        if task.get("knowledge") and is_time_sensitive(task["prompt"]) and not docs:
            task["fresh_facts"] = True
            news = news_search(task["prompt"])
            if news:
                emit(_ev("tool", name="web search", result=f"{len(news)} headlines",
                         url=news[0]["url"], note=f"time-sensitive question - searched live news ({len(news)} results)"))
                lines = "\n".join(f"- {n['title']} ({n['source']}, {n['date']})" for n in news)
                blocks.append(
                    "Live news search results (newest first, with publication dates). Answer ONLY from these "
                    "headlines, mention the date/source of what you use, and say plainly if they do not "
                    "contain the answer. If the best headline is more than a few days older than today, say it "
                    "may be outdated and give its date. Do not use older knowledge for current events:\n" + lines)
            # headlines already cover a news question; an encyclopedia article would only add noise
            hit = None if (news and NEWS_RE.search(task["prompt"])) else wikipedia_lookup(task["prompt"])
            if hit:
                emit(_ev("tool", name="wikipedia", result=hit["title"], url=hit["url"],
                         note=f"time-sensitive question - looked up Wikipedia: {hit['title']}"))
                blocks.append("Possibly relevant up-to-date reference (Wikipedia, '" + hit["title"] + "'). Use it "
                              "only if it is actually about this question; if so, prefer it over older "
                              "knowledge and cite it. Do not guess specific details (exact dates, numbers) "
                              "that the reference does not state - say they are not given instead. If the "
                              "question asks who currently holds a role and the reference does not name them, "
                              "say you cannot confirm the current holder rather than guessing:\n"
                              + hit["extract"] + f"\nSource: {hit['url']}")
        return ("\n\n" + "\n\n".join(blocks)) if blocks else ""

    def _route_cloud_only(self, task: Dict, emit, t0: float) -> Dict:
        """Forced 'cloud only' mode: skip the local tier entirely (for comparison demos)."""
        kind = task.get("kind", "open")
        live = kind == "open" and not task.get("is_subtask")
        emit(_ev("stage", stage="planner", status="done"))
        emit(_ev("decision", kept=None, note="cloud-only mode (forced) - skipping the local tier"))
        emit(_ev("stage", stage="escalator", status="active"))
        if kind == "short":
            vfn = build_verifier_fn(task, infer=True)
            prompt = make_prompt(task, None)
        else:
            vfn = None
            prompt = (f"{_OPEN_STYLE}{_SUBTASK_STYLE if task.get('is_subtask') else ''}"
                      f"{self._references(task, emit)}\n\nRequest: {task['prompt']}")
        resp = self._cloud_live(prompt, 0.3, config.CLOUD_NUM_PREDICT if kind == "open" else None, emit, live)
        if resp is None or resp.is_mock:
            text, tier, model, cost = "(no cloud tier is reachable right now)", "groq", "unavailable", 0.0
        else:
            text = resp.text.strip()
            if vfn is not None and vfn.has_spec:
                text = _answerize(text, vfn)
            tier, model = resp.tier, resp.model
            cost = estimate_cost(tier, max(1, len(prompt) // 4), max(1, len(resp.text) // 4))
        emit(_ev("escalate", tier=tier, model=model,
                 answer="(prose answer)" if kind == "open" else text, verifier="n/a",
                 note=f"{tier} answered (cloud-only mode)"))
        rec = self._record(task, tier, model, True, 0.0,
                           {"consistency": 0.0, "verifier": 0.0, "trust": 0.0, "composite": 0.0},
                           "Cloud-only mode (forced by the user): local tier skipped.", text)
        emit(_ev("stage", stage="escalator", status="done"))
        dt = time.perf_counter() - t0
        self._bump(escalated=1, total_cost_usd=cost, total_latency_s=dt)
        return {**rec, "latency_s": round(dt, 2), "cost_usd": round(cost, 6), "kind": kind}

    # ---- side-by-side comparison ---------------------------------------- #
    def compare(self, message: str) -> Dict:
        """Answer the same message with the local model and the cloud model in
        parallel, reporting latency and cost of each (a demo of the trade-off)."""
        ask = f"{_OPEN_STYLE}\n\nRequest: {message}"

        def run_local():
            t = time.perf_counter()
            r = self.local_raw.generate(ask, temperature=0.4, n=1, max_tokens=config.OPEN_NUM_PREDICT)[0]
            return {"tier": "local", "model": r.model, "answer": r.text.strip(),
                    "latency_s": round(time.perf_counter() - t, 2), "cost_usd": 0.0, "available": not r.is_mock}

        def run_cloud():
            t = time.perf_counter()
            r = self._cloud_generate(ask, temperature=0.4, max_tokens=config.CLOUD_NUM_PREDICT)
            if r is None or r.is_mock:
                return {"tier": "cloud", "model": "unavailable", "answer": "(no cloud tier reachable)",
                        "latency_s": round(time.perf_counter() - t, 2), "cost_usd": 0.0, "available": False}
            return {"tier": r.tier, "model": r.model, "answer": r.text.strip(),
                    "latency_s": round(time.perf_counter() - t, 2), "available": True,
                    "cost_usd": round(estimate_cost(r.tier, max(1, len(ask) // 4), max(1, len(r.text) // 4)), 6)}

        with ThreadPoolExecutor(max_workers=2) as ex:
            fl, fc = ex.submit(run_local), ex.submit(run_cloud)
            return {"message": message, "local": fl.result(), "cloud": fc.result()}

    # ---- calculator tool ------------------------------------------------ #
    _EXPR_CHARS = re.compile(r"[\d.\s+\-*/×÷^()x]+")
    _EXPR_OK = re.compile(r"\d\s*(\*\*|[+\-*/×÷^x])\s*[(\d]")
    # "15% of 200", "18% GST on 2450", "12.5 percent tax on 800" (the amount of the tax/tip itself)
    _PCT_RE = re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:(?:gst|tax|vat|tip|interest|commission|service charge)\s+)?"
        r"(?:of|on)\s+(?:a\s+|an\s+|the\s+)?(?:rs\.?\s*|₹\s*|\$\s*)?(\d+(?:\.\d+)?)", re.I)
    _AGG = [
        (r"\b(sum|total|add|added|combined|altogether|plus)\b", sum),
        (r"\b(average|mean)\b", statistics.mean),
        (r"\b(median)\b", statistics.median),
        (r"\b(maximum|max|largest|highest|greatest|biggest)\b", max),
        (r"\b(minimum|min|smallest|lowest|least)\b", min),
        (r"\b(product|multiplied|multiply)\b", math.prod),
        (r"\b(difference|subtract|minus)\b", lambda xs: xs[0] - sum(xs[1:])),
    ]

    @classmethod
    def _try_arithmetic(cls, prompt: str):
        """Deterministic calculator tool, so arithmetic is always exact instead of
        trusting the small local model. Returns the value as a string, or None."""
        p = prompt.lower()
        # "15% of 200"
        m = cls._PCT_RE.search(p)
        if m:
            return _fmt_num(float(m.group(1)) / 100.0 * float(m.group(2)))
        # roots, powers, factorials in words: "square root of 144", "12 squared", "factorial of 5"
        num = r"(\d+(?:\.\d+)?)"
        for pattern, fn in (
            (rf"(?:square root of|sqrt\s*\(?)\s*{num}", math.sqrt),
            (rf"cube root of\s*{num}", lambda x: round(x ** (1 / 3), 10)),
            (rf"{num}\s*squared", lambda x: x * x),
            (rf"{num}\s*cubed", lambda x: x ** 3),
            (rf"(?:factorial of\s*{num}|{num}\s*factorial)", None),
        ):
            m = re.search(pattern, p)
            if not m:
                continue
            x = float(next(g for g in m.groups() if g is not None))
            if fn is None:
                if not x.is_integer() or x > 170:
                    return None
                return str(math.factorial(int(x)))
            return _fmt_num(float(fn(x)))
        # operator words between numbers -> symbols: "6 times 7", "10 minus 3",
        # "12 divided by 4", "2 to the power of 8"
        for words, sym in ((r"multiplied by|times", "*"), (r"divided by|over", "/"),
                           (r"to the power of|raised to", "**"), (r"plus", "+"), (r"minus", "-")):
            p = re.sub(rf"(?<=\d)\s*(?:{words})\s*(?=[\d(])", f" {sym} ", p)
        # a written expression: "12*(3+4)", "2^10", "7 x 8", "100 / 4 - 3"
        for cand in cls._EXPR_CHARS.findall(p):
            expr = cand.strip()
            if not cls._EXPR_OK.search(expr) or re.fullmatch(r"\d{3,4}\s*-\s*\d{2,4}", expr):
                continue                                    # skip plain ranges like 1914-1918
            expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
            expr = re.sub(r"(?<=[\d)\s])x(?=[\s\d(])", "*", expr)
            try:
                return _fmt_num(float(_safe_eval(expr)))
            except Exception:
                continue
        # aggregation words over a list of numbers: "sum of 2, 5, 19 and 102"
        nums = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", prompt)]
        if len(nums) < 2:
            return None
        for pattern, fn in cls._AGG:
            if re.search(pattern, p):
                return _fmt_num(float(fn(nums)))
        return None

    # ---- short / verifiable routing ------------------------------------ #
    def _route_short(self, task: Dict, emit, ex, t0: float) -> Dict:
        prompt_core = task["prompt"]
        verifier_fn = build_verifier_fn(task, infer=True)
        full_prompt = make_prompt(task, None)

        # deterministic tool fast-path (calculator / unit converter / dates)
        tool = self._try_tool(prompt_core)
        if tool is not None:
            name, tool_val = tool
            emit(_ev("stage", stage="planner", status="done"))
            emit(_ev("tool", name=name, result=tool_val,
                     note=f"answered exactly with the {name} = {tool_val}"))
            bd = {"consistency": 1.0, "verifier": 1.0, "trust": 1.0, "composite": 0.98}
            emit(_ev("decision", kept="local", note=f"answered exactly with the {name} - no LLM needed"))
            rec = self._record(task, "local", name.replace(" tool", "").replace(" ", "-") + "-tool", False, 0.98, bd,
                               f"Computed deterministically with the {name}.", tool_val)
            dt = time.perf_counter() - t0
            self._bump(local_handled=1, total_latency_s=dt)
            return {**rec, "latency_s": round(dt, 2), "cost_usd": 0.0, "kind": "short"}

        primed_prompt = full_prompt
        if ex and ex.similarity >= config.PRIME_SIM:
            emit(_ev("cache", hit=False, similarity=ex.similarity, source_task=ex.task_id,
                     note=f"similar past task found ({ex.similarity:.2f}); priming the local model with it as a hint"))
            primed_prompt = (
                f"Here is a solved similar example:\nExample task: {ex.prompt}\n"
                f"Example answer: {ex.answer}\n\nNow solve this task the same way.\n{full_prompt}")
            self._bump(primed=1)
        else:
            emit(_ev("cache", hit=False, similarity=(ex.similarity if ex else 0.0),
                     note="no sufficiently similar prior task - solving fresh"))

        # 2) sample the local tier (self-consistency), in parallel for speed
        emit(_ev("stage", stage="planner", status="done"))
        n = config.N_CONSISTENCY_SAMPLES
        emit(_ev("stage", stage="executor", status="active",
                 note=f"sampling the local ollama model {n}x for self-consistency"))
        with ThreadPoolExecutor(max_workers=n) as _ex:
            local_resps = [f.result()[0] for f in
                           [_ex.submit(self.local.generate, primed_prompt, 0.7, 1) for _ in range(n)]]

        def extract(text: str) -> str:
            # only pull a value out of prose when we know what shape the answer has;
            # otherwise keep the model's full reply (no chopping to the last word)
            if verifier_fn.has_spec:
                return _answerize(text, verifier_fn)
            return text.strip()

        answers = [extract(r.text) for r in local_resps]
        counts = Counter(_normalize(a) for a in answers)
        majority_norm, majority_count = counts.most_common(1)[0]
        consistency = majority_count / len(answers)
        local_majority = next((a for a in answers if _normalize(a) == majority_norm), answers[0])
        emit(_ev("votes", samples=answers, consistency=round(consistency, 2),
                 note=f"local model sampled {n}x - {majority_count}/{n} agreed on '{local_majority[:80]}'"))

        # verifier: pass/fail when the answer shape is checkable, abstain (0.5) otherwise
        if not verifier_fn(local_majority):
            vscore, vlabel = 0.0, "fail"
        elif verifier_fn.has_spec:
            vscore, vlabel = 1.0, "pass"
        else:
            vscore, vlabel = 0.5, "abstain"
        trust = self.trust.get(task["task_type"])
        w = self.router.w
        composite = w["consistency"] * consistency + w["verifier"] * vscore + w["trust"] * trust
        breakdown = {"consistency": round(consistency, 3), "verifier": vscore,
                     "trust": round(trust, 3), "composite": round(composite, 3)}
        gate = self.router.gate(task["task_type"])       # learned per task type
        emit(_ev("confidence", breakdown=breakdown, composite=round(composite, 3),
                 threshold=round(gate, 2), verifier=vlabel,
                 learned_gate=gate != config.CONF_THRESHOLD))
        emit(_ev("stage", stage="executor", status="done"))
        emit(_ev("stage", stage="verifier", status="active"))

        def keep_local(reason: str) -> Dict:
            rec = self._record(task, "local", local_resps[0].model, False, composite, breakdown, reason, local_majority)
            dt = time.perf_counter() - t0
            self._bump(local_handled=1, total_latency_s=dt)
            return {**rec, "latency_s": round(dt, 2), "cost_usd": 0.0, "kind": "short"}

        cloud_ok = bool(self.cloud) and task.get("force") != "local"
        if composite >= gate or not cloud_ok:
            emit(_ev("stage", stage="verifier", status="done"))
            note = (f"composite {composite:.2f} >= gate {gate:.2f} - keep the free local answer"
                    if composite >= gate else
                    f"composite {composite:.2f} < gate, but cloud escalation is off (local-only) - keeping the local answer")
            emit(_ev("decision", kept="local", note=note))
            self.trust.update(task["task_type"], True)
            return keep_local(f"Kept local: composite {composite:.2f} vs threshold {gate:.2f}.")

        # 3) escalate
        emit(_ev("stage", stage="verifier", status="done"))
        emit(_ev("stage", stage="escalator", status="active"))
        emit(_ev("decision", kept=None,
                 note=f"composite {composite:.2f} < gate {gate:.2f} - escalating to a stronger model"))
        approx_in = max(1, len(full_prompt) // 4)
        best = None
        for provider in self.cloud:
            esc = provider.generate(full_prompt, temperature=0.2, n=1)[0]
            if esc.is_mock and self._local_real:
                emit(_ev("escalate", tier=esc.tier, model=esc.model, answer="(unavailable)",
                         verifier="fail", note=f"{esc.tier} unreachable - trying the next tier"))
                continue
            esc_ans = extract(esc.text)
            esc_pass = verifier_fn(esc_ans)
            emit(_ev("escalate", tier=esc.tier, model=esc.model, answer=esc_ans,
                     verifier="pass" if esc_pass else "fail",
                     note=f"{esc.tier} returned '{esc_ans[:80]}' ({'verified' if esc_pass else 'unverified'})"))
            if best is None:
                best = (esc, esc_ans)
            if esc_pass:
                best = (esc, esc_ans)
                break
        else:
            if best is None:
                emit(_ev("stage", stage="escalator", status="done"))
                return keep_local("Cloud unavailable: returned the local majority answer as best effort.")

        esc, esc_ans = best
        esc_pass = verifier_fn(esc_ans)
        cost = estimate_cost(esc.tier, approx_in, max(1, len(esc.text) // 4))
        self._bump(escalated=1, total_cost_usd=cost)
        reason = (f"Escalated to {esc.tier}: local composite {composite:.2f} < threshold {gate:.2f}."
                  if esc_pass else f"Escalated to {esc.tier} (unverified best effort): local composite {composite:.2f}.")
        rec = self._record(task, esc.tier, esc.model, True, composite, breakdown, reason, esc_ans)
        self.trust.update(task["task_type"], False)
        # LEARN: store the verified cloud answer so next time local can handle it
        if config.LEARNING_ENABLED and esc_pass and not esc.is_mock and _worth_learning(esc_ans):
            self.store.add(task["id"], task["task_type"], prompt_core, esc_ans, esc.tier, time.time())
            self._bump(learned=1)
            emit(_ev("learn", stored=True, task_id=task["id"], tier=esc.tier,
                     note="stored as a verified exemplar - a similar task will now be handled locally"))
        emit(_ev("stage", stage="escalator", status="done"))
        dt = time.perf_counter() - t0
        self._bump(total_latency_s=dt)
        return {**rec, "latency_s": round(dt, 2), "cost_usd": round(cost, 6), "kind": "short"}

    def _record(self, task, tier, model, escalated, composite, breakdown, reason, answer) -> Dict:
        # what this answer would have cost had it gone straight to the cloud tier
        # (the "always escalate" baseline behind the cost-saved figure)
        base_tier = self.cloud[0].tier if self.cloud else "groq"
        self._bump(baseline_cost_usd=estimate_cost(
            base_tier, max(1, len(task["prompt"]) // 4) + 60, max(8, len(str(answer)) // 4)))
        rec = {
            "task_id": task["id"], "task_type": task["task_type"],
            "model_used": model, "tier": tier, "escalated": escalated,
            "confidence_composite": round(composite, 4),
            "confidence_breakdown": breakdown, "reason": reason, "final_answer": answer,
        }
        self.audit.log(rec)
        return rec

    # ---- live event plumbing ------------------------------------------- #
    @staticmethod
    def _live(fn: Callable[[Callable[[Dict], None]], Dict]) -> Iterator:
        """Run fn(emit) in a worker thread and yield its events *as they happen*
        (so the UI trace is live), then yield ('__result__', value)."""
        q: "queue.Queue" = queue.Queue()
        box: Dict = {}
        stop = threading.Event()

        def emit(ev: Dict) -> None:
            if stop.is_set():                 # the consumer is gone: abort the work
                raise _Cancelled()
            q.put(ev)

        def work():
            try:
                box["res"] = fn(emit)
            except _Cancelled:
                pass
            except Exception as exc:          # surface the failure instead of hanging
                box["err"] = exc
            finally:
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                ev = q.get()
                if ev is None:
                    break
                yield ev
        finally:
            stop.set()                        # also runs when the caller closes us early
        if "err" in box:
            raise box["err"]
        yield ("__result__", box.get("res"))

    def _result_event(self, rid: str, res: Dict, **extra) -> Dict:
        return _ev("result", mode="route", kind=res.get("kind", "short"), task_id=rid,
                   answer=res.get("final_answer"), tier=res.get("tier"), model=res.get("model_used"),
                   escalated=res.get("escalated"), confidence=res.get("confidence_composite"),
                   confidence_breakdown=res.get("confidence_breakdown"), reason=res.get("reason"),
                   latency_s=res.get("latency_s"), cost_usd=res.get("cost_usd"),
                   learned_hit=res.get("learned_hit", False), **extra)

    # ---- LangGraph chat workflow ---------------------------------------- #
    # contextualize -> memory -> planner -> executor | parallel_executor -> respond
    # Each node is a stateless agent step; events stream to the UI through the
    # `emit` callable carried in the graph state.
    def _build_graph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:
            return None
        g = StateGraph(ChatState)
        g.add_node("contextualize", self._n_contextualize)
        g.add_node("memory", self._n_memory)
        g.add_node("planner", self._n_planner)
        g.add_node("executor", self._n_executor)
        g.add_node("parallel_executor", self._n_parallel)
        g.add_node("respond", self._n_respond)
        g.add_edge(START, "contextualize")
        g.add_edge("contextualize", "memory")
        g.add_conditional_edges("memory", lambda st: "respond" if st.get("res") else "planner",
                                {"respond": "respond", "planner": "planner"})
        g.add_conditional_edges("planner",
                                lambda st: "parallel_executor" if st["cls"]["mode"] == "decompose" else "executor",
                                {"parallel_executor": "parallel_executor", "executor": "executor"})
        g.add_edge("executor", "respond")
        g.add_edge("respond", END)
        g.add_edge("parallel_executor", END)
        return g.compile()

    def _run_graph(self, st: Dict) -> Dict:
        if self._graph is None:
            self._graph = self._build_graph() or False
        if self._graph:
            return self._graph.invoke(st)
        # LangGraph unavailable: same nodes, run in order
        for node in (self._n_contextualize, self._n_memory):
            st = {**st, **node(st)}
        if st.get("res"):
            return {**st, **self._n_respond(st)}
        st = {**st, **self._n_planner(st)}
        if st["cls"]["mode"] == "decompose":
            return {**st, **self._n_parallel(st)}
        st = {**st, **self._n_executor(st)}
        return {**st, **self._n_respond(st)}

    def _n_contextualize(self, st: Dict) -> Dict:
        """Resolve follow-ups ('why did it start?') against the conversation."""
        if not st.get("context") or st["mode"] == "local":
            return {}
        rewritten = self._contextualize(st["message"], st["context"])
        norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
        if norm(rewritten) == norm(st["message"]):          # unchanged apart from punctuation/case
            return {}
        st["emit"](_ev("context", original=st["message"], rewritten=rewritten,
                       note="follow-up question - rewritten using the conversation so far"))
        return {"message": rewritten}

    def _n_memory(self, st: Dict) -> Dict:
        """Retrieve the user's documents, then check learned memory for this exact request."""
        emit, message = st["emit"], st["message"]
        docs = []
        if st.get("session"):
            docs = [d for d in get_documents().search(st["session"], message, k=4) if d["score"] >= 0.25]
            if docs:
                emit(_ev("docs", files=sorted({d["file"] for d in docs}),
                         snippets=[{"file": d["file"], "text": d["text"][:220], "score": d["score"]} for d in docs],
                         note=f"found {len(docs)} relevant passages in your uploaded documents"))
        if (docs or st.get("fresh") or st["mode"] == "cloud" or not config.LEARNING_ENABLED):
            return {"docs": docs}
        ex0 = self.store.nearest(message)
        if not safe_to_reuse(message, ex0, config.CACHE_SIM):
            return {"docs": docs}
        emit(_ev("intent", mode="route", reason="recognised from learned memory - answering directly"))
        task = {"id": st["rid"], "task_type": ex0.task_type, "prompt": message, "constraints": []}
        return {"docs": docs, "res": self._route_with_learning(task, emit)}

    def _n_planner(self, st: Dict) -> Dict:
        """Planner agent: classify the request and, if multi-part, split it."""
        emit, message, mode = st["emit"], st["message"], st["mode"]
        emit(_ev("thought", text="Classifying the request..."))
        cls = self.classify(message, use_llm=mode != "local")
        subs: List[Dict] = []
        if st.get("docs"):
            # a question about the user's files: answer it as one grounded, open task
            cls = {**cls, "mode": "route", "kind": "open", "knowledge": True}
        if cls["mode"] == "decompose":
            subs = decompose(message, use_llm=mode != "local")
            if len(subs) < 2:                       # planner found only one part -> just route it
                cls = {**cls, "mode": "route"}
        reason = ("multiple independent questions - split & answer each in parallel" if cls["mode"] == "decompose"
                  else ("question about your uploaded documents" if st.get("docs") else
                        f"single {cls['kind']} task" + (" (needs knowledge)" if cls["knowledge"] else "")))
        emit(_ev("intent", mode=cls["mode"], reason=reason, kind=cls["kind"], task_type=cls.get("task_type"),
                 difficulty=round(cls["difficulty"], 2), knowledge=cls["knowledge"], force=mode))
        return {"cls": cls, "subs": subs}

    def _n_executor(self, st: Dict) -> Dict:
        """Executor agent (single task): memory -> tools -> gate -> escalate -> learn."""
        emit, cls, message = st["emit"], st["cls"], st["message"]
        emit(_ev("thought", text="Handling as a single task. Checking learned memory first..."))
        task = {"id": st["rid"], "task_type": cls.get("task_type") or _classify({"prompt": message, "domain": ""}),
                "prompt": message, "constraints": [],
                "kind": cls["kind"], "difficulty": cls["difficulty"], "knowledge": cls["knowledge"],
                "force": st["mode"], "fresh": st.get("fresh", False), "docs": st.get("docs") or []}
        emit(_ev("stage", stage="planner", status="active"))
        return {"res": self._route_with_learning(task, emit)}

    def _n_respond(self, st: Dict) -> Dict:
        st["emit"](self._result_event(st["rid"], st["res"]))
        return {}

    def _n_parallel(self, st: Dict) -> Dict:
        """Parallel executor: route every subtask independently, concurrently."""
        emit, rid, subs, mode = st["emit"], st["rid"], st["subs"], st["mode"]
        emit(_ev("thought", text="Breaking the request into independent subtasks, classifying each, and running them in parallel."))
        emit(_ev("plan", subtasks=[{"prompt": s["prompt"], "difficulty": s["difficulty"]} for s in subs]))
        t0 = time.perf_counter()

        def run_sub(i: int, s: Dict):
            if "kind" in s:
                sc = {"kind": s["kind"], "difficulty": s["difficulty"],
                      "knowledge": bool(s.get("knowledge", False)),
                      "task_type": s.get("type") or self._heuristic_class(s["prompt"])["task_type"]}
            else:
                # planner gave no labels -> classify EACH subtask independently
                sc = self.classify(s["prompt"], allow_multi=False, use_llm=mode != "local")
            task = {"id": f"{rid}-s{i+1}",
                    "task_type": sc.get("task_type") or _classify({"prompt": s["prompt"], "domain": ""}),
                    "prompt": s["prompt"], "constraints": [], "is_subtask": True,
                    "kind": sc["kind"], "difficulty": sc["difficulty"], "knowledge": sc["knowledge"],
                    "force": mode, "fresh": st.get("fresh", False)}
            try:
                res = self._route_with_learning(task, lambda e: None)
            except Exception as exc:
                res = {"final_answer": f"(this part failed: {exc})", "tier": "local",
                       "escalated": False, "reason": "subtask error", "latency_s": 0.0}
            return i, s, sc, res

        done = []
        with ThreadPoolExecutor(max_workers=min(config.MAX_PARALLEL_SUBTASKS, max(1, len(subs)))) as exr:
            futs = [exr.submit(run_sub, i, s) for i, s in enumerate(subs)]
            for f in as_completed(futs):          # stream each part as soon as it finishes
                i, s, sc, res = f.result()
                done.append((i, s, sc, res))
                emit(_ev("subtask_result", index=i + 1, prompt=s["prompt"], task_id=f"{rid}-s{i+1}",
                         kind=sc["kind"], difficulty=round(sc["difficulty"], 2),
                         knowledge=sc["knowledge"], tier=res.get("tier"),
                         model=res.get("model_used"),
                         answer=res.get("final_answer"), escalated=res.get("escalated"),
                         confidence=res.get("confidence_composite"),
                         reason=res.get("reason"), latency_s=res.get("latency_s"),
                         cost_usd=res.get("cost_usd", 0.0),
                         learned_hit=res.get("learned_hit", False)))
        done.sort(key=lambda x: x[0])
        wall = time.perf_counter() - t0
        seq = sum(res.get("latency_s", 0) or 0 for _, _, _, res in done)
        combined = "\n\n".join(f"**{_sub_heading(s['prompt'])}**\n\n{res.get('final_answer')}"
                               for _, s, _, res in done)
        emit(_ev("result", mode="decompose", task_id=rid, n_subtasks=len(done),
                 answer=combined,
                 wall_time_s=round(wall, 2), sequential_time_s=round(seq, 2),
                 speedup=round(seq / wall, 2) if wall else 1.0,
                 cost_usd=round(sum(res.get("cost_usd", 0.0) or 0.0 for _, _, _, res in done), 6),
                 local_count=sum(1 for _, _, _, r in done if not r.get("escalated")),
                 cloud_count=sum(1 for _, _, _, r in done if r.get("escalated"))))
        return {}

    # ---- public streaming entry point ---------------------------------- #
    def stream(self, message: str, context: Optional[List[Dict]] = None, session: Optional[str] = None,
               mode: str = "auto", fresh: bool = False) -> Iterator[Dict]:
        """mode: auto (confidence-gated) | local (never call a cloud LLM) |
        cloud (skip the local tier). fresh: bypass learned memory (regenerate)."""
        self._bump(requests=1)
        rid = self._new_id()
        mode = mode if mode in ("auto", "local", "cloud") else "auto"
        budget = config.CLOUD_BUDGET_USD_PER_DAY
        over_budget = mode == "auto" and budget > 0 and self.spent_today() >= budget
        if over_budget:
            mode = "local"                      # daily cloud budget used up: stay free
        yield _ev("start", task_id=rid, mode=mode, fresh=fresh)
        if over_budget:
            yield _ev("notice", text=f"today's cloud budget (${budget:.4f}) is used up - answering locally "
                                     f"until tomorrow (set CLOUD_BUDGET_USD_PER_DAY to change it)")
        st = {"rid": rid, "message": message, "context": context or [], "session": session,
              "mode": mode, "fresh": fresh}
        for item in self._live(lambda emit: self._run_graph({**st, "emit": emit})):
            if not isinstance(item, tuple):
                yield item
        yield _ev("done")

    def feedback(self, task_id: str, positive: bool) -> Dict:
        rec = self.audit.get(task_id)
        if not rec:
            return {"ok": False, "error": "unknown task_id"}
        self.trust.update(rec.get("task_type", "general"), positive)
        forgot = None
        if not positive:
            # a wrong answer must not be served again from learned memory:
            # drop the exemplar it came from (cache hit) or that it created (learned)
            for ex_id in (rec.get("source_exemplar"), task_id):
                if ex_id and self.store.remove(ex_id):
                    forgot = ex_id
        # a human verdict on a gated local answer is a labelled example for the
        # learned per-type confidence gate
        bd = rec.get("confidence_breakdown") or {}
        if rec.get("tier") == "local" and "consistency" in bd and \
                str(rec.get("reason", "")).startswith("Kept local: composite"):
            from .router.thresholds import get_threshold_learner
            get_threshold_learner().observe(rec.get("task_type", "general"),
                                            rec.get("confidence_composite", 0.0), positive, "feedback")
        return {"ok": True, "task_type": rec.get("task_type"), "positive": positive, "forgot": forgot}

    def metrics_snapshot(self) -> Dict:
        m = dict(self.metrics)
        n = max(1, m["requests"])
        m["avg_latency_s"] = round(m["total_latency_s"] / n, 2)
        routed = max(1, m["local_handled"] + m["escalated"])   # per (sub)task, not per message
        m["local_rate"] = round(m["local_handled"] / routed, 3)
        m["cache_hit_rate"] = round(m["cache_hits"] / routed, 3)
        m["exemplars_learned"] = self.store.count()
        m["spent_today_usd"] = round(self.spent_today(), 6)
        m["budget_usd_per_day"] = config.CLOUD_BUDGET_USD_PER_DAY
        m["routed_tasks"] = int(m["local_handled"] + m["escalated"])
        base = m.get("baseline_cost_usd", 0.0)
        m["cost_saving"] = round(max(0.0, 1.0 - m["total_cost_usd"] / base), 4) if base > 0 else 0.0
        return m


_ENGINE: Optional[ChatEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> ChatEngine:
    global _ENGINE
    with _ENGINE_LOCK:                 # startup warm-up and the first request can race
        if _ENGINE is None:
            _ENGINE = ChatEngine()
    return _ENGINE
