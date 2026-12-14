from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import config

# Adaptive local learning: when a task escalates to a cloud tier AND the answer
# verifies, we store it as a *verified exemplar*. On a similar future task the
# system retrieves the nearest exemplar and either
#   (a) serves it locally when similarity is very high  -> "cache hit" ($0), or
#   (b) few-shot primes the local model with it         -> local handles it.
# Either way the workload migrates back to the cheap local tier over time.

CACHE_SIM = float(config.__dict__.get("CACHE_SIM", 0.90))
PRIME_SIM = float(config.__dict__.get("PRIME_SIM", 0.62))


@dataclass
class Exemplar:
    task_id: str
    task_type: str
    prompt: str
    answer: str
    source_tier: str
    created_s: float
    similarity: float = 0.0


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


_STOP = set("""a an the is are was were be been being of to in on at for from by with and or
what whats who whom whose which when where why how do does did can could would should will
please tell me give show find return only just about this that these those it its i you your
my we our they their value number answer result""".split())


def _numbers(text: str) -> List[str]:
    return sorted(re.findall(r"-?\d+(?:\.\d+)?", text or ""))


def _content(text: str) -> set:
    return {t for t in _tokens(text) if t not in _STOP and not t.isdigit()}


def safe_to_reuse(prompt: str, ex: "Exemplar", min_sim: float) -> bool:
    """A cached answer may only be served for the *same* question: identical
    numbers, and either identical content words or near-identical meaning.
    Stops e.g. 'mean of 2,4,6,9' being answered with the cached 'mean of 2,4,6,8'."""
    if ex is None or ex.similarity < min_sim:
        return False
    if _numbers(prompt) != _numbers(ex.prompt):
        return False
    if _content(prompt) == _content(ex.prompt):
        return True
    return ex.similarity >= max(min_sim, 0.97)


class ExemplarStore:
    """Verified-exemplar memory backing the self-improving local tier."""

    def __init__(self, collection_name: str = "exemplars"):
        self._lock = threading.Lock()
        self._backend = None
        self._items: List[Exemplar] = []
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
            self._col = self._client.get_or_create_collection(name=collection_name)
            self._backend = "chroma"
        except Exception:
            self._backend = "memory"

    def add(self, task_id: str, task_type: str, prompt: str, answer: str,
            source_tier: str, created_s: float) -> None:
        # the same question learned again (regenerate, different casing/punctuation)
        # replaces its old entry instead of piling up duplicates
        prev = self.nearest(prompt)
        if prev is not None and not prev.task_id.startswith("seed-") and \
                safe_to_reuse(prompt, prev, 0.97):
            task_id = prev.task_id
        with self._lock:
            if self._backend == "chroma":
                try:
                    self._col.upsert(
                        ids=[task_id],
                        documents=[prompt],
                        metadatas=[{
                            "task_id": task_id,
                            "task_type": task_type, "answer": answer,
                            "source_tier": source_tier, "created_s": created_s,
                            "prompt": prompt,
                        }])
                    return
                except Exception:
                    self._backend = "memory"
            self._items.append(Exemplar(task_id, task_type, prompt, answer,
                                        source_tier, created_s))

    def add_many(self, items: List[tuple]) -> None:
        """Batch insert of (task_id, task_type, prompt, answer, source_tier, created_s):
        one embedding pass and one write instead of one per item (seeding 25
        exemplars one by one took over a minute)."""
        if not items:
            return
        with self._lock:
            if self._backend == "chroma":
                try:
                    self._col.upsert(
                        ids=[i[0] for i in items],
                        documents=[i[2] for i in items],
                        metadatas=[{"task_id": i[0], "task_type": i[1], "answer": i[3],
                                    "source_tier": i[4], "created_s": i[5], "prompt": i[2]} for i in items])
                    return
                except Exception:
                    self._backend = "memory"
            self._items.extend(Exemplar(*i) for i in items)

    def nearest(self, prompt: str) -> Optional[Exemplar]:
        with self._lock:
            if self._backend == "chroma":
                try:
                    n = self._col.count()
                    if n == 0:
                        return None
                    res = self._col.query(query_texts=[prompt], n_results=1)
                    docs = (res.get("documents") or [[]])[0]
                    metas = (res.get("metadatas") or [[]])[0]
                    dists = (res.get("distances") or [[]])[0]
                    if not docs:
                        return None
                    m = metas[0]
                    # chroma cosine distance -> similarity, then blend with lexical
                    d = dists[0] if dists else 1.0
                    sem = max(0.0, 1.0 - float(d))
                    lex = _jaccard(prompt, m.get("prompt", docs[0]))
                    sim = max(sem, lex)
                    return Exemplar(
                        task_id=str(m.get("task_id", "")), task_type=str(m.get("task_type", "general")),
                        prompt=str(m.get("prompt", docs[0])), answer=str(m.get("answer", "")),
                        source_tier=str(m.get("source_tier", "groq")),
                        created_s=float(m.get("created_s", 0.0)), similarity=round(sim, 3))
                except Exception:
                    self._backend = "memory"
            best, best_sim = None, 0.0
            for ex in self._items:
                sim = _jaccard(prompt, ex.prompt)
                if sim > best_sim:
                    best, best_sim = ex, sim
            if best is None:
                return None
            return Exemplar(best.task_id, best.task_type, best.prompt, best.answer,
                            best.source_tier, best.created_s, round(best_sim, 3))

    def remove(self, task_id: str) -> bool:
        """Forget an exemplar (e.g. after thumbs-down feedback on its answer)."""
        with self._lock:
            if self._backend == "chroma":
                try:
                    if not self._col.get(ids=[task_id]).get("ids"):
                        return False
                    self._col.delete(ids=[task_id])
                    return True
                except Exception:
                    return False
            before = len(self._items)
            self._items = [e for e in self._items if e.task_id != task_id]
            return len(self._items) < before

    def list(self, limit: int = 200, query: str = "") -> List[Dict]:
        """Everything the system has learned (newest first), optionally filtered."""
        with self._lock:
            if self._backend == "chroma":
                try:
                    metas = self._col.get(include=["metadatas"]).get("metadatas") or []
                except Exception:
                    metas = []
            else:
                metas = [e.__dict__ for e in self._items]
        q = (query or "").lower().strip()
        rows = [{"task_id": str(m.get("task_id", "")), "task_type": str(m.get("task_type", "")),
                 "prompt": str(m.get("prompt", "")), "answer": str(m.get("answer", "")),
                 "source_tier": str(m.get("source_tier", "")), "created_s": float(m.get("created_s", 0.0)),
                 "seed": str(m.get("task_id", "")).startswith("seed-")}
                for m in metas]
        if q:
            rows = [r for r in rows if q in r["prompt"].lower() or q in r["answer"].lower()]
        rows.sort(key=lambda r: (r["seed"], -r["created_s"]))
        return rows[:max(1, limit)]

    def clear(self) -> int:
        """Forget everything learned. Returns how many exemplars were removed."""
        with self._lock:
            if self._backend == "chroma":
                try:
                    ids = self._col.get().get("ids") or []
                    if ids:
                        self._col.delete(ids=ids)
                    return len(ids)
                except Exception:
                    return 0
            n = len(self._items)
            self._items = []
            return n

    def count(self) -> int:
        with self._lock:
            if self._backend == "chroma":
                try:
                    return self._col.count()
                except Exception:
                    return len(self._items)
            return len(self._items)


# Seed the learned memory so the local tier is strong out of the box. Each entry
# is a (prompt, verified answer, task_type) the system "already learned".
SEED_EXEMPLARS = [
    ("Compute the total of invoice line items 120.50, 33.00 and 46.50. Return the numeric total.", "200.00", "finance"),
    ("Apply a 10 percent discount to a 250 invoice and return the final amount.", "225", "finance"),
    ("Apply 18 percent GST to a 500 invoice and return only the tax amount.", "90", "finance"),
    ("A customer buys 3 items at 24.99 each, 15 percent off the subtotal, then 8 percent tax. Return the final total to 2 decimals.", "68.82", "finance"),
    ("Reconcile a payment of 1000 against two open invoices 600 and 400 and return the number fully settled.", "2", "finance"),
    ("Net profit is revenue 5000 minus costs 3200. Return the net profit.", "1800", "finance"),
    ("Convert 250 USD to EUR at a rate of 0.90. Return the EUR amount.", "225", "finance"),
    ("Commission is 10 percent of a 5000 sale. Return the commission.", "500", "sales"),
    ("A deal worth 20000 at probability 0.5 has what forecast value? Return the number.", "10000", "sales"),
    ("A candidate has 5 years experience; the role requires 3. Return ELIGIBLE or NOT_ELIGIBLE.", "ELIGIBLE", "hr"),
    ("Payroll: 40 hours at 25 per hour. Return the gross pay.", "1000", "hr"),
    ("Employee requested 12 leave days but only 10 remain and no negative balance is allowed. Return the days that can be approved.", "10", "hr"),
    ("A campaign had 2000 impressions and 50 clicks. Return the click-through rate as a percentage to one decimal.", "2.5", "analytics"),
    ("Conversion rate: 20 conversions from 400 visits, as a percentage. Return the number.", "5", "analytics"),
    ("Return the mean of 2, 4, 6 and 8.", "5", "analytics"),
    ("Given monthly revenue 100, 150 and 200, return the total quarterly revenue.", "450", "analytics"),
    ("A P1 support ticket has been open 5 hours with a 4-hour SLA. Return BREACHED or WITHIN_SLA.", "BREACHED", "support"),
    ("Route a billing complaint to the correct queue among tech, billing, sales. Return the queue name.", "billing", "support"),
    ("Escalate to tier-2 only if sentiment is negative AND the customer is enterprise; both hold. Return ESCALATE or KEEP.", "ESCALATE", "support"),
    ("A task is due in 3 days and takes 5 days. Return ON_TIME or DELAYED.", "DELAYED", "operations"),
    ("Ship only if paid AND in-stock AND address-verified; all three are true. Return SHIP or HOLD.", "SHIP", "operations"),
    ("Stock is 5 units and the reorder threshold is 10. Return REORDER or HOLD.", "REORDER", "operations"),
    ("From the list 10, 20, 30, 40 return the maximum value.", "40", "data_extraction"),
    ("Deduplicate the list a, b, a, c, b and return the number of unique items.", "3", "data_extraction"),
    ("From transactions with statuses ok, ok, failed, ok return the count of failed.", "1", "data_extraction"),
]


def seed_store(store: Optional[ExemplarStore] = None, force: bool = False) -> int:
    store = store or get_store()
    if store.count() > 0 and not force:
        return store.count()
    store.add_many([(f"seed-{i+1}", ttype, prompt, answer, "groq", float(i))
                    for i, (prompt, answer, ttype) in enumerate(SEED_EXEMPLARS)])
    return store.count()


_STORE: Optional[ExemplarStore] = None


def get_store() -> ExemplarStore:
    global _STORE
    if _STORE is None:
        _STORE = ExemplarStore()
    return _STORE
