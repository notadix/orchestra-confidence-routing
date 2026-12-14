"""Deterministic assistant tools used by the chat engine before any LLM:
unit conversion, date arithmetic, a Wikipedia lookup for up-to-date facts, and
a per-conversation document store for question answering over uploaded files."""
from __future__ import annotations

import datetime as _dt
import io
import json
import re
import threading
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from .. import config

# ---- unit conversion ------------------------------------------------------ #
# factor to the base unit of each dimension
_UNITS: Dict[str, tuple] = {}


def _reg(dim: str, factor: float, *names: str) -> None:
    for n in names:
        _UNITS[n] = (dim, factor)


_reg("length", 0.001, "mm", "millimeter", "millimeters", "millimetre", "millimetres")
_reg("length", 0.01, "cm", "centimeter", "centimeters", "centimetre", "centimetres")
_reg("length", 1.0, "m", "meter", "meters", "metre", "metres")
_reg("length", 1000.0, "km", "kilometer", "kilometers", "kilometre", "kilometres")
_reg("length", 0.0254, "in", "inch", "inches")
_reg("length", 0.3048, "ft", "foot", "feet")
_reg("length", 0.9144, "yd", "yard", "yards")
_reg("length", 1609.344, "mi", "mile", "miles")
_reg("mass", 0.001, "mg", "milligram", "milligrams")
_reg("mass", 1.0, "g", "gram", "grams")
_reg("mass", 1000.0, "kg", "kilogram", "kilograms", "kilo", "kilos")
_reg("mass", 1_000_000.0, "tonne", "tonnes", "metric ton", "metric tons")
_reg("mass", 453.59237, "lb", "lbs", "pound", "pounds")
_reg("mass", 28.349523125, "oz", "ounce", "ounces")
_reg("volume", 0.001, "ml", "milliliter", "milliliters", "millilitre", "millilitres")
_reg("volume", 1.0, "l", "liter", "liters", "litre", "litres")
_reg("volume", 3.785411784, "gallon", "gallons", "gal")
_reg("time", 1.0, "s", "sec", "secs", "second", "seconds")
_reg("time", 60.0, "min", "mins", "minute", "minutes")
_reg("time", 3600.0, "h", "hr", "hrs", "hour", "hours")
_reg("time", 86400.0, "day", "days")
_reg("time", 604800.0, "week", "weeks")
_reg("speed", 1 / 3.6, "km/h", "kmh", "kph", "kilometers per hour", "kilometres per hour")
_reg("speed", 0.44704, "mph", "miles per hour")
_reg("speed", 1.0, "m/s", "meters per second", "metres per second")
_reg("data", 1.0, "b", "byte", "bytes")
_reg("data", 1024.0, "kb", "kilobyte", "kilobytes")
_reg("data", 1024.0 ** 2, "mb", "megabyte", "megabytes")
_reg("data", 1024.0 ** 3, "gb", "gigabyte", "gigabytes")
_reg("data", 1024.0 ** 4, "tb", "terabyte", "terabytes")
_TEMPS = {"c": "c", "°c": "c", "celsius": "c", "centigrade": "c",
          "f": "f", "°f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k", "kelvins": "k"}

_UNIT_ALT = "|".join(sorted((re.escape(u) for u in list(_UNITS) + list(_TEMPS)), key=len, reverse=True))
_CONV_RE = re.compile(
    rf"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+)?({_UNIT_ALT})\s+(?:to|in|into|as)\s+(?:degrees?\s+)?({_UNIT_ALT})\b",
    re.I)


def _fmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def convert_units(prompt: str) -> Optional[str]:
    m = _CONV_RE.search(prompt or "")
    if not m:
        return None
    val, a, b = float(m.group(1)), m.group(2).lower(), m.group(3).lower()
    if a in _TEMPS and b in _TEMPS:
        a, b = _TEMPS[a], _TEMPS[b]
        c = {"c": val, "f": (val - 32) * 5 / 9, "k": val - 273.15}[a]
        out = {"c": c, "f": c * 9 / 5 + 32, "k": c + 273.15}[b]
        return f"{_fmt(round(out, 2))} °{b.upper()}" if b != "k" else f"{_fmt(round(out, 2))} K"
    if a in _UNITS and b in _UNITS and _UNITS[a][0] == _UNITS[b][0]:
        out = val * _UNITS[a][1] / _UNITS[b][1]
        return f"{_fmt(round(out, 4))} {m.group(3)}"
    return None


# ---- dates ------------------------------------------------------------------ #
# longest names first, so "August" is not matched as "Aug" + leftover "ust"
_MONTHS = "|".join(sorted("jan feb mar apr may jun jul aug sep sept oct nov dec january february march "
                          "april june july august september october november december".split(),
                          key=len, reverse=True))
_DATE_RE = re.compile(
    rf"(\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}\s+(?:{_MONTHS})\.?(?:,?\s+\d{{4}})?|(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?)",
    re.I)


def _parse_date(text: str, today: _dt.date) -> Optional[_dt.date]:
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.strip().rstrip(".").replace(",", ""))
    t = re.sub(r"\bsept\b", "sep", t, flags=re.I)
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return _dt.datetime.strptime(t, fmt).date()
        except ValueError:
            pass
    for fmt in ("%d %B", "%d %b", "%B %d", "%b %d"):
        try:
            d = _dt.datetime.strptime(t, fmt).date().replace(year=today.year)
            return d if d >= today else d.replace(year=today.year + 1)   # "next" occurrence
        except ValueError:
            pass
    return None


def date_tool(prompt: str, today: Optional[_dt.date] = None) -> Optional[str]:
    p = (prompt or "").lower()
    today = today or _dt.date.today()
    if re.search(r"\b(what(?:'s| is)? (?:the )?(?:date|day) (?:is it )?today|today'?s date|what day is (?:it )?today)\b", p):
        return today.strftime("%A, %d %B %Y")
    dates = [_parse_date(m.group(0), today) for m in _DATE_RE.finditer(prompt or "")]
    dates = [d for d in dates if d]
    if re.search(r"\bdays?\s+(?:until|till|to|left until|remaining until)\b", p) and len(dates) >= 1:
        n = (dates[0] - today).days
        return f"{n} days"
    off = re.search(r"\b(\d+)\s+(day|week)s?\s+(after|before|from)\s*(today|now)?", p)
    if off:
        base = today if off.group(4) else (dates[0] if dates else None)
        if base is not None:
            n = int(off.group(1)) * (7 if off.group(2) == "week" else 1)
            n = -n if off.group(3) == "before" else n
            return (base + _dt.timedelta(days=n)).strftime("%A, %d %B %Y")
    if re.search(r"\bdays?\s+between\b", p) and len(dates) >= 2:
        return f"{abs((dates[1] - dates[0]).days)} days"
    if re.search(r"\bwhat day(?: of the week)? (?:is|was|will be|falls on)\b", p) and len(dates) == 1:
        return dates[0].strftime("%A")
    return None


# ---- Wikipedia lookup (fresh facts) -------------------------------------- #
FRESH_RE = re.compile(
    r"\b(current|currently|latest|now|today|this year|recent|recently|as of|nowadays|"
    r"at present|incumbent|20(?:2[4-9]|3\d))\b", re.I)
_UA = "OrchestraStudentProject/1.0 (educational; contact via university)"


def _get_json(url: str, timeout: float = 6.0):
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _search_terms(question: str) -> str:
    """'who is the current secretary-general of the UN?' -> 'secretary-general of the UN':
    question words and freshness words only confuse the search engine."""
    q = re.sub(r"[?!.]+$", "", (question or "").strip())
    q = re.sub(r"^\s*(who|what|whats|what's|when|where|which|how many|how much|how)\s+"
               r"(is|are|was|were|does|do|did)?\s*", "", q, flags=re.I)
    q = FRESH_RE.sub(" ", q)
    q = re.sub(r"\b(the|right|tell me|please)\b", " ", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip() or question


def wikipedia_lookup(query: str) -> Optional[Dict]:
    """Best-matching Wikipedia article summary, or None on any failure."""
    try:
        q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": _search_terms(query),
                                    "srlimit": 5, "format": "json"})
        hits = _get_json(f"https://en.wikipedia.org/w/api.php?{q}")["query"]["search"]
        if not hits:
            return None
        # a "List of ..." or disambiguation page rarely names the current holder
        good = [h for h in hits if not h["title"].lower().startswith("list of")
                and "(disambiguation)" not in h["title"].lower()]
        title = (good or hits)[0]["title"]
        # the full lead section (plain text) carries dates/details the 1-2 sentence
        # summary omits; fall back to the summary endpoint if it is unavailable
        q2 = urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1,
                                     "explaintext": 1, "redirects": 1, "titles": title, "format": "json"})
        pages = _get_json(f"https://en.wikipedia.org/w/api.php?{q2}")["query"]["pages"]
        extract = next(iter(pages.values()), {}).get("extract", "").strip()
        if not extract:
            s = _get_json("https://en.wikipedia.org/api/rest_v1/page/summary/"
                          + urllib.parse.quote(title.replace(" ", "_")))
            extract = (s.get("extract") or "").strip()
        if not extract:
            return None
        url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        return {"title": title, "extract": extract[:3500], "url": url}
    except Exception:
        return None


# ---- documents (question answering over uploaded files) ------------------- #
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_EXT = (".txt", ".md", ".csv", ".json", ".pdf", ".docx", ".py", ".html")


def extract_text(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((pg.extract_text() or "") for pg in reader.pages[:200])
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    out, i = [], 0
    while i < len(text):
        piece = text[i:i + size].strip()
        if piece:
            out.append(piece)
        i += size - overlap
    return out


class DocumentStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._mem: List[Dict] = []
        try:
            import chromadb
            self._col = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_or_create_collection(
                name="documents")
        except Exception:
            self._col = None

    def add(self, session: str, filename: str, text: str) -> int:
        chunks = chunk_text(text)[:400]
        if not chunks:
            return 0
        ids = [f"{session}:{filename}:{i}" for i in range(len(chunks))]
        metas = [{"session": session, "file": filename, "chunk": i} for i in range(len(chunks))]
        with self._lock:
            if self._col is not None:
                try:
                    self._col.upsert(ids=ids, documents=chunks, metadatas=metas)
                    return len(chunks)
                except Exception:
                    self._col = None
            self._mem += [{"id": i, "text": c, **m} for i, c, m in zip(ids, chunks, metas)]
        return len(chunks)

    def files(self, session: str) -> List[Dict]:
        with self._lock:
            if self._col is not None:
                try:
                    res = self._col.get(where={"session": session}, include=["metadatas"])
                    metas = res.get("metadatas") or []
                except Exception:
                    metas = []
            else:
                metas = [m for m in self._mem if m["session"] == session]
        counts: Dict[str, int] = {}
        for m in metas:
            counts[m["file"]] = counts.get(m["file"], 0) + 1
        return [{"file": f, "chunks": n} for f, n in sorted(counts.items())]

    def search(self, session: str, query: str, k: int = 4) -> List[Dict]:
        if not session:
            return []
        with self._lock:
            if self._col is not None:
                try:
                    res = self._col.query(query_texts=[query], n_results=k, where={"session": session})
                    docs = (res.get("documents") or [[]])[0]
                    metas = (res.get("metadatas") or [[]])[0]
                    dists = (res.get("distances") or [[]])[0]
                    return [{"file": m["file"], "text": d, "score": round(max(0.0, 1 - float(x) / 2), 3)}
                            for d, m, x in zip(docs, metas, dists)]
                except Exception:
                    return []
            words = set(re.findall(r"[a-z0-9]+", query.lower()))
            scored = []
            for m in self._mem:
                if m["session"] != session:
                    continue
                w = set(re.findall(r"[a-z0-9]+", m["text"].lower()))
                scored.append((len(words & w) / (len(words) or 1), m))
            scored.sort(key=lambda x: -x[0])
            return [{"file": m["file"], "text": m["text"], "score": round(s, 3)} for s, m in scored[:k] if s > 0]

    def clear_all(self) -> None:
        with self._lock:
            if self._col is not None:
                try:
                    ids = self._col.get().get("ids") or []
                    if ids:
                        self._col.delete(ids=ids)
                except Exception:
                    pass
            self._mem = []

    def clear(self, session: str) -> None:
        with self._lock:
            if self._col is not None:
                try:
                    self._col.delete(where={"session": session})
                except Exception:
                    pass
            self._mem = [m for m in self._mem if m["session"] != session]


_DOCS: Optional[DocumentStore] = None


def get_documents() -> DocumentStore:
    global _DOCS
    if _DOCS is None:
        _DOCS = DocumentStore()
    return _DOCS


# ---- time-sensitive questions and live news ------------------------------- #
NEWS_RE = re.compile(
    r"\b(news|headlines?|breaking|happening|trending|live score|score of|scores?|weather|forecast|"
    r"stock price|share price|price of|exchange rate|rate of|results?|tonight|yesterday|this week|"
    r"this month|election|who won|just|updates?)\b", re.I)


def is_time_sensitive(text: str) -> bool:
    """Answers to these change over time, so they must never be remembered or replayed."""
    return bool(FRESH_RE.search(text or "") or NEWS_RE.search(text or ""))


def _news_query(question: str) -> str:
    q = re.sub(r"[?!.]+$", "", (question or "").strip())
    q = re.sub(r"\b(what is|what's|whats|tell me|give me|show me|any|the|please|about|on|of|latest|current|recent|news)\b",
               " ", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip() or "top stories"


def news_search(question: str, limit: int = 6) -> List[Dict]:
    """Fresh headlines from Google News RSS (no key needed). [] on any failure."""
    try:
        import xml.etree.ElementTree as ET
        q = urllib.parse.quote(_news_query(question))
        req = urllib.request.Request(
            f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en", headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=7) as r:
            root = ET.fromstring(r.read())
        out = []
        for it in root.iter("item"):
            out.append({"title": (it.findtext("title") or "").strip(),
                        "source": (it.findtext("source") or "").strip(),
                        "date": (it.findtext("pubDate") or "").strip(),
                        "url": (it.findtext("link") or "").strip()})
            if len(out) >= limit:
                break
        return out
    except Exception:
        return []
