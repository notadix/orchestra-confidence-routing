from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from . import config
from . import orchestrator
from .chat import get_engine
from .history import get_history
from .graph import Pipeline
from .mcp import AuditLog
from .mcp.audit_server import _explain
from .status import gather_status

app = FastAPI(title="Confidence-Calibrated Adaptive Orchestration API",
              version="1.0.0")
# Only the dev front-end may call the API cross-origin (the UI normally goes
# through the Vite / nginx proxy, which is same-origin). A wildcard here would
# let any website the user visits read their chat history from localhost.
app.add_middleware(
    CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

# Simple per-client sliding-window limiter for the endpoints that spend model
# calls (a runaway script can otherwise burn the free cloud quota).
_RATE_LIMIT = int(getattr(config, "RATE_LIMIT_PER_MIN", 30))
_LIMITED = ("/chat/stream", "/compare", "/upload", "/run", "/decompose")
_hits: "defaultdict[str, deque]" = defaultdict(deque)


@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    if request.url.path.startswith(_LIMITED) and _RATE_LIMIT > 0:
        key = f"{request.client.host if request.client else 'anon'}"
        now = time.monotonic()
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= _RATE_LIMIT:
            return JSONResponse({"detail": f"rate limit: max {_RATE_LIMIT} requests per minute"},
                                status_code=429)
        q.append(now)
    return await call_next(request)

_audit = AuditLog()
_pipeline: Optional[Pipeline] = None


def _clamp(limit: int, hi: int = 1000) -> int:
    return max(1, min(int(limit), hi))


def _get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        memory = None
        try:
            from .memory import ChromaStore
            memory = ChromaStore()
        except Exception:
            memory = None
        _pipeline = Pipeline(audit=_audit, memory=memory)
    return _pipeline


class TaskIn(BaseModel):
    prompt: str
    id: Optional[str] = None
    task_type: Optional[str] = None
    domain: Optional[str] = None
    expected: Optional[str] = None
    constraints: List[str] = []


_counter = {"n": 0}


def _to_task(t: TaskIn) -> dict:
    _counter["n"] += 1
    task = {
        "id": t.id or f"api-{_counter['n']}",
        "prompt": t.prompt,
        "constraints": t.constraints,
    }
    if t.task_type:
        task["task_type"] = t.task_type
    if t.domain:
        task["domain"] = t.domain
    if t.expected:
        task["expected"] = t.expected
    return task


def _result(task: dict, state: dict) -> dict:
    d = state.get("decision", {}) or {}
    return {
        "task_id": task["id"],
        "final_answer": state.get("final_answer"),
        "escalated": state.get("escalated"),
        "verified": state.get("verified"),
        "tier": d.get("tier"),
        "model_used": d.get("model_used"),
        "confidence": d.get("confidence_composite"),
        "confidence_breakdown": d.get("confidence_breakdown"),
        "reason": d.get("reason"),
        "handoff_log": state.get("handoff_log"),
        "decision": d,
    }


@app.on_event("startup")
def _warmup():
    import threading

    def go():
        try:
            eng = get_engine()               # seeds memory + warms ChromaDB
            eng.store.nearest("warmup query")  # loads embedding model
            eng.local.generate("hi", temperature=0.0, n=1)  # warms ollama
        except Exception:
            pass

    threading.Thread(target=go, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    return gather_status()


@app.post("/run")
def run(task_in: TaskIn):
    if not task_in.prompt.strip():
        raise HTTPException(status_code=400, detail="empty prompt")
    task = _to_task(task_in)
    state = _get_pipeline().run(task)
    return _result(task, state)


@app.get("/decisions")
def decisions(limit: int = 100):
    return _audit.list_all(limit=_clamp(limit))


@app.get("/decision/{task_id}")
def decision(task_id: str):
    rec = _audit.get(task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no decision for that task id")
    return rec


@app.get("/summary")
def summary():
    return _audit.summary()


@app.get("/explain/{task_id}")
def explain(task_id: str):
    rec = _audit.get(task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no decision for that task id")
    return {"explanation": _explain(rec), "record": rec}


@app.get("/trust")
def trust():
    return _get_pipeline().trust.snapshot()


class DecomposeIn(BaseModel):
    prompt: str


@app.post("/decompose")
def decompose(body: DecomposeIn):
    if not body.prompt.strip():
        raise HTTPException(status_code=400, detail="empty prompt")
    return orchestrator.run(body.prompt)


class ChatIn(BaseModel):
    message: str


@app.get("/chat/stream")
async def chat_stream(message: str, session: Optional[str] = None, mode: str = "auto",
                      fresh: bool = False):
    import asyncio
    import threading
    import uuid

    message = (message or "").strip()[:8000]
    if not message:
        raise HTTPException(status_code=400, detail="empty message")
    engine = get_engine()
    queue: "asyncio.Queue" = asyncio.Queue()
    loop = asyncio.get_running_loop()
    history = get_history()
    context = history.context(session) if session else []

    cancelled = threading.Event()

    def worker():
        collected = []
        turn_id = None
        stream = engine.stream(message, context=context, session=session, mode=mode, fresh=fresh)
        try:
            for ev in stream:
                if cancelled.is_set():        # user pressed stop / closed the tab
                    collected.append({"type": "failure", "message": "stopped by the user"})
                    break
                if ev.get("type") not in ("delta", "delta_reset"):   # the result event holds the full text
                    collected.append(ev)
                if ev.get("task_id") and turn_id is None:
                    turn_id = ev["task_id"]
                loop.call_soon_threadsafe(queue.put_nowait, ev)
        except Exception as exc:
            # "failure", not "error": EventSource reserves 'error' for connection errors
            ev = {"type": "failure", "message": f"{type(exc).__name__}: {exc}"}
            collected.append(ev)
            loop.call_soon_threadsafe(queue.put_nowait, ev)
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "done"})
        finally:
            stream.close()                    # stops the model at its next token
            try:
                history.save(turn_id or f"turn-{uuid.uuid4().hex[:12]}", message, collected, session)
            except Exception:
                pass
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield {"event": ev["type"], "data": json.dumps(ev)}
        finally:
            cancelled.set()                   # client disconnected (or finished)

    return EventSourceResponse(gen())


class FeedbackIn(BaseModel):
    task_id: str
    positive: bool


@app.post("/feedback")
def feedback(body: FeedbackIn):
    return get_engine().feedback(body.task_id, body.positive)


@app.get("/metrics")
def metrics():
    return get_engine().metrics_snapshot()


@app.get("/history")
def history(limit: int = 100):
    return get_history().list(limit=_clamp(limit))


@app.get("/sessions")
def sessions(limit: int = 100):
    return get_history().sessions(limit=_clamp(limit))


@app.get("/sessions/{session}")
def session_turns(session: str):
    turns = get_history().session_turns(session)
    if not turns:
        raise HTTPException(status_code=404, detail="no such conversation")
    return turns


@app.delete("/sessions/{session}")
def delete_session(session: str):
    return {"deleted": get_history().delete_session(session)}


@app.get("/history/{turn_id}")
def history_one(turn_id: str):
    rec = get_history().get(turn_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no such turn")
    return rec


@app.get("/eval/latest")
def eval_latest():
    p = Path(config.DATA_DIR) / "last_eval.json"
    if not p.exists():
        raise HTTPException(status_code=404,
                            detail="no eval yet; run: python -m project.eval.run_eval")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/run/stream")
def run_stream(prompt: str, expected: Optional[str] = None):
    task_in = TaskIn(prompt=prompt, expected=expected)
    task = _to_task(task_in)

    def event_gen():
        state = _get_pipeline().run(task)
        for step in state.get("handoff_log", []):
            yield {"event": "handoff", "data": step}
        yield {"event": "result", "data": json.dumps(_result(task, state))}

    return EventSourceResponse(event_gen())


# ---- side-by-side comparison -------------------------------------------------
@app.get("/compare")
def compare(message: str):
    message = (message or "").strip()[:4000]
    if not message:
        raise HTTPException(status_code=400, detail="empty message")
    return get_engine().compare(message)


# ---- documents: upload, list, clear (question answering over your files) ----
@app.post("/upload")
async def upload(file: UploadFile = File(...), session: str = Form(...)):
    from .tools.assist import ALLOWED_EXT, MAX_UPLOAD_BYTES, extract_text, get_documents
    name = Path(file.filename or "upload.txt").name[:120]          # never trust client paths
    if not name.lower().endswith(ALLOWED_EXT):
        raise HTTPException(status_code=415, detail=f"unsupported file type; allowed: {', '.join(ALLOWED_EXT)}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large (max 5 MB)")
    try:
        text = extract_text(name, data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"could not read that file: {exc}")
    if not text.strip():
        raise HTTPException(status_code=422, detail="no readable text found in that file")
    chunks = get_documents().add(session[:80], name, text)
    return {"file": name, "chunks": chunks, "characters": len(text)}


@app.get("/documents")
def documents(session: str):
    from .tools.assist import get_documents
    return get_documents().files(session)


@app.delete("/documents")
def clear_documents(session: str):
    from .tools.assist import get_documents
    get_documents().clear(session)
    return {"cleared": True}


# ---- learning / research views ---------------------------------------------
@app.get("/thresholds")
def thresholds():
    from .router.thresholds import get_threshold_learner
    return get_threshold_learner().snapshot()


@app.get("/study")
def study():
    p = Path(config.DATA_DIR) / "study.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="no study yet; run: python -m project.eval.experiments")
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("rows", None)
    return data


# ---- learned memory browser + demo data management -----------------------------
@app.get("/memory")
def memory(q: str = "", limit: int = 200):
    from .learning import get_store
    return get_store().list(limit=_clamp(limit), query=q)


@app.delete("/memory/{task_id}")
def forget(task_id: str):
    from .learning import get_store
    if not get_store().remove(task_id):
        raise HTTPException(status_code=404, detail="no learned answer with that id")
    return {"forgot": task_id}


class ResetIn(BaseModel):
    scope: str = "history"


@app.post("/admin/backup")
def admin_backup():
    from .admin import backup
    return {"backup": backup()}


@app.post("/admin/reset")
def admin_reset(body: ResetIn):
    from .admin import reset
    try:
        report = reset(body.scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if body.scope == "all":
        eng = get_engine()
        with eng._metrics_lock:
            for k in eng.metrics:
                eng.metrics[k] = 0.0
        eng._cls_cache.clear()
    return report
