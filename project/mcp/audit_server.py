from __future__ import annotations

import json

from .audit_log import AuditLog


def _explain(record: dict) -> str:
    """Plain-English account of one routing decision."""
    if not record:
        return "No routing decision found for that task id."
    b = record.get("confidence_breakdown") or {}
    tier, model = record.get("tier"), record.get("model_used")
    reason = record.get("reason") or ""
    parts = [f"This {record.get('task_type', 'general')} task was answered by {model} on the {tier} tier."]
    if "learned" in str(model):
        parts.append("It matched a question the system had already solved and verified, so the stored "
                     "answer was reused locally at no cost.")
    elif str(model).endswith("-tool"):
        parts.append("A deterministic tool computed the exact answer, so no language model was needed.")
    elif "Cloud-only" in reason:
        parts.append("You forced cloud-only mode, so the local model was skipped.")
    elif "open" in reason.lower():
        parts.append(f"It was an open-ended request; the estimated local fit was {b.get('composite')}, "
                     + ("so it was sent to a stronger cloud model." if record.get("escalated")
                        else "which the local model could handle."))
    elif "consistency" in b:
        gate = record.get("gate")
        parts.append(
            f"The local model was sampled several times: {int(round((b.get('consistency') or 0) * 100))}% of samples "
            f"agreed, the verifier scored {b.get('verifier')}, and learned trust for this task type is "
            f"{b.get('trust')}. Together that is a confidence of {b.get('composite')}"
            + (f" against a gate of {gate}" if gate is not None else "") + ".")
        parts.append("That was high enough to keep the free local answer." if not record.get("escalated")
                     else "That was too low, so the task was escalated to a stronger model.")
    parts.append(f"Logged reason: {reason}")
    return " ".join(parts)


def build_server(audit: AuditLog | None = None):
    from mcp.server.fastmcp import FastMCP

    audit = audit or AuditLog()
    server = FastMCP("routing-audit")

    @server.resource("audit://decisions")
    def all_decisions() -> str:
        return json.dumps(audit.list_all(limit=1000), indent=2)

    @server.resource("audit://decision/{task_id}")
    def one_decision(task_id: str) -> str:
        return json.dumps(audit.get(task_id) or {}, indent=2)

    @server.resource("audit://summary")
    def summary() -> str:
        return json.dumps(audit.summary(), indent=2)

    @server.tool()
    def explain_decision(task_id: str) -> str:
        return _explain(audit.get(task_id))

    # ---- learning state (read-only) ------------------------------------ #
    @server.resource("learning://gates")
    def learned_gates() -> str:
        from ..router.thresholds import get_threshold_learner
        return json.dumps(get_threshold_learner().snapshot(), indent=2)

    @server.resource("learning://trust")
    def learned_trust() -> str:
        from ..router import TrustStore
        return json.dumps(TrustStore().snapshot(), indent=2)

    @server.resource("learning://memory")
    def learned_memory() -> str:
        from ..learning import get_store
        rows = [r for r in get_store().list(limit=200) if not r["seed"]]
        return json.dumps([{k: r[k] for k in ("task_id", "task_type", "prompt", "source_tier")} for r in rows],
                          indent=2)

    @server.resource("study://results")
    def study_results() -> str:
        from .. import config
        p = config.DATA_DIR / "study.json"
        if not p.exists():
            return json.dumps({"error": "no study yet: python -m project.eval.experiments"})
        data = json.loads(p.read_text(encoding="utf-8"))
        data.pop("rows", None)
        return json.dumps(data, indent=2)

    # ---- use the orchestrator itself over MCP --------------------------- #
    @server.tool()
    def ask_orchestra(message: str, mode: str = "auto") -> str:
        """Answer a question through the confidence-gated router. mode: auto |
        local | cloud. Returns the answer plus where it was routed and why."""
        from ..chat import get_engine
        res, subs = {}, []
        for ev in get_engine().stream(message, mode=mode):
            if ev["type"] == "result":
                res = ev
            elif ev["type"] == "subtask_result":
                subs.append({k: ev.get(k) for k in ("prompt", "answer", "tier", "task_id")})
        out = {k: res.get(k) for k in ("task_id", "answer", "tier", "model", "escalated", "reason",
                                        "latency_s", "cost_usd", "learned_hit", "mode")
               if res.get(k) is not None}
        if subs:
            out["parts"] = sorted(subs, key=lambda s: s["task_id"])
        return json.dumps(out, indent=2)

    return server


def _offline_dump() -> None:
    audit = AuditLog()
    print("MCP package not available; printing audit contents directly.\n")
    print("Summary:", json.dumps(audit.summary(), indent=2))
    print("\nDecisions:")
    for rec in audit.list_all(limit=1000):
        print(_explain(rec))


def _prewarm() -> None:
    """Load the engine (numpy / chromadb / model clients) BEFORE serving stdio.
    On Windows, importing a native extension while the transport's reader
    thread sits in a blocking read on the stdin pipe deadlocks, so the first
    ask_orchestra call used to hang forever."""
    try:
        from ..chat import get_engine
        get_engine()
    except Exception as exc:                     # the audit tools still work without it
        import sys
        print(f"engine not pre-loaded ({exc}); ask_orchestra may be unavailable", file=sys.stderr)


if __name__ == "__main__":
    try:
        _prewarm()
        srv = build_server()
        srv.run()
    except Exception as exc:
        print(f"MCP server not started ({exc}).")
        _offline_dump()
