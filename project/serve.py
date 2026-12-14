from __future__ import annotations

import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .graph import Pipeline
from .mcp import AuditLog

_PIPELINE = Pipeline()
_AUDIT = AuditLog()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            task = json.loads(raw)
        except Exception:
            return self._send(400, {"error": "invalid JSON"})

        if self.path == "/run":
            task.setdefault("id", f"adhoc-{uuid.uuid4().hex[:10]}")   # unique: ids key the audit log
            task.setdefault("task_type", task.get("task_type", "general"))
            state = _PIPELINE.run(task)
            return self._send(200, {
                "task_id": task["id"],
                "final_answer": state.get("final_answer"),
                "escalated": state.get("escalated"),
                "verified": state.get("verified"),
                "decision": state.get("decision"),
                "handoff_log": state.get("handoff_log"),
            })
        return self._send(404, {"error": "unknown path"})

    def do_GET(self):
        if self.path == "/audit/summary":
            return self._send(200, _AUDIT.summary())
        if self.path.startswith("/audit/decision/"):
            tid = self.path.rsplit("/", 1)[-1]
            return self._send(200, _AUDIT.get(tid) or {})
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        return self._send(404, {"error": "unknown path"})

    def log_message(self, *args):
        pass


def main(host: str = "0.0.0.0", port: int = 8000):
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"Pipeline endpoint on http://localhost:{port}/run  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
