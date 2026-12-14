from __future__ import annotations

import json

from .audit_log import AuditLog
from .audit_server import _explain


def _ensure_data() -> AuditLog:
    audit = AuditLog()
    if audit.summary().get("total_decisions", 0) > 0:
        return audit
    from ..graph import Pipeline
    from ..eval.run_eval import load_tasks
    pipe = Pipeline(audit=audit)
    for task in load_tasks(limit=5):
        pipe.run(task)
    return audit


def main() -> None:
    audit = _ensure_data()
    print("Routing audit summary:")
    print(json.dumps(audit.summary(), indent=2))
    print("\nPer-decision explanations:")
    for rec in audit.list_all(limit=20):
        print("-", _explain(rec))


if __name__ == "__main__":
    main()
