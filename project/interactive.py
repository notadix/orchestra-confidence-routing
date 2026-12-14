from __future__ import annotations

from .graph import Pipeline

BANNER = """Confidence-Calibrated Adaptive Orchestration - interactive mode

Type a business-workflow task and press Enter.
You can add an expected answer and constraints when prompted.
Commands: :help  :audit  :trust  :quit
"""

HELP = """:help    show this help
:audit   show the aggregate audit summary so far
:trust   show the learned per-task-type trust table
:quit    exit (also Ctrl+C)
"""


def _show_decision(state: dict) -> None:
    d = state.get("decision", {}) or {}
    b = d.get("confidence_breakdown", {}) or {}
    print()
    print(f"Final answer : {state.get('final_answer')}")
    print(f"Tier used    : {d.get('tier')}  ({d.get('model_used')})")
    print(f"Escalated    : {'yes' if state.get('escalated') else 'no'}")
    print(f"Confidence   : {d.get('confidence_composite')}  "
          f"(consistency={b.get('consistency')}, verifier={b.get('verifier')}, "
          f"trust={b.get('trust')})")
    print(f"Verified     : {state.get('verified')}")
    print(f"Reason       : {d.get('reason')}")
    print(f"Handoffs     : {' | '.join(state.get('handoff_log', []))}")
    print()


def main() -> None:
    pipeline = Pipeline()
    print(BANNER)
    counter = 0
    while True:
        try:
            prompt = input("task> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return

        if not prompt:
            continue
        if prompt in (":q", ":quit", ":exit"):
            print("bye.")
            return
        if prompt == ":help":
            print(HELP)
            continue
        if prompt == ":audit":
            print("audit summary:", pipeline.audit.summary())
            continue
        if prompt == ":trust":
            print("trust table:", pipeline.trust.snapshot())
            continue

        expected = input("expected answer (blank to skip)> ").strip()
        raw_constraints = input("constraints, comma-separated (blank to skip)> ").strip()
        constraints = [c.strip() for c in raw_constraints.split(",") if c.strip()]

        counter += 1
        task = {
            "id": f"live-{counter}",
            "prompt": prompt,
            "constraints": constraints,
        }
        if expected:
            task["expected"] = expected

        state = pipeline.run(task)
        _show_decision(state)


if __name__ == "__main__":
    main()
