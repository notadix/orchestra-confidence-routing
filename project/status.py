from __future__ import annotations

import json

from . import config
from .llm.providers import OllamaProvider, GroqProvider


def _importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def gather_status() -> dict:
    local = OllamaProvider()
    groq = GroqProvider()

    tiers = {
        "local": {
            "backend": "ollama" if local._available else "mock",
            "model": local.model,
            "real": bool(local._available),
        },
        "groq": {
            "backend": "groq" if groq._client is not None else "mock",
            "model": groq.model,
            "real": groq._client is not None,
        },
    }
    for name, t in tiers.items():
        # a tier can have a key yet be switched off (ESCALATION_TIERS / LOCAL_ONLY)
        t["enabled"] = name == "local" or (not config.LOCAL_ONLY and name in config.ESCALATION_TIERS)
    features = {
        "langgraph": _importable("langgraph"),
        "mcp": _importable("mcp.server.fastmcp"),
        "chromadb": _importable("chromadb"),
    }
    settings = {
        "local_only": config.LOCAL_ONLY,
        "escalation_tiers": config.ESCALATION_TIERS,
        "conf_threshold": config.CONF_THRESHOLD,
        "conf_weights": config.CONF_WEIGHTS,
        "tools_enabled": config.TOOLS_ENABLED,
        "llm_planner": config.LLM_PLANNER,
        "llm_judge": config.LLM_JUDGE,
    }
    return {"tiers": tiers, "features": features, "settings": settings}


def main() -> None:
    s = gather_status()
    print("Model tiers:")
    for name, t in s["tiers"].items():
        mark = "real" if t["real"] else "mock"
        print(f"  {name:8} {mark:5} {t['model']}")
    print("\nFeatures:")
    for name, present in s["features"].items():
        print(f"  {name:12} {'yes' if present else 'no'}")
    print("\nSettings:")
    print(json.dumps(s["settings"], indent=2))


if __name__ == "__main__":
    main()
