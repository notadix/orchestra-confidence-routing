from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
# ORCHESTRA_DATA_DIR lets tests (or a demo copy) use a separate data folder
DATA_DIR = Path(os.getenv("ORCHESTRA_DATA_DIR") or (PROJECT_ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_env_file() -> None:
    candidates = (PROJECT_ROOT.parent.parent / ".env",
                  PROJECT_ROOT.parent / ".env",
                  PROJECT_ROOT / ".env")
    for candidate in candidates:
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_env_file()

TRUST_DB_PATH = DATA_DIR / "trust_scores.db"
AUDIT_DB_PATH = DATA_DIR / "audit_log.db"
CHROMA_DIR = DATA_DIR / "chroma"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "llama3.2:latest")
LOCAL_MODEL_FALLBACK = os.getenv("LOCAL_MODEL_FALLBACK", "phi3")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

LOCAL_ONLY = os.getenv("LOCAL_ONLY", "0").strip().lower() in ("1", "true", "yes")

ESCALATION_TIERS = [t.strip().lower()
                    for t in os.getenv("ESCALATION_TIERS", "groq").split(",")
                    if t.strip()]


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


LLM_PLANNER = _flag("LLM_PLANNER", "1")
LLM_JUDGE = _flag("LLM_JUDGE", "1")
LLM_PLAN = _flag("LLM_PLAN", "1")          # planner writes task-specific ordered steps
TOOLS_ENABLED = _flag("TOOLS_ENABLED", "1")
MAX_TOOL_STEPS = int(os.getenv("MAX_TOOL_STEPS", "2"))

LOCAL_NUM_PREDICT = int(os.getenv("LOCAL_NUM_PREDICT", "48"))
OPEN_NUM_PREDICT = int(os.getenv("OPEN_NUM_PREDICT", "512"))   # local prose answers
CLOUD_NUM_PREDICT = int(os.getenv("CLOUD_NUM_PREDICT", "1500"))  # cloud prose answers (essays, code)
PLANNER_NUM_PREDICT = int(os.getenv("PLANNER_NUM_PREDICT", "120"))
OPEN_LOCAL_MAX_DIFFICULTY = float(os.getenv("OPEN_LOCAL_MAX_DIFFICULTY", "0.45"))  # above -> cloud
HARD_DIFFICULTY = float(os.getenv("HARD_DIFFICULTY", "0.6"))
MAX_PARALLEL_SUBTASKS = int(os.getenv("MAX_PARALLEL_SUBTASKS", "6"))
CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
CLOUD_BUDGET_USD_PER_DAY = float(os.getenv("CLOUD_BUDGET_USD_PER_DAY", "0"))   # 0 = no cap
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))   # model-calling endpoints, per client

# Adaptive local learning (self-improving cache)
LEARNING_ENABLED = _flag("LEARNING_ENABLED", "1")
MEMORY_TTL_DAYS = float(os.getenv("MEMORY_TTL_DAYS", "30"))   # learned answers older than this are not reused
CACHE_SIM = float(os.getenv("CACHE_SIM", "0.90"))   # >= this -> serve cached answer locally
PRIME_SIM = float(os.getenv("PRIME_SIM", "0.62"))   # >= this -> few-shot prime the local model

PRICE_PER_1M = {
    "local":  {"in": 0.00, "out": 0.00},
    "groq":   {"in": 0.59, "out": 0.79},
}

CONF_WEIGHTS = {
    "consistency": 0.40,
    "verifier":    0.35,
    "trust":       0.25,
}
CONF_THRESHOLD = 0.65
LEARNED_THRESHOLDS = _flag("LEARNED_THRESHOLDS", "1")   # per-task-type gates learned from outcomes
N_CONSISTENCY_SAMPLES = 3
DEFAULT_TRUST = 0.5

RANDOM_SEED = 42
