import os
import sys
import tempfile
from pathlib import Path

# The test session must never touch the real learned state (history, audit log,
# learned memory, trust, gates) or spend real API calls: point the data folder at
# a throw-away directory and switch every tier to its deterministic mock BEFORE
# the project package is imported.
os.environ["ORCHESTRA_DATA_DIR"] = tempfile.mkdtemp(prefix="orchestra-test-")
os.environ["GROQ_API_KEY"] = ""
os.environ["OLLAMA_HOST"] = "http://127.0.0.1:9"      # nothing listens there -> mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
