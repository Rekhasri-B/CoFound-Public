import os
from pathlib import Path
from dotenv import load_dotenv

# Main backend directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from backend/.env
load_dotenv(BASE_DIR / ".env")

# Data and database paths
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "cofound.db"

# Logs
LOG_PATH = BASE_DIR / "logs" / "llm_calls.jsonl"

# Local Ollama configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5:0.5b")

# Seconds to wait for ONE model answer. Raise it in .env (for example
# OLLAMA_TIMEOUT=900) if a bigger model times out on your CPU.
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))

# Context window sent to Ollama. Set it explicitly so long prompts are not
# silently cut off. 4096 is safe on 8GB RAM for a 1-4B model.
NUM_CTX = int(os.getenv("NUM_CTX", "4096"))

# Optional: force the model's output to match a JSON schema (Ollama
# "structured outputs", needs a recent Ollama). Off by default; try it and
# compare with scripts/evaluate_agents.py. Never used with qwen3.
USE_JSON_SCHEMA = os.getenv("USE_JSON_SCHEMA", "0").strip().lower() in {"1", "true", "yes"}

# Ensure required directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


# Passages farther than this from a claim are ignored by the verifier.
# Leave unset until you have looked at real distances (run
# scripts/run_verification.py, which prints them), then set it in .env.
_max_distance = os.getenv("EVIDENCE_MAX_DISTANCE")
EVIDENCE_MAX_DISTANCE = float(_max_distance) if _max_distance else None

# How many passages the verifier reads per claim, and how many extra
# candidates to pull from ChromaDB before front-matter pages are removed.
EVIDENCE_TOP_K = int(os.getenv("EVIDENCE_TOP_K", "3"))
EVIDENCE_POOL_FACTOR = int(os.getenv("EVIDENCE_POOL_FACTOR", "4"))

