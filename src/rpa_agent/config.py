"""Settings, read from environment variables (and a .env file in the project root)."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


AGENT_VERSION = "rpa-support-poc-0.2"

# ---- Data ----
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RUNBOOK_DIR = Path(os.getenv("RUNBOOK_DIR", DATA_DIR / "runbooks"))
AUDIT_LOG = Path(os.getenv("AUDIT_LOG", DATA_DIR / "audit_log.csv"))
LESSONS_FILE = Path(os.getenv("LESSONS_FILE", DATA_DIR / "reflexion_lessons.json"))
LOG_FILE = Path(os.getenv("LOG_FILE", DATA_DIR / "support_agent.log"))

# Change the right-hand names if your audit log CSV uses different column names
COLUMN_MAP = {
    "bot_name": "bot_name",
    "start_time": "start_time",
    "status": "status",
    "error_message": "error_message",
    "run_id": "run_id",
}
RUNS_TO_CHECK = 10

# ---- Guardrails: the scope check (one model call) runs before the planner.
#      The deterministic request policy always runs. ----
USE_GUARDRAILS = _flag("USE_GUARDRAILS", True)

# ---- Planner (plan-and-execute). Off = the agent follows the fixed checklist only ----
USE_PLANNER = _flag("USE_PLANNER", True)

# ---- Safety limit: tool rounds per question (one tool call per round) ----
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "5"))

# ---- Models ----
USE_OPENAI = _flag("USE_OPENAI")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-sol")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "ollama").lower()   # ollama | openai
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

# ---- LangSmith tracing: on only when a key is set and tracing is requested ----
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rpa-support-agent")
TRACING_ENABLED = bool(os.getenv("LANGSMITH_API_KEY")) and _flag("LANGSMITH_TRACING")
os.environ["LANGSMITH_TRACING"] = "true" if TRACING_ENABLED else "false"


def model_label() -> str:
    return f"OpenAI {OPENAI_MODEL}" if USE_OPENAI else f"Ollama {OLLAMA_MODEL}"
