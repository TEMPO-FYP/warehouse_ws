"""
config.py

Central configuration for the mission planner. All constants, API keys,
path resolution, and environment loading live here.
"""

import os
from pathlib import Path
from typing import Optional


def _load_env_file(env_path: str) -> None:
    """
    Loads key=value pairs from a .env file into os.environ.
    """
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# Load .env: resolves directly from workspace/source tree (keeps credentials out of install/)
_PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CANDIDATE_PATHS = [
    os.path.join(os.getcwd(), ".env"),
    os.path.join(os.getcwd(), "src", "llm_planner", ".env"),
    os.path.join(_PACKAGE_ROOT, ".env"),
]
try:
    from ament_index_python.packages import get_package_share_directory
    _share_dir = get_package_share_directory("llm_planner")
    # In standard colcon workspace: install/llm_planner/share/llm_planner -> src/llm_planner/.env
    _CANDIDATE_PATHS.append(os.path.abspath(os.path.join(_share_dir, "../../../../src/llm_planner/.env")))
except Exception:
    pass

for _path in _CANDIDATE_PATHS:
    if os.path.exists(_path):
        _load_env_file(_path)
        break


def get_knowledge_base_dir() -> str:
    """
    Resolves the path to the knowledge_base directory.
    Uses ament_index when running inside ROS 2, falling back to package root for tests.
    """
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("llm_planner"), "knowledge_base")
    except Exception:
        return os.path.join(_PACKAGE_ROOT, "knowledge_base")


# LLM configuration
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# Gemini on Google Cloud Vertex AI (billed to the project, e.g. free-trial credits).
# Uses Application Default Credentials (gcloud auth application-default login),
# not an API key; keep the credentials file out of Git and install/.
VERTEX_PROJECT = os.environ.get("VERTEX_PROJECT")
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global")
VERTEX_MODEL = os.environ.get("VERTEX_MODEL", GEMINI_MODEL)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_BASE_URL = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)


def get_default_model(provider: Optional[str] = None) -> str:
    """Return the configured default model for `provider` (or `LLM_PROVIDER`)."""
    selected = (provider or LLM_PROVIDER or "gemini").strip().lower()
    if selected == "gemini":
        return GEMINI_MODEL
    if selected == "vertex":
        return VERTEX_MODEL
    if selected == "groq":
        return GROQ_MODEL
    if selected == "openrouter":
        return OPENROUTER_MODEL
    return GEMINI_MODEL


DEFAULT_MODEL = get_default_model()

# Retry configuration
MAX_RETRIES = 3

# Few-shot retrieval configuration
FEW_SHOT_K = 4
