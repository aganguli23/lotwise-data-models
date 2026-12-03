"""Settings. Env load order follows WebAppDev's API keys protocol: master WebAppDev/.env first,
then the app overlay (api/.env locally, /opt/lotwise/.env on the e2-micro); the overlay wins."""
import os
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1]          # repo root
API_DIR = APP_DIR / "api"


def _workspace_root() -> Path | None:
    for p in [APP_DIR, *APP_DIR.parents]:
        if (p / ".env").exists():
            return p
    return None


_root = _workspace_root()
if _root:
    load_dotenv(_root / ".env")                       # master
load_dotenv(API_DIR / ".env", override=True)            # local overlay
load_dotenv("/opt/lotwise/.env", override=True)         # e2-micro overlay (only exists there)

DATABASE_URL = os.environ.get("LOTWISE_DATABASE_URL", "postgresql:///lotwise")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
SOCRATA_APP_TOKEN = os.environ.get("SOCRATA_APP_TOKEN", "")
INTAKE_MODEL = os.environ.get("LOTWISE_INTAKE_MODEL", "claude-sonnet-5-5")
STT_MODEL = os.environ.get("LOTWISE_STT_MODEL", "gpt-4o-mini-transcribe")
TTS_MODEL = os.environ.get("LOTWISE_TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.environ.get("LOTWISE_TTS_VOICE", "alloy")
COOKIE_SECURE = os.environ.get("LOTWISE_COOKIE_SECURE", "0") == "1"
BASE_PATH = os.environ.get("LOTWISE_BASE_PATH", "/lotwise")
COOKIE_PATH = os.environ.get("LOTWISE_COOKIE_PATH", BASE_PATH or "/")
TC_VERSION = "2026-11-draft1"
APP_STAGE = os.environ.get("LOTWISE_STAGE", "final_simple")

# Temporarily off: no sign-in for sellers (each browser gets a guest account) and no AI chat (straight to the form).
# The sign-in code stays in place; set LOTWISE_LOGIN_REQUIRED=1 to turn it back on.
LOGIN_REQUIRED = os.environ.get("LOTWISE_LOGIN_REQUIRED", "0") == "1"
AI_CHAT = False   # final_simple is the core service: no AI chat or voice
