"""Shared setup for the training scripts: run them on the Mac against the local DB (then ship with deploy.sh)."""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "api"))
os.environ.setdefault("LOTWISE_DATABASE_URL", "postgresql:///lotwise")
from lotwise import db  # noqa: E402

MODEL_STORE = APP / "api" / "lotwise" / "model_store"


def open_db():
    db.pool.open()
    return db
