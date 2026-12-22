"""Settings read from the environment, with local-first defaults."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", ROOT / "data" / "peps"))
REPORTS_DIR = Path(os.environ.get("RAG_REPORTS_DIR", ROOT / "reports"))

DATABASE_URL = os.environ.get(
    "RAG_DATABASE_URL", "postgresql://rag:rag@localhost:55433/rag"
)

EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
EMBED_BATCH = int(os.environ.get("RAG_EMBED_BATCH", "64"))

MAX_CHUNK_CHARS = int(os.environ.get("RAG_MAX_CHUNK_CHARS", "1400"))
RRF_K = 60
DEFAULT_K = 6
REFUSAL_THRESHOLD = float(os.environ.get("RAG_REFUSAL_THRESHOLD", "0.68"))
CLAUDE_MODEL = os.environ.get("RAG_CLAUDE_MODEL", "claude-haiku-4-5-20251001")
