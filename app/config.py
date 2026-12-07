"""Configuration for the `app` RAG Customer Support Ticket Resolution system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppSettings:
    """Application settings loaded from environment variables."""

    openai_api_key: str
    openai_base_url: str
    openai_model: str
    embed_model: str
    kb_path: Path
    chroma_dir: Path
    chroma_collection: str
    top_k: int
    similarity_threshold: float
    hybrid_alpha: float
    max_complaint_length: int
    api_base_url: str


def get_app_settings() -> AppSettings:
    """Load and return AppSettings from environment variables."""
    raw_kb = os.getenv("KB_PATH", "data/resolved_tickets.csv")
    kb_path = Path(raw_kb)
    if not kb_path.is_absolute():
        kb_path = PROJECT_ROOT / kb_path

    raw_chroma = os.getenv("APP_CHROMA_DIR", "chroma_db_app")
    chroma_dir = Path(raw_chroma)
    if not chroma_dir.is_absolute():
        chroma_dir = PROJECT_ROOT / chroma_dir

    return AppSettings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        embed_model=os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"),
        kb_path=kb_path,
        chroma_dir=chroma_dir,
        chroma_collection=os.getenv("APP_CHROMA_COLLECTION", "support_tickets_app"),
        top_k=int(os.getenv("TOP_K", "4")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.40")),
        hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.70")),
        max_complaint_length=int(os.getenv("MAX_COMPLAINT_LENGTH", "4000")),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
    )
