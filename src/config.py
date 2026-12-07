"""Configuration management for the Customer Support RAG system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_COMPLAINT_LENGTH = 4000


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    openai_api_key: str
    openai_base_url: str
    openai_model: str
    embed_model: str
    top_k: int
    confidence_threshold: float
    kb_path: Path

    @property
    def OPENAI_API_KEY(self) -> str:
        """Uppercase alias for openai_api_key."""
        return self.openai_api_key

    @property
    def OPENAI_BASE_URL(self) -> str:
        """Uppercase alias for openai_base_url."""
        return self.openai_base_url

    @property
    def OPENAI_MODEL(self) -> str:
        """Uppercase alias for openai_model."""
        return self.openai_model

    @property
    def EMBED_MODEL(self) -> str:
        """Uppercase alias for embed_model."""
        return self.embed_model

    @property
    def TOP_K(self) -> int:
        """Uppercase alias for top_k."""
        return self.top_k

    @property
    def CONFIDENCE_THRESHOLD(self) -> float:
        """Uppercase alias for confidence_threshold."""
        return self.confidence_threshold

    @property
    def KB_PATH(self) -> Path:
        """Uppercase alias for kb_path."""
        return self.kb_path


def get_settings() -> Settings:
    """Load and return application settings from environment variables."""
    raw_kb_path = os.getenv("KB_PATH", "data/resolved_tickets.csv")
    kb_path = Path(raw_kb_path)
    if not kb_path.is_absolute():
        kb_path = PROJECT_ROOT / kb_path

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        # Fallback English-only model: all-MiniLM-L6-v2
        embed_model=os.getenv(
            "EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
        ),
        top_k=int(os.getenv("TOP_K", "3")),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.35")),
        kb_path=kb_path,
    )


settings = get_settings()
