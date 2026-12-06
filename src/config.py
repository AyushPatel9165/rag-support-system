"""Configuration settings for the RAG Customer Support Ticket Resolution System."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openai"] = Field(default="gemini")

    gemini_api_key: str = Field(default="")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_model: str = Field(default="gpt-4o-mini")

    embed_model: str = Field(default="all-MiniLM-L6-v2")
    chroma_dir: str = Field(default="chroma_db")
    chroma_collection: str = Field(default="resolved_tickets")
    kb_path: str = Field(default="data/resolved_tickets.csv")

    top_k: int = Field(default=4, ge=1, le=20)
    similarity_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    retrieval_query_mode: Literal["raw", "summary", "hybrid"] = Field(default="summary")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    seed: int = Field(default=42)

    api_base_url: str = Field(default="http://127.0.0.1:8000")

    @property
    def resolved_kb_path(self) -> Path:
        """Return absolute path to the knowledge base CSV."""
        path = Path(self.kb_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def resolved_chroma_dir(self) -> Path:
        """Return absolute path to the persistent ChromaDB directory."""
        path = Path(self.chroma_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def get_llm_credentials(self) -> tuple[str, str, str]:
        """Return (api_key, base_url, model) for the configured LLM provider."""
        if self.llm_provider == "openai":
            return (
                self.openai_api_key,
                self.openai_base_url,
                self.openai_model,
            )
        return (
            self.gemini_api_key,
            self.gemini_base_url,
            self.gemini_model,
        )


def get_settings() -> Settings:
    """Create and return a fresh Settings instance."""
    return Settings()
