"""Unit tests for `app.ingest` and `app.retriever.HybridRetriever`."""

from __future__ import annotations

from pathlib import Path

import pytest
from sentence_transformers import SentenceTransformer

from app.config import AppSettings
from app.ingest import ingest_kb
from app.retriever import HybridRetriever


@pytest.fixture(scope="module")
def shared_embedder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def test_idempotent_ingest_and_hybrid_retrieval(
    tmp_path: Path, shared_embedder: SentenceTransformer
) -> None:
    """Ingest is idempotent and hybrid BM25+dense ranks relevant tickets above threshold."""
    settings = AppSettings(
        openai_api_key="test",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-4o-mini",
        embed_model="all-MiniLM-L6-v2",
        kb_path=Path("data/resolved_tickets.csv").resolve(),
        chroma_dir=tmp_path / "chroma",
        chroma_collection="test_app_kb",
        top_k=4,
        similarity_threshold=0.35,
        hybrid_alpha=0.70,
        max_complaint_length=4000,
        api_base_url="http://127.0.0.1:8000",
    )
    first = ingest_kb(settings=settings, embedder=shared_embedder)
    second = ingest_kb(settings=settings, embedder=shared_embedder)
    assert first["collection_total"] >= 50
    assert second["collection_total"] == first["collection_total"]

    retriever = HybridRetriever(settings=settings, embedder=shared_embedder)
    hits = retriever.retrieve("My payment was deducted twice for the same order")
    assert len(hits) >= 1
    assert hits[0].id == "T-1001"
    assert hits[0].bm25_score > 0.0

    oos = retriever.retrieve("I want to adopt a golden retriever puppy")
    assert oos == []
