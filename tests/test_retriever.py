"""Unit tests for idempotent ChromaDB ingestion and TicketRetriever."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from sentence_transformers import SentenceTransformer

from src.config import Settings
from src.ingest import ingest_tickets, load_and_clean_csv
from src.retriever import TicketRetriever, truncate_at_word_boundary


@pytest.fixture(scope="module")
def shared_embedder() -> SentenceTransformer:
    """Load SentenceTransformer once for retriever tests."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def test_idempotent_ingestion_and_cleaning(
    tmp_path: Path, shared_embedder: SentenceTransformer
) -> None:
    """Ingestion handles duplicates/missing rows and is idempotent across re-runs."""
    csv_file = tmp_path / "tickets.csv"
    csv_file.write_text(
        "ticket_id,subject,description,category,priority,resolution,resolved_date\n"
        "T-1,Double charge,Charged twice on card,billing,high,Refunded duplicate charge,2026-01-01\n"
        "T-1,Double charge,Charged twice on card updated,billing,high,Refunded duplicate charge,2026-01-01\n"
        ",Missing ID,Should be skipped,billing,low,Ignored,2026-01-01\n"
        "T-2,OTP missing,Not receiving login OTP,account_access,high,Reset SMS block,2026-01-02\n",
        encoding="utf-8",
    )

    cleaned = load_and_clean_csv(csv_file)
    assert len(cleaned) == 2

    settings = Settings(
        kb_path=str(csv_file),
        chroma_dir=str(tmp_path / "chroma"),
        chroma_collection="test_tickets",
    )
    first = ingest_tickets(settings=settings, embedder=shared_embedder)
    second = ingest_tickets(settings=settings, embedder=shared_embedder)

    assert first["collection_total"] == 2
    assert second["collection_total"] == 2


def test_retriever_threshold_and_category_filter(
    tmp_path: Path, shared_embedder: SentenceTransformer
) -> None:
    """Retriever returns top-k, filters by threshold, and respects category_filter."""
    settings = Settings(
        chroma_dir=str(tmp_path / "chroma_main"),
        chroma_collection="test_main_kb",
    )
    ingest_tickets(settings=settings, embedder=shared_embedder)
    retriever = TicketRetriever(settings=settings, embedder=shared_embedder)

    results = retriever.retrieve(
        "My credit card was charged twice at checkout",
        top_k=4,
        similarity_threshold=0.30,
        category_filter="billing",
    )
    assert len(results) >= 1
    assert all(r.category == "billing" for r in results)
    assert results[0].id == "T-1001"
    assert results[0].score >= 0.30

    oos_results = retriever.retrieve(
        "I want to adopt a golden retriever puppy",
        top_k=4,
        similarity_threshold=0.50,
    )
    assert oos_results == []

    truncated = truncate_at_word_boundary("hello world example snippet", max_length=15)
    assert truncated == "hello world..."


def test_retriever_deduplicates_and_orders_by_score_then_ticket_id() -> None:
    class _Embedder:
        def encode(self, *args: object, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(tolist=lambda: [[0.1, 0.2]])

    class _Collection:
        def count(self) -> int:
            return 4

        def query(self, **kwargs: object) -> dict[str, list[list[object]]]:
            return {
                "ids": [["T-3", "T-2", "T-1", "T-1"]],
                "documents": [["third", "second", "first-low", "first-high"]],
                "metadatas": [
                    [
                        {"resolution": "R3"},
                        {"resolution": "R2"},
                        {"resolution": "R1-low"},
                        {"resolution": "R1-high"},
                    ]
                ],
                "distances": [[0.2, 0.2, 0.3, 0.1]],
            }

    retriever = TicketRetriever(
        settings=Settings(_env_file=None, similarity_threshold=0.0),
        embedder=_Embedder(),  # type: ignore[arg-type]
        collection=_Collection(),
    )

    results = retriever.retrieve("payment issue", top_k=4)

    assert [ticket.id for ticket in results] == ["T-1", "T-2", "T-3"]
    assert [ticket.score for ticket in results] == [0.9, 0.8, 0.8]
    assert results[0].resolution == "R1-high"
