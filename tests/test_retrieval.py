"""Tests for knowledge base loading and FAISS vector retrieval."""

from __future__ import annotations

import pytest

from src.config import get_settings
from src.data_loader import load_tickets
from src.embedder import Embedder
from src.vector_store import VectorStore, format_ticket_for_embedding


@pytest.fixture(scope="module")
def retrieval_store() -> tuple[Embedder, VectorStore]:
    """Build an Embedder and VectorStore from the sample knowledge base."""
    settings = get_settings()
    tickets = load_tickets(settings.kb_path)
    embedder = Embedder(model_name=settings.embed_model)
    texts = [format_ticket_for_embedding(t) for t in tickets]
    embeddings = embedder.encode(texts, normalize=True)

    store = VectorStore()
    store.build(tickets, embeddings)
    return embedder, store


def test_retrieval_duplicate_payment_top3(
    retrieval_store: tuple[Embedder, VectorStore],
) -> None:
    """Query 'payment deducted twice' should retrieve T-1001 in the top-3 results."""
    embedder, store = retrieval_store
    query_vec = embedder.encode_query("payment deducted twice", normalize=True)
    results = store.search(query_vec, top_k=3)

    assert len(results) == 3
    retrieved_ids = [item.id for item in results]
    assert "T-1001" in retrieved_ids
    assert results[0].score >= results[1].score >= results[2].score


def test_kb_has_at_least_20_tickets(
    retrieval_store: tuple[Embedder, VectorStore],
) -> None:
    """Sample knowledge base should contain at least 20 resolved tickets."""
    _, store = retrieval_store
    assert store.size >= 20
    assert len(store.categories) >= 5


def test_hinglish_retrieval(
    retrieval_store: tuple[Embedder, VectorStore],
) -> None:
    """Hinglish duplicate-payment query retrieves T-1001 in top-3 above threshold."""
    embedder, store = retrieval_store
    settings = get_settings()
    query_vec = embedder.encode_query("Mera payment do baar cut ho gaya", normalize=True)
    results = store.search(query_vec, top_k=3)

    assert len(results) == 3
    retrieved_ids = [item.id for item in results]
    assert "T-1001" in retrieved_ids
    assert results[0].score > settings.confidence_threshold
