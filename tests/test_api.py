"""Integration tests for the FastAPI endpoints."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import get_settings
from src.data_loader import load_tickets
from src.embedder import Embedder
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore, format_ticket_for_embedding


class _MockOpenAIClient:
    """Mock OpenAI client for API endpoint tests."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "1) Complaint summary: Customer charged twice.\n"
                            "2) Likely category/priority: Billing & Payments / High\n"
                            "3) Recommended resolution steps: Reverse duplicate hold per T-1001.\n"
                            "4) Customer reply draft: We have initiated a refund for the duplicate charge.\n"
                            "5) Confidence: high\n"
                            "6) Sources: T-1001"
                        )
                    )
                )
            ]
        )


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Create a TestClient with an initialized RAGPipeline using a mocked OpenAI client."""
    settings = get_settings()
    tickets = load_tickets(settings.kb_path)
    embedder = Embedder(model_name=settings.embed_model)
    embeddings = embedder.encode(
        [format_ticket_for_embedding(t) for t in tickets], normalize=True
    )
    store = VectorStore()
    store.build(tickets, embeddings)

    app.state.pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=store,
        openai_client=_MockOpenAIClient(),
        model=settings.openai_model,
        top_k=settings.top_k,
        confidence_threshold=settings.confidence_threshold,
    )
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns 200 and status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_kb_stats_endpoint(client: TestClient) -> None:
    """GET /kb/stats returns ticket count and categories."""
    response = client.get("/kb/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["tickets"] >= 20
    assert isinstance(data["categories"], list)
    assert len(data["categories"]) > 0


def test_resolve_endpoint(client: TestClient) -> None:
    """POST /resolve returns 200 with expected response schema keys."""
    response = client.post(
        "/resolve",
        json={"complaint": "My payment was deducted twice and order is not confirmed"},
    )
    assert response.status_code == 200
    data = response.json()
    for key in ("answer", "sources", "confidence", "needs_human_review", "latency_ms"):
        assert key in data
    assert "T-1001" in data["sources"]
    assert data["needs_human_review"] is False


def test_resolve_rejects_too_long_complaint(client: TestClient) -> None:
    """POST /resolve rejects complaints longer than 4000 characters with HTTP 422."""
    response = client.post("/resolve", json={"complaint": "x" * 4001})
    assert response.status_code == 422


def test_retrieve_debug_endpoint(client: TestClient) -> None:
    """POST /retrieve returns raw retrieved tickets with similarity scores."""
    response = client.post(
        "/retrieve",
        json={"complaint": "payment deducted twice", "top_k": 3},
    )
    assert response.status_code == 200
    data = response.json()
    assert "tickets" in data
    assert len(data["tickets"]) == 3
    assert any(t["id"] == "T-1001" for t in data["tickets"])
