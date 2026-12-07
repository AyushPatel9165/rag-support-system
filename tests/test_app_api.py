"""Integration tests for `app.main` FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sentence_transformers import SentenceTransformer

from app.config import AppSettings
from app.ingest import ingest_kb
from app.main import app
from app.pipeline import SupportPipeline
from app.retriever import HybridRetriever


class _MockCompletions:
    def create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs.get("messages", [])
        sys_msg = str(messages[0].get("content", "")) if messages else ""
        content = (
            '{"summary": "Payment deducted twice.", "category": "Billing", "priority": "High"}'
            if "Output valid JSON only" in sys_msg
            else "1. Void duplicate authorization [T-1001]."
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture(scope="module")
def app_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    chroma_dir = tmp_path_factory.mktemp("app_api_chroma")
    kb_copy = tmp_path_factory.mktemp("app_api_kb") / "resolved_tickets.csv"
    kb_copy.write_text(
        Path("data/resolved_tickets.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    settings = AppSettings(
        openai_api_key="mock-key",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-4o-mini",
        embed_model="all-MiniLM-L6-v2",
        kb_path=kb_copy,
        chroma_dir=chroma_dir,
        chroma_collection="test_app_api",
        top_k=4,
        similarity_threshold=0.35,
        hybrid_alpha=0.70,
        max_complaint_length=4000,
        api_base_url="http://127.0.0.1:8000",
    )
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    ingest_kb(settings=settings, embedder=embedder)
    retriever = HybridRetriever(settings=settings, embedder=embedder)
    client_mock = SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions()))

    app.state.settings = settings
    app.state.pipeline = SupportPipeline(
        settings=settings, retriever=retriever, llm_client=client_mock
    )
    with TestClient(app) as client:
        yield client


def test_app_health_and_resolve(app_client: TestClient) -> None:
    """GET /health, POST /resolve, and 422 validation work as expected."""
    health = app_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["tickets_indexed"] >= 50

    resolve = app_client.post(
        "/resolve", json={"complaint": "My payment was deducted twice at checkout"}
    )
    assert resolve.status_code == 200
    body = resolve.json()
    assert body["escalate"] is False
    assert body["analysis"]["category"] == "Billing"
    assert "T-1001" in body["suggested_solution"]

    invalid = app_client.post("/resolve", json={"complaint": ""})
    assert invalid.status_code == 422


def test_create_ticket_endpoint(app_client: TestClient) -> None:
    """POST /tickets validates input, rejects duplicates (409), and indexes new tickets."""
    created = app_client.post(
        "/tickets",
        json={
            "ticket_id": "T-9999",
            "complaint": "Unable to export monthly billing statement CSV.",
            "resolution": "Enabled CSV export permission on the customer billing role.",
            "category": "Billing",
            "product": "Web Portal",
            "priority": "Low",
        },
    )
    assert created.status_code == 201
    assert created.json()["ticket_id"] == "T-9999"
    assert created.json()["collection_total"] >= 56

    dup = app_client.post(
        "/tickets",
        json={
            "ticket_id": "T-9999",
            "complaint": "Duplicate ticket ID test.",
            "resolution": "Should be rejected.",
        },
    )
    assert dup.status_code == 409

    bad = app_client.post("/tickets", json={"ticket_id": "", "complaint": "x", "resolution": "y"})
    assert bad.status_code == 422
