"""Unit tests for `app.pipeline.SupportPipeline` with mocked LLM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from sentence_transformers import SentenceTransformer

from app.config import AppSettings
from app.ingest import ingest_kb
from app.pipeline import SupportPipeline
from app.retriever import HybridRetriever


class _MockCompletions:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs.get("messages", [])
        sys_msg = str(messages[0].get("content", "")) if messages else ""
        user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        self.prompts.append(user_msg)
        if "Output valid JSON only" in sys_msg and "Analyze the customer complaint" in user_msg:
            if "puppy" in user_msg.lower():
                content = '{"summary": "Wants to adopt a puppy.", "category": "General", "priority": "Low"}'
            else:
                content = '{"summary": "Duplicate payment deducted.", "category": "Billing", "priority": "High"}'
        elif "Output valid JSON only" in sys_msg:
            if "verify" in user_msg.lower() or "partial" in user_msg.lower():
                content = '{"solution": "1. Check payment gateway [T-1001]. Please verify transaction ID.", "confidence": "medium", "escalate": false}'
            else:
                content = '{"solution": "1. Void duplicate authorization [T-1001].", "confidence": "high", "escalate": false}'
        else:
            content = "1. Void duplicate authorization [T-1001]."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture(scope="module")
def app_pipeline(tmp_path_factory: pytest.TempPathFactory) -> tuple[SupportPipeline, _MockCompletions]:
    chroma_dir = tmp_path_factory.mktemp("app_pipeline_chroma")
    settings = AppSettings(
        openai_api_key="mock-key",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-4o-mini",
        embed_model="all-MiniLM-L6-v2",
        kb_path=Path("data/resolved_tickets.csv").resolve(),
        chroma_dir=chroma_dir,
        chroma_collection="test_app_pipe",
        top_k=4,
        similarity_threshold=0.35,
        hybrid_alpha=0.70,
        max_complaint_length=4000,
        api_base_url="http://127.0.0.1:8000",
    )
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    ingest_kb(settings=settings, embedder=embedder)
    retriever = HybridRetriever(settings=settings, embedder=embedder)
    completions = _MockCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return SupportPipeline(settings=settings, retriever=retriever, llm_client=client), completions


def test_app_pipeline_resolves_and_masks_pii(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """In-scope complaint returns grounded solution and masks PII in prompts."""
    pipeline, completions = app_pipeline
    completions.prompts.clear()

    res = pipeline.resolve("Payment deducted twice, contact rahul@gmail.com or 9876543210")
    assert res.escalate is False
    assert res.analysis.category == "Billing"
    assert "T-1001" in res.suggested_solution
    for p in completions.prompts:
        assert "rahul@gmail.com" not in p
        assert "9876543210" not in p


def test_app_pipeline_escalates_out_of_scope(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """Out-of-scope query triggers escalate=True and low confidence."""
    pipeline, _ = app_pipeline
    res = pipeline.resolve("I want to adopt a golden retriever puppy")
    assert res.escalate is True
    assert res.confidence == "low"
    assert res.retrieved_tickets == []
    assert "escalate to human" in res.suggested_solution.lower()
