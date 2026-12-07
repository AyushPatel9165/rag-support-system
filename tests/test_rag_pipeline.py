"""Tests for the RAG pipeline and guardrails."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import get_settings
from src.data_loader import load_tickets
from src.embedder import Embedder
from src.guardrails import redact_pii, validate_complaint_length
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore, format_ticket_for_embedding


class _MockCompletions:
    """Mock OpenAI chat.completions interface."""

    def __init__(self, response_text: str) -> None:
        self._response_text = response_text
        self.last_kwargs: dict[str, object] = {}

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._response_text)
                )
            ]
        )


class _MockOpenAIClient:
    """Minimal mock for OpenAI SDK client."""

    def __init__(self, response_text: str) -> None:
        self.chat = SimpleNamespace(completions=_MockCompletions(response_text))


@pytest.fixture(scope="module")
def shared_index() -> tuple[Embedder, VectorStore]:
    """Build a shared Embedder and VectorStore for pipeline tests."""
    settings = get_settings()
    tickets = load_tickets(settings.kb_path)
    embedder = Embedder(model_name=settings.embed_model)
    embeddings = embedder.encode(
        [format_ticket_for_embedding(t) for t in tickets], normalize=True
    )
    store = VectorStore()
    store.build(tickets, embeddings)
    return embedder, store


def test_rag_pipeline_output_format(
    shared_index: tuple[Embedder, VectorStore],
) -> None:
    """Mocked OpenAI call should return all 6 required sections and cite retrieved IDs."""
    embedder, store = shared_index
    mock_answer = (
        "1) Complaint summary: Customer reports duplicate payment deduction.\n"
        "2) Likely category/priority: Billing & Payments / High\n"
        "3) Recommended resolution steps: Verify duplicate debit in payment gateway logs "
        "and cancel the pending duplicate authorization.\n"
        "4) Customer reply draft: We checked your payment logs and initiated a reversal "
        "for the duplicate charge.\n"
        "5) Confidence: high\n"
        "6) Sources: T-1001, T-1002"
    )
    mock_client = _MockOpenAIClient(mock_answer)
    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=store,
        openai_client=mock_client,
        model="gpt-4o-mini",
        top_k=3,
        confidence_threshold=0.45,
    )

    result = pipeline.resolve("My payment was deducted twice for the same order")

    assert result.needs_human_review is False
    assert result.confidence == "high"
    assert "T-1001" in result.sources
    for section in (
        "1) Complaint summary:",
        "2) Likely category/priority:",
        "3) Recommended resolution steps:",
        "4) Customer reply draft:",
        "5) Confidence:",
        "6) Sources:",
    ):
        assert section in result.answer
    assert mock_client.chat.completions.last_kwargs["temperature"] == 0.2


def test_guardrails_low_score_triggers_human_review(
    shared_index: tuple[Embedder, VectorStore],
) -> None:
    """An out-of-domain query should fall below threshold and trigger human review."""
    embedder, store = shared_index
    mock_client = _MockOpenAIClient("Should not be called")
    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=store,
        openai_client=mock_client,
        model="gpt-4o-mini",
        top_k=3,
        confidence_threshold=0.45,
    )

    result = pipeline.resolve("I want to buy a new car")

    assert result.needs_human_review is True
    assert result.confidence == "low"
    assert "escalate to human agent" in result.answer.lower()
    assert len(result.sources) == 3


def test_guardrails_pii_redaction_and_length() -> None:
    """PII redaction masks email/phone/card and length validation rejects >4000 chars."""
    raw = "Contact me at john.doe@example.com or +1 555-234-5678, card 4111-2222-3333-4444."
    redacted = redact_pii(raw)
    assert "john.doe@example.com" not in redacted
    assert "555-234-5678" not in redacted
    assert "4111-2222-3333-4444" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_CARD]" in redacted

    with pytest.raises(ValueError):
        validate_complaint_length("a" * 4001)
