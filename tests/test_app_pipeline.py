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
            elif "keyboard" in user_msg.lower() or "laptop" in user_msg.lower():
                content = '{"summary": "Laptop keyboard is not working.", "category": "Technical", "priority": "Medium"}'
            else:
                content = '{"summary": "Duplicate payment deducted.", "category": "Billing", "priority": "High"}'
        elif "keyboard" in user_msg.lower() or "laptop" in user_msg.lower():
            content = '{"solution": "escalate to human - No retrieved ticket covers laptop keyboard hardware issues.", "confidence": "low", "escalate": true}'
        elif "verify" in user_msg.lower() or "partial" in user_msg.lower():
            content = '{"solution": "1. Check payment gateway [T-1001]. Please verify transaction ID.", "confidence": "medium", "escalate": false}'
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
    assert any("T-1001" in p for p in completions.prompts)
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


def test_app_pipeline_safeguard_overrides_false_escalation(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """Safeguard falls back to top ticket resolution when LLM keeps escalating a strong match."""
    pipeline, _ = app_pipeline

    class _AlwaysEscalateCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            messages = kwargs.get("messages", [])
            sys_msg = str(messages[0].get("content", "")) if messages else ""
            if "Output valid JSON only" in sys_msg:
                content = '{"summary": "Duplicate payment deducted.", "category": "Billing", "priority": "High"}'
            else:
                content = '{"solution": "escalate to human", "confidence": "low", "escalate": true}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    guarded = SupportPipeline(
        settings=pipeline.settings,
        retriever=pipeline.retriever,
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=_AlwaysEscalateCompletions())),
    )
    res = guarded.resolve("My payment was deducted twice for the same order")
    assert res.escalate is False
    assert res.confidence == "medium"
    assert res.note == "agent should verify"
    assert "T-1001" in res.suggested_solution


def test_app_pipeline_handles_llm_error_gracefully(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """LLM unavailability degrades safely to human escalation without crashing."""
    import httpx
    from openai import APIConnectionError

    pipeline, _ = app_pipeline

    class _FailingCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise APIConnectionError(request=req)

    failing = SupportPipeline(
        settings=pipeline.settings,
        retriever=pipeline.retriever,
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=_FailingCompletions())),
    )
    res = failing.resolve("My payment was deducted twice for the same order")
    assert res.escalate is True
    assert res.confidence == "low"
    assert res.note is not None and "LLM error during generation" in res.note
    assert "temporarily unavailable" in res.suggested_solution.lower()


def test_app_pipeline_filters_unrelated_category_tickets(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """Shipping complaints drop unrelated Billing/Refund tickets when Shipping matches exist."""
    from app.retriever import RetrievedTicket

    pipeline, _ = app_pipeline

    class _MixedRetriever:
        def retrieve(self, **kwargs: object) -> list[RetrievedTicket]:
            return [
                RetrievedTicket(
                    id="T-1011",
                    score=0.72,
                    dense_score=0.68,
                    bm25_score=0.80,
                    category="Late Delivery",
                    priority="Medium",
                    snippet="Order delayed in transit.",
                    resolution="Check carrier tracking and share updated ETA.",
                ),
                RetrievedTicket(
                    id="T-1021",
                    score=0.48,
                    dense_score=0.45,
                    bm25_score=0.55,
                    category="Billing & Payments",
                    priority="Low",
                    snippet="Invoice download issue.",
                    resolution="Regenerate invoice PDF.",
                ),
                RetrievedTicket(
                    id="T-1023",
                    score=0.44,
                    dense_score=0.42,
                    bm25_score=0.49,
                    category="Refunds",
                    priority="Medium",
                    snippet="Refund pending in bank.",
                    resolution="Share ARN tracking number.",
                ),
            ]

    class _ShippingCompletions:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def create(self, **kwargs: object) -> SimpleNamespace:
            messages = kwargs.get("messages", [])
            sys_msg = str(messages[0].get("content", "")) if messages else ""
            user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
            self.prompts.append(user_msg)
            if "Output valid JSON only" in sys_msg:
                content = '{"summary": "Order delayed in transit.", "category": "Shipping", "priority": "Medium"}'
            else:
                content = '{"solution": "1. Check carrier tracking [T-1011].", "confidence": "high", "escalate": false}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    comp = _ShippingCompletions()
    scoped = SupportPipeline(
        settings=pipeline.settings,
        retriever=_MixedRetriever(),  # type: ignore[arg-type]
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
    )
    res = scoped.resolve("My package has not arrived yet")
    ids = [t.id for t in res.retrieved_tickets]
    assert ids == ["T-1011"]
    assert "T-1021" not in comp.prompts[-1]
    assert "T-1023" not in comp.prompts[-1]


def test_app_pipeline_shipping_delay_and_conditional_voucher(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """Exact delayed-order complaint filters unrelated categories and makes voucher conditional."""
    pipeline, _ = app_pipeline
    exact_complaint = (
        "My order has been delayed for two weeks and the tracking information is not updating."
    )

    class _VoucherCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            messages = kwargs.get("messages", [])
            sys_msg = str(messages[0].get("content", "")) if messages else ""
            if "Output valid JSON only" in sys_msg:
                content = (
                    '{"summary": "Order delayed for two weeks with no tracking updates.", '
                    '"category": "Shipping", "priority": "Medium"}'
                )
            else:
                content = (
                    '{"solution": "1. Contact carrier hub for transit status [T-1011].\\n'
                    '2. Issue a 10% courtesy voucher [T-1011].", '
                    '"confidence": "medium", "escalate": false}'
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    guarded = SupportPipeline(
        settings=pipeline.settings,
        retriever=pipeline.retriever,
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=_VoucherCompletions())),
    )
    for cat_arg in (None, "", "All"):
        res = guarded.resolve(exact_complaint, top_k=4, category_filter=cat_arg)
        assert res.escalate is False
        assert any(t.id == "T-1011" for t in res.retrieved_tickets)
        assert all(
            t.id not in ("T-1049", "T-1013", "T-1001") for t in res.retrieved_tickets
        )
        sol_lower = res.suggested_solution.lower()
        assert "subject to policy eligibility" in sol_lower or "if eligible" in sol_lower


def test_generate_prompt_contains_conditional_benefit_rule() -> None:
    """_GENERATE_PROMPT explicitly requires conditional benefit wording and ticket citations."""
    from app.pipeline import _GENERATE_PROMPT

    lower = _GENERATE_PROMPT.lower()
    assert "never promise a voucher, refund, credit, discount, or compensation unconditionally" in lower
    assert "if eligible per policy" in lower
    assert "refer to the agent for approval" in lower
    assert "[t-1011]" in lower


def test_app_pipeline_off_topic_hardware_escalates(
    app_pipeline: tuple[SupportPipeline, _MockCompletions],
) -> None:
    """Off-topic hardware complaint must escalate without inventing a solution."""
    pipeline, _ = app_pipeline
    res = pipeline.resolve("Mera laptop ka keyboard kaam nahi kar raha hai.")
    assert res.escalate is True
    assert res.confidence == "low"
    assert "escalate to human" in res.suggested_solution.lower()
