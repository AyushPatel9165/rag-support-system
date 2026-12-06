"""Unit and integration tests for SupportRAGPipeline and FastAPI endpoints."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sentence_transformers import SentenceTransformer

from src.analyzer import ComplaintAnalyzer, TicketAnalysis
from src.api import app
from src.config import Settings
from src.generator import SolutionGenerator
from src.ingest import ingest_tickets
from src.pipeline import SupportRAGPipeline
from src.retriever import RetrievedTicket, TicketRetriever


class _MockCompletions:
    def __init__(self, analyzer_json: str, solution_text: str) -> None:
        self._analyzer_json = analyzer_json
        self._solution_text = solution_text

    def create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs.get("messages", [])
        system_msg = str(messages[0].get("content", "")) if messages else ""
        user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        if "strict JSON classifier" in system_msg:
            if "golden retriever" in user_msg.lower():
                content = (
                    '{"category": "general", "priority": "low", '
                    '"sentiment": "neutral", '
                    '"summary": "Customer wants to adopt a golden retriever puppy."}'
                )
            else:
                content = self._analyzer_json
        else:
            content = self._solution_text
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _MockClient:
    def __init__(self, analyzer_json: str, solution_text: str) -> None:
        self.chat = SimpleNamespace(
            completions=_MockCompletions(analyzer_json, solution_text)
        )


@pytest.fixture(scope="module")
def pipeline_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, SupportRAGPipeline]:
    """Create a temporary ChromaDB KB and mocked SupportRAGPipeline."""
    chroma_dir = tmp_path_factory.mktemp("chroma_pipeline")
    settings = Settings(
        chroma_dir=str(chroma_dir),
        chroma_collection="test_pipeline_kb",
        similarity_threshold=0.35,
    )
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    ingest_tickets(settings=settings, embedder=embedder)

    mock_client = _MockClient(
        analyzer_json=(
            '{"category": "billing", "priority": "high", '
            '"sentiment": "negative", "summary": "Duplicate card charge."}'
        ),
        solution_text=(
            "1. Verify duplicate authorization in payment gateway logs [T-1001].\n"
            "2. Void the pending second hold and confirm automatic reversal."
        ),
    )
    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=ComplaintAnalyzer(settings=settings, llm_client=mock_client, model_name="mock"),
        retriever=TicketRetriever(settings=settings, embedder=embedder),
        generator=SolutionGenerator(settings=settings, llm_client=mock_client, model_name="mock"),
    )
    return settings, pipeline


def test_pipeline_in_scope_resolution(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
) -> None:
    """In-scope complaint returns grounded solution, ticket citations, and escalate=False."""
    _, pipeline = pipeline_env
    result = pipeline.run("My credit card was charged twice on checkout")

    assert result.analysis.category == "billing"
    assert result.escalate is False
    assert result.confidence in ("high", "medium")
    assert 0.0 < result.confidence_score <= 1.0
    assert len(result.retrieved_tickets) >= 1
    assert "T-1001" in result.suggested_solution


def test_pipeline_out_of_scope_escalation(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
) -> None:
    """Out-of-scope complaint triggers escalate=True and low confidence."""
    _, pipeline = pipeline_env
    result = pipeline.run("I want to adopt a golden retriever puppy")

    assert result.escalate is True
    assert result.confidence == "low"
    assert result.confidence_score == 0.0
    assert result.retrieved_tickets == []
    assert "escalate to human agent" in result.suggested_solution.lower()


def test_pipeline_uses_single_analyzer_call_in_summary_mode() -> None:
    expected_summary = "Payment was deducted but the order was not confirmed."

    class _SingleCallAnalyzer:
        def __init__(self) -> None:
            self.call_count = 0

        def analyze(self, complaint: str) -> TicketAnalysis:
            self.call_count += 1
            return TicketAnalysis(
                category="billing",
                priority="high",
                sentiment="negative",
                summary=expected_summary,
            )

    class _RecordingRetriever:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedTicket]:
            self.queries.append(query)
            return []

    class _EscalatingGenerator:
        def generate(self, **kwargs: object) -> str:
            return "escalate to human agent"

    settings = Settings(_env_file=None, retrieval_query_mode="summary")
    analyzer = _SingleCallAnalyzer()
    retriever = _RecordingRetriever()
    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=analyzer,  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        generator=_EscalatingGenerator(),  # type: ignore[arg-type]
    )

    result = pipeline.run("Payment deducted but order not confirmed")

    assert result.analysis.summary == expected_summary
    assert retriever.queries[0] == expected_summary
    assert analyzer.call_count == 1


def test_pipeline_merges_raw_fallback_on_charged_summary() -> None:
    """Summary containing 'charged' triggers raw fallback merge and ranks higher score first."""
    class _ChargedAnalyzer:
        def analyze(self, complaint: str) -> TicketAnalysis:
            return TicketAnalysis(
                category="billing",
                priority="high",
                sentiment="negative",
                summary="Customer was charged for an unconfirmed order.",
            )

    class _MergeRetriever:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedTicket]:
            self.queries.append(query)
            if "charged" in query.lower():
                return [
                    RetrievedTicket(
                        id="T-1006",
                        score=0.5285,
                        snippet="Overcharged for express shipping",
                        category="billing",
                        priority="medium",
                        resolution="Refunded shipping fee.",
                    )
                ]
            return [
                RetrievedTicket(
                    id="T-1002",
                    score=0.5997,
                    snippet="UPI payment debited but order failed",
                    category="billing",
                    priority="high",
                    resolution="Triggered automated UPI refund.",
                )
            ]

    class _GroundedGenerator:
        def generate(self, **kwargs: object) -> str:
            return "1. Check settlement batch [T-1002]."

    settings = Settings(_env_file=None, similarity_threshold=0.45, retrieval_query_mode="summary")
    retriever = _MergeRetriever()
    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=_ChargedAnalyzer(),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        generator=_GroundedGenerator(),  # type: ignore[arg-type]
    )

    result = pipeline.run("Payment deducted but order not confirmed")

    assert len(retriever.queries) == 2
    assert result.retrieved_tickets[0].id == "T-1002"
    assert result.retrieved_tickets[0].score == 0.5997
    assert result.escalate is False


def test_pipeline_escalates_on_near_boundary_score() -> None:
    """Top score within 0.05 above threshold triggers medium confidence + escalate=True."""
    class _FixedAnalyzer:
        def analyze(self, complaint: str) -> TicketAnalysis:
            return TicketAnalysis(
                category="billing",
                priority="high",
                sentiment="negative",
                summary="Customer was charged for an unconfirmed order.",
            )

    class _NearBoundaryRetriever:
        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedTicket]:
            return [
                RetrievedTicket(
                    id="T-1004",
                    score=0.48,
                    snippet="Subject: Unrecognized monthly charge on card...",
                    category="billing",
                    priority="high",
                    resolution="Audited billing history...",
                )
            ]

    class _GroundedGenerator:
        def generate(self, **kwargs: object) -> str:
            return "1. Audit billing history [T-1004]."

    settings = Settings(_env_file=None, similarity_threshold=0.45, retrieval_query_mode="summary")
    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=_FixedAnalyzer(),  # type: ignore[arg-type]
        retriever=_NearBoundaryRetriever(),  # type: ignore[arg-type]
        generator=_GroundedGenerator(),  # type: ignore[arg-type]
    )

    result = pipeline.run("Payment deducted but order not confirmed")

    assert result.confidence == "medium"
    assert result.escalate is True


def test_generator_passes_configured_seed_only_for_openai() -> None:
    class _SeedCapturingCompletions:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Resolution"))]
            )

    ticket = RetrievedTicket(
        id="T-1",
        score=0.8,
        snippet="Order payment issue",
        category="billing",
        priority="high",
        resolution="Verify payment status",
    )

    gemini_completions = _SeedCapturingCompletions()
    gemini_client = SimpleNamespace(chat=SimpleNamespace(completions=gemini_completions))
    gemini_generator = SolutionGenerator(
        settings=Settings(_env_file=None, llm_provider="gemini", seed=17),
        llm_client=gemini_client,
        model_name="mock",
    )
    assert gemini_generator.generate(
        complaint="Payment was deducted",
        analysis=TicketAnalysis(summary="Payment deducted"),
        retrieved_tickets=[ticket],
    ) == "Resolution"
    assert "seed" not in gemini_completions.calls[0]

    openai_completions = _SeedCapturingCompletions()
    openai_client = SimpleNamespace(chat=SimpleNamespace(completions=openai_completions))
    openai_generator = SolutionGenerator(
        settings=Settings(_env_file=None, llm_provider="openai", seed=17),
        llm_client=openai_client,
        model_name="mock",
    )
    assert openai_generator.generate(
        complaint="Payment was deducted",
        analysis=TicketAnalysis(summary="Payment deducted"),
        retrieved_tickets=[ticket],
    ) == "Resolution"
    assert openai_completions.calls[0]["seed"] == 17


def test_api_endpoints(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
) -> None:
    """FastAPI /health, /resolve, and 422 validation behave as expected."""
    settings, pipeline = pipeline_env
    app.state.settings = settings
    app.state.pipeline = pipeline

    with TestClient(app) as client:
        root = client.get("/", follow_redirects=False)
        assert root.status_code in (302, 307)
        assert root.headers["location"] == "/docs"

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["tickets_indexed"] >= 60

        resolve = client.post(
            "/resolve",
            json={"complaint": "My credit card was charged twice on checkout"},
        )
        assert resolve.status_code == 200
        data = resolve.json()
        assert data["escalate"] is False
        assert "T-1001" in data["suggested_solution"]

        invalid = client.post("/resolve", json={"complaint": "   "})
        assert invalid.status_code == 422
        assert invalid.json() == {"detail": "Complaint input is invalid."}


def test_api_does_not_expose_resolution_exception_details(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, pipeline = pipeline_env
    app.state.settings = settings
    app.state.pipeline = pipeline

    def fail_run(**kwargs: object) -> None:
        raise RuntimeError("Private details: rahul@example.invalid 1234567890")

    monkeypatch.setattr(pipeline, "run", fail_run)
    with TestClient(app) as client:
        response = client.post("/resolve", json={"complaint": "A test complaint"})

    assert response.status_code == 500
    assert response.json() == {"detail": "RAG system configuration error."}
    assert "rahul@example.invalid" not in response.text
    assert "1234567890" not in response.text


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_detail"),
    [
        (
            FileNotFoundError("Private path: private-data.csv"),
            404,
            "Knowledge base file not found.",
        ),
        (
            ValueError("Invalid schema in private-data.csv"),
            422,
            "Knowledge base data is invalid.",
        ),
        (
            RuntimeError("Internal path: private-data.csv"),
            500,
            "Knowledge base ingestion failed.",
        ),
    ],
)
def test_api_does_not_expose_ingestion_exception_details(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    expected_status: int,
    expected_detail: str,
) -> None:
    settings, _ = pipeline_env
    app.state.settings = settings

    def fail_ingestion(**kwargs: object) -> dict[str, int]:
        raise failure

    monkeypatch.setattr("src.api.ingest_tickets", fail_ingestion)
    with TestClient(app) as client:
        response = client.post("/ingest")

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert "private-data.csv" not in response.text


def test_logs_do_not_contain_complaint_text(
    pipeline_env: tuple[Settings, SupportRAGPipeline],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pipeline and generator logs must not record complaint text or masked PII."""
    _, pipeline = pipeline_env
    secret_marker = "UNIQUE_COMPLAINT_MARKER_9876543210"
    with caplog.at_level(logging.INFO):
        pipeline.run(f"Double charge on checkout {secret_marker} rahul@example.com")

    assert secret_marker not in caplog.text
    assert "rahul@example.com" not in caplog.text
    assert "[MASKED_EMAIL]" not in caplog.text


def test_pii_masked_in_both_analyzer_and_generator_prompts(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Capture prompts sent by BOTH analyzer and generator and assert raw PII is absent."""
    captured_prompts: list[str] = []

    class _CapturingCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            messages = kwargs.get("messages", [])
            system_msg = str(messages[0].get("content", "")) if messages else ""
            user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
            captured_prompts.append(user_msg)
            content = (
                '{"category": "billing", "priority": "high", '
                '"sentiment": "negative", "summary": "Duplicate card charge."}'
                if "strict JSON classifier" in system_msg
                else "1. Check settlement batch and reverse duplicate hold [T-1001]."
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    capturing_client = SimpleNamespace(chat=SimpleNamespace(completions=_CapturingCompletions()))
    chroma_dir = tmp_path_factory.mktemp("chroma_pii_both")
    settings = Settings(
        chroma_dir=str(chroma_dir),
        chroma_collection="test_pii_both",
        similarity_threshold=0.50,
    )
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    ingest_tickets(settings=settings, embedder=embedder)

    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=ComplaintAnalyzer(settings=settings, llm_client=capturing_client, model_name="mock"),
        retriever=TicketRetriever(settings=settings, embedder=embedder),
        generator=SolutionGenerator(settings=settings, llm_client=capturing_client, model_name="mock"),
    )

    pipeline.run(
        "My credit card was charged twice on checkout, contact rahul@gmail.com or 9876543210"
    )

    assert len(captured_prompts) == 2
    assert sum(
        "Classify the customer complaint" in prompt for prompt in captured_prompts
    ) == 1
    for prompt in captured_prompts:
        assert "rahul@gmail.com" not in prompt
        assert "9876543210" not in prompt
        assert "[MASKED_EMAIL]" in prompt
        assert "[MASKED_PHONE]" in prompt


def test_retrieval_query_uses_summary_when_analyzer_succeeds(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Retrieval query uses analyzer summary in 'summary' mode, and raw on fallback."""
    chroma_dir = tmp_path_factory.mktemp("chroma_query_mode")
    settings = Settings(
        chroma_dir=str(chroma_dir),
        chroma_collection="test_query_mode",
        similarity_threshold=0.35,
        retrieval_query_mode="summary",
    )
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    ingest_tickets(settings=settings, embedder=embedder)

    class _SpyRetriever(TicketRetriever):
        def __init__(self) -> None:
            super().__init__(settings=settings, embedder=embedder)
            self.queries: list[str] = []

        def retrieve(self, query: str, **kwargs: object) -> list:  # type: ignore[override]
            self.queries.append(query)
            return super().retrieve(query, **kwargs)

    spy_retriever = _SpyRetriever()
    ok_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=(
                                    '{"category": "billing", "priority": "high", '
                                    '"sentiment": "negative", '
                                    '"summary": "Customer had a duplicate payment on checkout."}'
                                )
                                if "strict JSON classifier" in str(kw["messages"][0]["content"])
                                else "1. Void duplicate hold [T-1001]."
                            )
                        )
                    ]
                )
            )
        )
    )
    pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=ComplaintAnalyzer(settings=settings, llm_client=ok_client, model_name="mock"),
        retriever=spy_retriever,
        generator=SolutionGenerator(settings=settings, llm_client=ok_client, model_name="mock"),
    )
    pipeline.run("Mera paisa kat gaya par order confirm nahi hua")
    assert spy_retriever.queries[0] == "Customer had a duplicate payment on checkout."

    bad_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="not-json"))]
                )
            )
        )
    )
    fallback_pipeline = SupportRAGPipeline(
        settings=settings,
        analyzer=ComplaintAnalyzer(settings=settings, llm_client=bad_client, model_name="mock"),
        retriever=spy_retriever,
        generator=SolutionGenerator(settings=settings, llm_client=ok_client, model_name="mock"),
    )
    fallback_pipeline.run("Mera paisa kat gaya rahul@gmail.com")
    assert spy_retriever.queries[1] == "Mera paisa kat gaya [MASKED_EMAIL]"
