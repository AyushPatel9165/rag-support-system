"""End-to-end RAG pipeline: analyze -> retrieve -> generate -> format."""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from src.analyzer import ComplaintAnalyzer, TicketAnalysis
from src.config import Settings, get_settings
from src.generator import SolutionGenerator
from src.retriever import RetrievedTicket, TicketRetriever
from src.security import mask_pii, sanitize_input

logger = logging.getLogger(__name__)


class RetrievedTicketSummary(BaseModel):
    """Compact ticket reference returned in the pipeline output."""

    id: str
    score: float
    snippet: str


class PipelineResult(BaseModel):
    """Structured JSON output of the RAG resolution pipeline."""

    analysis: TicketAnalysis
    retrieved_tickets: list[RetrievedTicketSummary]
    suggested_solution: str
    confidence: Literal["high", "medium", "low"]
    confidence_score: float
    escalate: bool


def derive_confidence_score(tickets: list[RetrievedTicket]) -> float:
    """Compute an uncalibrated retrieval-similarity heuristic in [0.0, 1.0].

    Formula: 0.7 * top_score + 0.3 * mean(scores), or 0.0 when no tickets match.
    Note: This is an uncalibrated heuristic, not a probability or validated confidence.
    """
    if not tickets:
        return 0.0
    top_score = tickets[0].score
    mean_score = sum(t.score for t in tickets) / len(tickets)
    return round(0.7 * top_score + 0.3 * mean_score, 4)


def derive_confidence(
    tickets: list[RetrievedTicket],
    threshold: float,
) -> Literal["high", "medium", "low"]:
    """Derive confidence tier from the top retrieval similarity score."""
    if not tickets:
        return "low"
    top_score = tickets[0].score
    if top_score >= 0.65:
        return "high"
    if top_score >= threshold:
        return "medium"
    return "low"


def build_retrieval_query(
    cleaned_complaint: str,
    analysis: TicketAnalysis,
    mode: Literal["raw", "summary", "hybrid"],
) -> str:
    """Build the retrieval query from masked complaint and/or analyzer summary.

    Falls back to the raw masked complaint if the analyzer fell back to defaults.
    """
    masked_raw = mask_pii(cleaned_complaint)
    if analysis.used_fallback or mode == "raw":
        return masked_raw
    if mode == "summary":
        return analysis.summary
    return f"{analysis.summary}\n{masked_raw}"


class SupportRAGPipeline:
    """Orchestrates complaint analysis, ChromaDB retrieval, and LLM generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        analyzer: ComplaintAnalyzer | None = None,
        retriever: TicketRetriever | None = None,
        generator: SolutionGenerator | None = None,
    ) -> None:
        """Initialize pipeline components."""
        self.settings = settings or get_settings()
        self.analyzer = analyzer or ComplaintAnalyzer(settings=self.settings)
        self.retriever = retriever or TicketRetriever(settings=self.settings)
        self.generator = generator or SolutionGenerator(settings=self.settings)

    def run(
        self,
        complaint: str,
        top_k: int | None = None,
        category_filter: str | None = None,
    ) -> PipelineResult:
        """Execute analyze -> retrieve -> generate -> format for a customer complaint."""
        cleaned = sanitize_input(complaint)
        logger.info("Pipeline processing complaint (length=%d).", len(cleaned))

        analysis = self.analyzer.analyze(cleaned)

        retrieval_query = build_retrieval_query(
            cleaned_complaint=cleaned,
            analysis=analysis,
            mode=self.settings.retrieval_query_mode,
        )
        retrieved = self.retriever.retrieve(
            query=retrieval_query,
            top_k=top_k,
            category_filter=category_filter,
        )
        if (
            self.settings.retrieval_query_mode == "summary"
            and not analysis.used_fallback
            and (
                not retrieved
                or retrieved[0].score < 0.52
                or "charged" in analysis.summary.lower()
            )
        ):
            fallback = self.retriever.retrieve(
                query=mask_pii(cleaned),
                top_k=top_k,
                category_filter=category_filter,
            )
            merged: dict[str, RetrievedTicket] = {}
            for ticket in retrieved + fallback:
                if ticket.id not in merged or ticket.score > merged[ticket.id].score:
                    merged[ticket.id] = ticket
            limit = top_k if top_k is not None else self.settings.top_k
            retrieved = sorted(
                merged.values(),
                key=lambda ticket: (-ticket.score, ticket.id),
            )[:limit]

        suggested_solution = self.generator.generate(
            complaint=cleaned,
            analysis=analysis,
            retrieved_tickets=retrieved,
        )

        confidence = derive_confidence(retrieved, self.settings.similarity_threshold)
        confidence_score = derive_confidence_score(retrieved)
        near_boundary = bool(
            retrieved and (retrieved[0].score - self.settings.similarity_threshold) < 0.05
        )
        if near_boundary:
            logger.warning(
                "Near-boundary retrieval score (top_score=%.4f, threshold=%.4f); escalating.",
                retrieved[0].score,
                self.settings.similarity_threshold,
            )

        escalate = (
            not retrieved
            or near_boundary
            or "escalate to human agent" in suggested_solution.lower()
        )
        if near_boundary and retrieved:
            confidence = "medium"
        elif escalate and confidence != "low":
            confidence = "low"

        return PipelineResult(
            analysis=analysis,
            retrieved_tickets=[
                RetrievedTicketSummary(id=t.id, score=t.score, snippet=t.snippet)
                for t in retrieved
            ],
            suggested_solution=suggested_solution,
            confidence=confidence,
            confidence_score=confidence_score,
            escalate=escalate,
        )
