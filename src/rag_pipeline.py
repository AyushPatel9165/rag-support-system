"""RAG pipeline orchestrating retrieval, prompt construction, guardrails, and LLM generation."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Literal

from openai import OpenAI

from src.config import settings
from src.embedder import Embedder
from src.guardrails import (
    build_low_confidence_fallback,
    is_low_confidence,
    redact_pii,
    validate_complaint_length,
)
from src.schemas import ResolveResponse, RetrievedTicket
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are a customer support resolution assistant working inside a RAG system.
You MUST use ONLY the retrieved past resolved tickets below as reference.
Do NOT invent policies, refund amounts, timelines, product details, or offers.
If the retrieved context is insufficient, set the answer to start with "Needs human review:" and list what information is missing.

Customer complaint:
{complaint}

Retrieved resolved tickets:
{context}

Return EXACTLY in this format:
1) Complaint summary:
2) Likely category/priority:
3) Recommended resolution steps:
4) Customer reply draft:
5) Confidence: high/medium/low
6) Sources: ticket IDs used"""

_CONFIDENCE_RE = re.compile(
    r"5\)\s*Confidence:\s*(high|medium|low)", flags=re.IGNORECASE
)


def format_context(tickets: list[RetrievedTicket]) -> str:
    """Format retrieved tickets into a readable context block for the LLM prompt."""
    if not tickets:
        return "No relevant resolved tickets found."

    blocks: list[str] = []
    for t in tickets:
        blocks.append(
            f"- Ticket ID: {t.id}\n"
            f"  Category: {t.category} | Product: {t.product} | Similarity Score: {t.score:.4f}\n"
            f"  Complaint: {t.complaint}\n"
            f"  Resolution: {t.resolution}"
        )
    return "\n\n".join(blocks)


def _extract_confidence(
    answer: str, default: Literal["high", "medium", "low"] = "medium"
) -> Literal["high", "medium", "low"]:
    """Parse confidence level from the generated response."""
    if answer.lstrip().lower().startswith("needs human review:"):
        return "low"
    match = _CONFIDENCE_RE.search(answer)
    if match:
        level = match.group(1).lower()
        if level in ("high", "medium", "low"):
            return level  # type: ignore[return-value]
    return default


class RAGPipeline:
    """End-to-end RAG pipeline for customer support ticket resolution."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        openai_client: Any | None = None,
        openai_api_key: str = "",
        model: str = "gpt-4o-mini",
        top_k: int = 3,
        confidence_threshold: float = 0.45,
    ) -> None:
        """Initialize the RAG pipeline with its dependencies."""
        self.embedder = embedder
        self.vector_store = vector_store
        self._openai_client = openai_client
        self._openai_api_key = openai_api_key
        self.model = model
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold

    def _get_client(self) -> Any:
        """Return an OpenAI client instance, creating one lazily if needed."""
        if self._openai_client is None:
            api_key = self._openai_api_key or settings.OPENAI_API_KEY
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not configured. Set it in .env or environment variables."
                )
            self._openai_client = OpenAI(
                api_key=api_key,
                base_url=settings.OPENAI_BASE_URL,
            )
        return self._openai_client

    def retrieve(
        self, complaint: str, top_k: int | None = None
    ) -> list[RetrievedTicket]:
        """Retrieve the top-K most similar resolved tickets for a complaint."""
        validate_complaint_length(complaint)
        k = top_k if top_k is not None else self.top_k
        query_vec = self.embedder.encode_query(complaint, normalize=True)
        return self.vector_store.search(query_vec, top_k=k)

    def resolve(
        self,
        complaint: str,
        top_k: int | None = None,
        redact_pii_in_reply: bool = False,
    ) -> ResolveResponse:
        """Resolve a customer complaint using retrieval, guardrails, and LLM generation."""
        start_time = time.perf_counter()
        validate_complaint_length(complaint)

        logger.info("Resolving complaint: %s", redact_pii(complaint))

        retrieved = self.retrieve(complaint, top_k=top_k)
        sources = [t.id for t in retrieved]

        if is_low_confidence(retrieved, self.confidence_threshold):
            logger.warning(
                "Low retrieval confidence (top_score=%.4f < threshold=%.4f). Escalating to human review.",
                retrieved[0].score if retrieved else 0.0,
                self.confidence_threshold,
            )
            fallback = build_low_confidence_fallback(complaint, retrieved)
            if redact_pii_in_reply:
                fallback = redact_pii(fallback)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return ResolveResponse(
                answer=fallback,
                sources=sources,
                confidence="low",
                needs_human_review=True,
                latency_ms=latency_ms,
            )

        prompt = PROMPT_TEMPLATE.format(
            complaint=complaint,
            context=format_context(retrieved),
        )

        client = self._get_client()
        completion = client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict RAG customer support assistant. Follow instructions exactly.",
                },
                {"role": "user", "content": prompt},
            ],
        )

        answer = (completion.choices[0].message.content or "").strip()
        if redact_pii_in_reply:
            answer = redact_pii(answer)

        confidence = _extract_confidence(answer, default="medium")
        needs_human_review = (
            answer.lstrip().lower().startswith("needs human review:")
            or confidence == "low"
        )
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return ResolveResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            needs_human_review=needs_human_review,
            latency_ms=latency_ms,
        )
