"""Pydantic schemas for requests, responses, and internal records."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TicketRecord(BaseModel):
    """A single resolved support ticket loaded from the knowledge base."""

    ticket_id: str
    complaint: str
    resolution: str
    category: str
    product: str
    priority: str
    resolved_at: str


class RetrievedTicket(BaseModel):
    """A retrieved ticket with its similarity score."""

    id: str
    complaint: str
    resolution: str
    category: str
    product: str
    score: float


class ResolveRequest(BaseModel):
    """Request body for the /resolve endpoint."""

    complaint: str = Field(..., description="Customer complaint text.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of similar tickets to retrieve.",
    )
    redact_pii_in_reply: bool = Field(
        default=False,
        description="Whether to redact PII in the generated customer reply.",
    )


class ResolveResponse(BaseModel):
    """Response body for the /resolve endpoint."""

    answer: str
    sources: list[str]
    confidence: Literal["high", "medium", "low"]
    needs_human_review: bool
    latency_ms: float


class RetrieveRequest(BaseModel):
    """Request body for the /retrieve debug endpoint."""

    complaint: str = Field(..., description="Customer complaint text.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of similar tickets to retrieve.",
    )


class RetrieveResponse(BaseModel):
    """Response body for the /retrieve debug endpoint."""

    tickets: list[RetrievedTicket]


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str


class KBStatsResponse(BaseModel):
    """Response body for the /kb/stats endpoint."""

    tickets: int
    categories: list[str]
