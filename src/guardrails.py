"""Guardrails for confidence gating, PII redaction, and input validation."""

from __future__ import annotations

import re

from src.config import MAX_COMPLAINT_LENGTH
from src.schemas import RetrievedTicket

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"
)


def redact_pii(text: str) -> str:
    """Redact obvious PII (email, card numbers, phone numbers) from text.

    Args:
        text: Input string that may contain sensitive user information.

    Returns:
        Text with emails, card numbers, and phone numbers replaced by placeholders.
    """
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _CARD_RE.sub("[REDACTED_CARD]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted


def validate_complaint_length(
    complaint: str, max_length: int = MAX_COMPLAINT_LENGTH
) -> None:
    """Validate that a complaint is non-empty and within the character limit.

    Args:
        complaint: Raw customer complaint text.
        max_length: Maximum allowed character count.

    Raises:
        ValueError: If the complaint is empty or exceeds max_length.
    """
    stripped = complaint.strip()
    if not stripped:
        raise ValueError("Complaint text must not be empty.")
    if len(complaint) > max_length:
        raise ValueError(
            f"Complaint exceeds maximum length of {max_length} characters "
            f"(got {len(complaint)})."
        )


def is_low_confidence(retrieved: list[RetrievedTicket], threshold: float) -> bool:
    """Return True if retrieval results are empty or below the confidence threshold."""
    if not retrieved:
        return True
    return retrieved[0].score < threshold


def build_low_confidence_fallback(
    complaint: str, retrieved: list[RetrievedTicket]
) -> str:
    """Build a safe fallback response when retrieval confidence is below threshold.

    Args:
        complaint: Customer complaint text.
        retrieved: Retrieved tickets (may have low similarity scores).

    Returns:
        Formatted fallback message instructing escalation to a human agent.
    """
    ticket_ids = ", ".join(t.id for t in retrieved) if retrieved else "None"
    top_score = f"{retrieved[0].score:.4f}" if retrieved else "0.0000"
    summary_preview = complaint.strip().replace("\n", " ")[:160]

    return (
        "Needs human review: Retrieval confidence is below the required threshold "
        f"(top similarity score: {top_score}). Please escalate to human agent.\n\n"
        f"1) Complaint summary: {summary_preview}\n"
        "2) Likely category/priority: Unknown / Needs triage\n"
        "3) Recommended resolution steps: Escalate to human agent for manual review; "
        "do not send an automated policy or refund commitment.\n"
        "4) Customer reply draft: Thank you for reaching out. Your request requires "
        "review by a support specialist, and a team member will follow up with you shortly.\n"
        "5) Confidence: low\n"
        f"6) Sources: {ticket_ids}"
    )
