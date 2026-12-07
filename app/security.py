"""Security helpers: input sanitization, PII masking, and prompt-delimiter escaping."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_input(text: str, max_length: int = 4000) -> str:
    """Strip control characters and validate non-empty bounded length."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text).strip()
    if not cleaned:
        raise ValueError("Complaint text must not be empty.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Complaint exceeds maximum length of {max_length} characters."
        )
    return cleaned


def mask_pii(text: str) -> str:
    """Mask email addresses, card numbers, and phone numbers before LLM calls."""
    masked = _EMAIL_RE.sub("[MASKED_EMAIL]", text)
    masked = _CARD_RE.sub("[MASKED_CARD]", masked)
    masked = _PHONE_RE.sub("[MASKED_PHONE]", masked)
    return masked


def escape_prompt_delimiters(text: str) -> str:
    """Neutralize XML-like delimiter tags inside untrusted text."""
    return text.replace("<", "&lt;").replace(">", "&gt;")
