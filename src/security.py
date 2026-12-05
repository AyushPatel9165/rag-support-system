"""Security utilities: PII masking, input sanitization, prompt-injection defense, and LLM client."""

from __future__ import annotations

import re

from openai import OpenAI

from src.config import Settings

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def mask_pii(text: str) -> str:
    """Mask email addresses, card numbers, and phone numbers in text."""
    masked = _EMAIL_RE.sub("[MASKED_EMAIL]", text)
    masked = _CARD_RE.sub("[MASKED_CARD]", masked)
    masked = _PHONE_RE.sub("[MASKED_PHONE]", masked)
    return masked


def sanitize_input(text: str, max_length: int = 4000) -> str:
    """Strip control characters, normalize whitespace, and enforce length bounds."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text).strip()
    if not cleaned:
        raise ValueError("Input text must not be empty.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Input text exceeds maximum length of {max_length} characters."
        )
    return cleaned


def escape_prompt_delimiters(text: str) -> str:
    """Neutralize XML-like tag injection inside untrusted user or ticket text."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def build_llm_client(settings: Settings) -> tuple[OpenAI, str]:
    """Build an OpenAI-SDK client configured for Gemini or OpenAI with timeout & retries."""
    api_key, base_url, model = settings.get_llm_credentials()
    if not api_key:
        raise RuntimeError(
            f"API key for provider '{settings.llm_provider}' is not configured in .env."
        )
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    return client, model
