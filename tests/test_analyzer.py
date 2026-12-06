"""Unit tests for ComplaintAnalyzer JSON validation, retries, fallback, and PII masking."""

from __future__ import annotations

from types import SimpleNamespace

from openai import OpenAIError

from src import analyzer as analyzer_module
from src.analyzer import ComplaintAnalyzer
from src.config import Settings
from src.eval_utils import report_fallback_status


class _QueuedCompletions:
    """Mock OpenAI chat.completions returning queued responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        messages = kwargs.get("messages", [])
        if isinstance(messages, list) and len(messages) > 1:
            self.prompts.append(str(messages[1].get("content", "")))
        text = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )


class _MockClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_QueuedCompletions(responses))


def test_settings_seed_defaults_to_42() -> None:
    assert Settings(_env_file=None).seed == 42


def test_analyzer_valid_json_and_pii_masking() -> None:
    """Analyzer masks PII before calling LLM and parses valid JSON."""
    client = _MockClient(
        [
            (
                '{"category": "billing", "priority": "high", "sentiment": "negative", '
                '"summary": "Customer was charged twice."}'
            )
        ]
    )
    analyzer = ComplaintAnalyzer(
        settings=Settings(_env_file=None, llm_provider="gemini", seed=17),
        llm_client=client,
        model_name="mock",
    )
    result = analyzer.analyze(
        "Double charge! Email me at alice@example.com or call +1 555-234-5678."
    )

    assert result.category == "billing"
    assert result.priority == "high"
    assert result.sentiment == "negative"
    assert "seed" not in client.chat.completions.calls[0]
    sent_prompt = client.chat.completions.prompts[0]
    assert "alice@example.com" not in sent_prompt
    assert "555-234-5678" not in sent_prompt
    assert "[MASKED_EMAIL]" in sent_prompt

    openai_client = _MockClient(
        [
            (
                '{"category": "billing", "priority": "high", "sentiment": "negative", '
                '"summary": "Customer was charged twice."}'
            )
        ]
    )
    openai_analyzer = ComplaintAnalyzer(
        settings=Settings(_env_file=None, llm_provider="openai", seed=17),
        llm_client=openai_client,
        model_name="mock",
    )
    openai_analyzer.analyze("Double charge!")
    assert openai_client.chat.completions.calls[0]["seed"] == 17


def test_analyzer_retries_once_then_succeeds() -> None:
    """Analyzer retries once when the first response is invalid JSON."""
    client = _MockClient(
        [
            "not valid json",
            (
                '{"category": "refunds", "priority": "medium", "sentiment": "negative", '
                '"summary": "Refund delayed."}'
            ),
        ]
    )
    analyzer = ComplaintAnalyzer(settings=Settings(), llm_client=client, model_name="mock")
    result = analyzer.analyze("My refund is delayed.")

    assert result.category == "refunds"
    assert len(client.chat.completions.prompts) == 2


def test_analyzer_falls_back_to_defaults_after_two_failures() -> None:
    """Analyzer falls back to safe defaults if both attempts fail."""
    client = _MockClient(["bad json 1", "bad json 2"])
    analyzer = ComplaintAnalyzer(settings=Settings(), llm_client=client, model_name="mock")
    result = analyzer.analyze("My order is stuck.")

    assert result.category == "general"
    assert result.priority == "medium"
    assert result.sentiment == "neutral"
    assert "My order is stuck." in result.summary


def test_analyzer_429_uses_exponential_backoff_then_reports_fallback(
    monkeypatch, capsys
) -> None:
    delays: list[float] = []

    class _RateLimitedCompletions:
        attempts = 0

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.attempts += 1
            error = OpenAIError("rate limited")
            error.status_code = 429  # type: ignore[attr-defined]
            error.response = SimpleNamespace(headers={})  # type: ignore[attr-defined]
            raise error

    completions = _RateLimitedCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(analyzer_module.time, "sleep", delays.append)
    analyzer = ComplaintAnalyzer(settings=Settings(), llm_client=client, model_name="mock")

    result = analyzer.analyze("My order is delayed.")

    assert completions.attempts == 3
    assert delays == [1.0, 2.0]
    assert result.used_fallback is True
    assert report_fallback_status([result]) is True
    output = capsys.readouterr().out
    assert "Analyzer fallback count (used_fallback): 1" in output
    assert "INVALID RUN" in output


def test_analyzer_429_honors_retry_after_header(monkeypatch) -> None:
    delays: list[float] = []

    class _RateLimitedCompletions:
        attempts = 0

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.attempts += 1
            error = OpenAIError("rate limited")
            error.status_code = 429  # type: ignore[attr-defined]
            error.response = SimpleNamespace(
                headers={"retry-after-ms": "1250"}
            )  # type: ignore[attr-defined]
            raise error

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=_RateLimitedCompletions())
    )
    monkeypatch.setattr(analyzer_module.time, "sleep", delays.append)
    analyzer = ComplaintAnalyzer(settings=Settings(), llm_client=client, model_name="mock")

    result = analyzer.analyze("My order is delayed.")

    assert result.used_fallback is True
    assert delays == [1.25, 1.25]
