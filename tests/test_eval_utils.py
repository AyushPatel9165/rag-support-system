"""Tests for evaluation analyzer caching and pacing configuration."""

from __future__ import annotations

from types import SimpleNamespace

from src.analyzer import ComplaintAnalyzer
from src.config import Settings
from src.eval_utils import analyze_queries, get_pace_seconds


def test_analyze_queries_reuses_successful_cached_results(
    tmp_path, monkeypatch
) -> None:
    """A later evaluation run reuses a successful response without another API call."""
    monkeypatch.setenv("EVAL_LLM_PACE_SECONDS", "0")

    class _Completions:
        calls = 0

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"category": "billing", "priority": "high", '
                                '"sentiment": "negative", "summary": "Duplicate charge."}'
                            )
                        )
                    )
                ]
            )

    completions = _Completions()
    analyzer = ComplaintAnalyzer(
        settings=Settings(),
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model_name="mock",
    )
    cache_path = tmp_path / "analyzer-cache.json"
    query = "My card was charged twice."

    first = analyze_queries([query], analyzer, cache_path=cache_path)
    second = analyze_queries([query], analyzer, cache_path=cache_path)

    assert first[query].category == "billing"
    assert second[query] == first[query]
    assert completions.calls == 1


def test_get_pace_seconds_uses_configurable_value(monkeypatch) -> None:
    monkeypatch.setenv("EVAL_LLM_PACE_SECONDS", "2.5")

    assert get_pace_seconds() == 2.5
