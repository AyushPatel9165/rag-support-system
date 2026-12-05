"""Shared analyzer caching and validity reporting for evaluation scripts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterable
from pathlib import Path

from src.analyzer import ComplaintAnalyzer, TicketAnalysis
from src.security import sanitize_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYZER_CACHE_PATH = PROJECT_ROOT / ".analyzer_cache.json"
DEFAULT_PACE_SECONDS = 5.0


def get_pace_seconds() -> float:
    """Read the configurable delay between uncached analyzer calls."""
    raw_value = os.getenv("EVAL_LLM_PACE_SECONDS", str(DEFAULT_PACE_SECONDS))
    try:
        pace_seconds = float(raw_value)
    except ValueError as exc:
        raise ValueError("EVAL_LLM_PACE_SECONDS must be a non-negative number.") from exc
    if not math.isfinite(pace_seconds) or pace_seconds < 0:
        raise ValueError("EVAL_LLM_PACE_SECONDS must be a finite non-negative number.")
    return pace_seconds


def _cache_key(query: str, analyzer: ComplaintAnalyzer) -> str:
    provider = analyzer.settings.llm_provider
    model = analyzer.settings.get_llm_credentials()[2]
    cache_identity = f"{provider}\0{model}\0{sanitize_input(query)}"
    return hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()


def _read_cache(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    cache = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cache, dict) or not all(
        isinstance(key, str) and isinstance(value, dict)
        for key, value in cache.items()
    ):
        raise ValueError(f"Analyzer cache at {path} must be a JSON object of analysis records.")
    return cache


def _write_cache(path: Path, cache: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(cache, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def analyze_queries(
    queries: list[str],
    analyzer: ComplaintAnalyzer,
    *,
    use_cache: bool = True,
    cache_path: Path = ANALYZER_CACHE_PATH,
) -> dict[str, TicketAnalysis]:
    """Analyze unique queries, pacing API calls and caching only successful results."""
    unique_queries = list(dict.fromkeys(queries))
    persisted_cache = _read_cache(cache_path)
    analyses: dict[str, TicketAnalysis] = {}
    cache_hits = 0
    api_calls = 0
    pace_seconds = get_pace_seconds()

    for index, query in enumerate(unique_queries, start=1):
        key = _cache_key(query, analyzer)
        if use_cache and key in persisted_cache:
            analyses[query] = TicketAnalysis.model_validate(persisted_cache[key])
            cache_hits += 1
        else:
            if api_calls:
                time.sleep(pace_seconds)
            analysis = analyzer.analyze(sanitize_input(query))
            analyses[query] = analysis
            api_calls += 1
            if not analysis.used_fallback:
                persisted_cache[key] = {
                    "category": analysis.category,
                    "priority": analysis.priority,
                    "sentiment": analysis.sentiment,
                    "summary": analysis.summary,
                }
                _write_cache(cache_path, persisted_cache)

        if index % 10 == 0 or index == len(unique_queries):
            print(
                f"  analyzed {index}/{len(unique_queries)} "
                f"(cache hits={cache_hits})",
                flush=True,
            )

    return analyses


def report_fallback_status(analyses: Iterable[TicketAnalysis]) -> bool:
    """Print the analyzer fallback count and return whether the run is invalid."""
    fallback_count = sum(analysis.used_fallback for analysis in analyses)
    print(f"Analyzer fallback count (used_fallback): {fallback_count}", flush=True)
    if fallback_count:
        print(
            "\n"
            + "!" * 76
            + "\n!!! INVALID RUN: analyzer fallbacks were used; metrics are suppressed. !!!\n"
            + "!" * 76,
            flush=True,
        )
        return True
    return False
