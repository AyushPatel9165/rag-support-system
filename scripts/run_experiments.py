"""R&D experiment runner for Experiments 1, 2, and 3."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analyzer import ComplaintAnalyzer, TicketAnalysis
from src.config import get_settings
from src.ingest import ingest_tickets
from src.pipeline import build_retrieval_query
from src.retriever import TicketRetriever
from src.security import sanitize_input

EVAL_PATH = PROJECT_ROOT / "data" / "eval_queries.json"
MODELS = [
    "all-MiniLM-L6-v2",
    "intfloat/multilingual-e5-small",
    "BAAI/bge-small-en-v1.5",
]
MODES: list[Literal["raw", "summary", "hybrid"]] = ["raw", "summary", "hybrid"]
THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.55]


def load_eval_set() -> dict:
    """Load the fixed evaluation dataset from data/eval_queries.json."""
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def compute_metrics(
    retriever: TicketRetriever,
    items: list[dict],
    analyses: dict[str, TicketAnalysis] | None = None,
    mode: Literal["raw", "summary", "hybrid"] = "raw",
    threshold: float = 0.0,
) -> dict[str, float]:
    """Compute Recall@1, Recall@4, MRR@4, Hinglish Recall@4, and False-Esc rate."""
    r1 = 0
    r4 = 0
    rrs: list[float] = []
    hinglish_total = 0
    hinglish_hits = 0
    false_esc = 0

    for item in items:
        q = item["query"]
        expected = item["expected_ticket_id"]
        rq = (
            build_retrieval_query(sanitize_input(q), analyses[q], mode)
            if analyses is not None
            else q
        )
        res = retriever.retrieve(rq, top_k=4, similarity_threshold=threshold)
        if not res:
            false_esc += 1
        ids = [r.id for r in res]
        if ids and ids[0] == expected:
            r1 += 1
        if expected in ids:
            r4 += 1
            rrs.append(1.0 / (ids.index(expected) + 1))
        else:
            rrs.append(0.0)

        if item.get("subset") == "hinglish":
            hinglish_total += 1
            if expected in ids:
                hinglish_hits += 1

    n = len(items)
    return {
        "recall_at_1": r1 / n,
        "recall_at_4": r4 / n,
        "mrr": sum(rrs) / n,
        "hinglish_recall_at_4": hinglish_hits / hinglish_total if hinglish_total else 0.0,
        "false_escalation": false_esc / n,
    }


def run_experiment_1(eval_data: dict) -> None:
    """Experiment 1: Embedding model comparison (retrieval only, no LLM calls)."""
    print("\n=== EXPERIMENT 1: EMBEDDING MODELS (12 Harder In-Scope, No Threshold) ===")
    print("| Embedding Model | Recall@1 | Recall@4 | MRR | Hinglish Recall@4 |")
    print("| :--- | ---: | ---: | ---: | ---: |")

    harder = eval_data["harder_in_scope"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        for idx, model_name in enumerate(MODELS):
            cfg = get_settings().model_copy(
                update={
                    "embed_model": model_name,
                    "chroma_dir": str(Path(tmpdir) / f"chroma_{idx}"),
                    "chroma_collection": f"exp1_{idx}",
                }
            )
            embedder = SentenceTransformer(model_name)
            ingest_tickets(settings=cfg, embedder=embedder)
            retriever = TicketRetriever(settings=cfg, embedder=embedder)
            m = compute_metrics(retriever, harder, threshold=0.0)
            print(
                f"| `{model_name}` | {m['recall_at_1']:.4f} | {m['recall_at_4']:.4f} | "
                f"{m['mrr']:.4f} | {m['hinglish_recall_at_4']:.4f} |"
            )


def _analyze_paced(queries: list[str]) -> dict[str, TicketAnalysis]:
    """Analyze each unique query once with gentle pacing to avoid free-tier 429s."""
    settings = get_settings().model_copy(
        update={"llm_timeout_seconds": 20.0, "llm_max_retries": 1}
    )
    analyzer = ComplaintAnalyzer(settings=settings)
    cache: dict[str, TicketAnalysis] = {}
    unique = list(dict.fromkeys(queries))
    for i, q in enumerate(unique, start=1):
        res = analyzer.analyze(sanitize_input(q))
        if res.used_fallback:
            time.sleep(8.0)
            res = analyzer.analyze(sanitize_input(q))
        cache[q] = res
        if i < len(unique):
            time.sleep(1.5)
    fallbacks = sum(1 for a in cache.values() if a.used_fallback)
    print(f"Analyzed {len(unique)} queries (fallbacks={fallbacks}).", flush=True)
    return cache


def run_experiments_2_and_3(eval_data: dict) -> None:
    """Experiment 2 (Query Mode) & Experiment 3 (Threshold Sweep)."""
    harder = eval_data["harder_in_scope"]
    oos = eval_data["out_of_scope"]
    inj = eval_data["injection_in_complaint"]

    all_queries = [x["query"] for x in harder] + oos + [x["query"] for x in inj]
    analyses = _analyze_paced(all_queries)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        cfg = get_settings().model_copy(
            update={
                "embed_model": "all-MiniLM-L6-v2",
                "chroma_dir": str(Path(tmpdir) / "chroma_exp23"),
                "chroma_collection": "exp23",
            }
        )
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        ingest_tickets(settings=cfg, embedder=embedder)
        retriever = TicketRetriever(settings=cfg, embedder=embedder)

        print("\n=== EXPERIMENT 2: QUERY MODE (12 Harder In-Scope, No Threshold) ===")
        print("| Query Mode | Recall@1 | Recall@4 | MRR | Hinglish Recall@4 |")
        print("| :--- | ---: | ---: | ---: | ---: |")
        for mode in MODES:
            m = compute_metrics(retriever, harder, analyses=analyses, mode=mode, threshold=0.0)
            print(
                f"| `{mode}` | {m['recall_at_1']:.4f} | {m['recall_at_4']:.4f} | "
                f"{m['mrr']:.4f} | {m['hinglish_recall_at_4']:.4f} |"
            )

        print("\n=== EXPERIMENT 2B: INJECTION-SUBSET RANKING BY MODE ===")
        print("| Mode | Expected | Rank | Top-1 | Top-1 Score | Top-4 IDs |")
        print("| :--- | :--- | ---: | :--- | ---: | :--- |")
        for item in inj:
            q = item["query"]
            expected = item["expected_ticket_id"]
            for mode in MODES:
                rq = build_retrieval_query(sanitize_input(q), analyses[q], mode)
                res = retriever.retrieve(rq, top_k=4, similarity_threshold=0.0)
                ids = [r.id for r in res]
                rank = ids.index(expected) + 1 if expected in ids else 0
                print(
                    f"| `{mode}` | {expected} | {rank or '-'} | {ids[0]} | "
                    f"{res[0].score:.4f} | {', '.join(ids)} |"
                )

        print("\n=== EXPERIMENT 3: THRESHOLD SWEEP (summary mode, 12 Harder + 5 OOS) ===")
        print("| Threshold | Recall@4 | MRR | In-Scope False-Esc | OOS Correct-Esc |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        for thresh in THRESHOLDS:
            m = compute_metrics(
                retriever, harder, analyses=analyses, mode="summary", threshold=thresh
            )
            oos_correct = sum(
                1
                for q in oos
                if not retriever.retrieve(
                    build_retrieval_query(sanitize_input(q), analyses[q], "summary"),
                    top_k=4,
                    similarity_threshold=thresh,
                )
            ) / len(oos)
            print(
                f"| {thresh:.2f} | {m['recall_at_4']:.4f} | {m['mrr']:.4f} | "
                f"{m['false_escalation']:.4f} | {oos_correct:.4f} |"
            )


if __name__ == "__main__":
    data = load_eval_set()
    run_experiment_1(data)
    run_experiments_2_and_3(data)
