"""R&D experiment runner: E5 prefixes, model x query-mode grid, score margins, and 3-run summary variance."""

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
from src.ingest import get_chroma_collection, load_and_clean_csv
from src.pipeline import build_retrieval_query
from src.retriever import TicketRetriever
from src.security import sanitize_input

EVAL_PATH = PROJECT_ROOT / "data" / "eval_queries.json"
MODELS = [
    "all-MiniLM-L6-v2",
    "intfloat/multilingual-e5-small",
    "BAAI/bge-small-en-v1.5",
]
GRID_MODELS = [
    "all-MiniLM-L6-v2",
    "intfloat/multilingual-e5-small",
]
GRID_MODES: list[Literal["raw", "summary"]] = ["raw", "summary"]


def load_eval_set() -> dict:
    """Load the fixed evaluation dataset from data/eval_queries.json."""
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def _is_e5(model_name: str) -> bool:
    return "e5" in model_name.lower()


def ingest_with_prefix(cfg, model_name: str, embedder: SentenceTransformer) -> None:
    """Ingest KB into a temp Chroma collection, applying 'passage: ' prefix for E5."""
    rows = load_and_clean_csv(cfg.resolved_kb_path)
    docs = [r.document_text for r in rows]
    texts_to_embed = [f"passage: {d}" for d in docs] if _is_e5(model_name) else docs
    embeddings = embedder.encode(
        texts_to_embed,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    collection = get_chroma_collection(cfg)
    collection.upsert(
        ids=[r.ticket_id for r in rows],
        documents=docs,
        embeddings=embeddings,
        metadatas=[r.metadata for r in rows],
    )


def format_query_for_model(query: str, model_name: str) -> str:
    """Apply 'query: ' prefix for E5 models."""
    return f"query: {query}" if _is_e5(model_name) else query


def evaluate_config(
    retriever: TicketRetriever,
    model_name: str,
    harder: list[dict],
    oos: list[str],
    analyses: dict[str, TicketAnalysis] | None = None,
    mode: Literal["raw", "summary"] = "raw",
) -> dict[str, float]:
    """Evaluate Recall@1, Recall@4, MRR, Hinglish Recall@4, and score margins."""
    r1 = 0
    r4 = 0
    rrs: list[float] = []
    hinglish_total = 0
    hinglish_hits = 0
    correct_scores: list[float] = []
    total_docs = retriever._collection.count()

    for item in harder:
        q = item["query"]
        expected = item["expected_ticket_id"]
        base_q = (
            build_retrieval_query(sanitize_input(q), analyses[q], mode)
            if analyses is not None
            else q
        )
        model_q = format_query_for_model(base_q, model_name)

        top4 = retriever.retrieve(model_q, top_k=4, similarity_threshold=0.0)
        ids = [r.id for r in top4]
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

        all_res = retriever.retrieve(model_q, top_k=total_docs, similarity_threshold=0.0)
        expected_score = next((r.score for r in all_res if r.id == expected), 0.0)
        correct_scores.append(expected_score)

    oos_top_scores: list[float] = []
    for q in oos:
        base_q = (
            build_retrieval_query(sanitize_input(q), analyses[q], mode)
            if analyses is not None
            else q
        )
        model_q = format_query_for_model(base_q, model_name)
        top1 = retriever.retrieve(model_q, top_k=1, similarity_threshold=0.0)
        oos_top_scores.append(top1[0].score if top1 else 0.0)

    n = len(harder)
    return {
        "recall_at_1": r1 / n,
        "recall_at_4": r4 / n,
        "mrr": sum(rrs) / n,
        "hinglish_recall_at_4": hinglish_hits / hinglish_total if hinglish_total else 0.0,
        "min_correct_in_scope": min(correct_scores),
        "max_top_oos": max(oos_top_scores),
    }


def _analyze_paced(queries: list[str]) -> dict[str, TicketAnalysis]:
    """Analyze unique queries once with gentle pacing to avoid free-tier 429s."""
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
    print(f"  analyzed {len(unique)} queries (fallbacks={fallbacks})", flush=True)
    return cache


def main() -> None:
    """Run Experiment 1 (with E5 prefixes), Model x Query-Mode Grid, and 3x Summary Runs."""
    eval_data = load_eval_set()
    harder = eval_data["harder_in_scope"]
    oos = eval_data["out_of_scope"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        embedders: dict[str, SentenceTransformer] = {}
        retrievers: dict[str, TicketRetriever] = {}
        for idx, model_name in enumerate(MODELS):
            cfg = get_settings().model_copy(
                update={
                    "embed_model": model_name,
                    "chroma_dir": str(Path(tmpdir) / f"chroma_{idx}"),
                    "chroma_collection": f"exp_{idx}",
                }
            )
            emb = SentenceTransformer(model_name)
            ingest_with_prefix(cfg, model_name, emb)
            embedders[model_name] = emb
            retrievers[model_name] = TicketRetriever(settings=cfg, embedder=emb)

        print("\n=== EXPERIMENT 1 (E5 WITH 'query:' / 'passage:' PREFIXES) ===")
        print("| Embedding Model | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for model_name in MODELS:
            m = evaluate_config(retrievers[model_name], model_name, harder, oos)
            print(
                f"| `{model_name}` | {m['recall_at_1']:.4f} | {m['recall_at_4']:.4f} | "
                f"{m['mrr']:.4f} | {m['hinglish_recall_at_4']:.4f} | "
                f"{m['min_correct_in_scope']:.4f} | {m['max_top_oos']:.4f} |"
            )

        all_queries = [x["query"] for x in harder] + oos
        print("\nRunning 3 independent Gemini analyzer passes for summary-mode variance...")
        runs: list[dict[str, TicketAnalysis]] = []
        for r_idx in range(1, 4):
            print(f"Pass {r_idx}/3:", flush=True)
            runs.append(_analyze_paced(all_queries))

        print("\n=== MODEL x QUERY-MODE GRID (Run 1 for summary, raw=deterministic) ===")
        print("| Model | Mode | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for model_name in GRID_MODELS:
            for mode in GRID_MODES:
                m = evaluate_config(
                    retrievers[model_name],
                    model_name,
                    harder,
                    oos,
                    analyses=runs[0],
                    mode=mode,
                )
                print(
                    f"| `{model_name}` | `{mode}` | {m['recall_at_1']:.4f} | {m['recall_at_4']:.4f} | "
                    f"{m['mrr']:.4f} | {m['hinglish_recall_at_4']:.4f} | "
                    f"{m['min_correct_in_scope']:.4f} | {m['max_top_oos']:.4f} |"
                )

        print("\n=== SUMMARY-MODE 3-RUN VARIANCE (`all-MiniLM-L6-v2` + `summary`) ===")
        print("| Run | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        run_metrics: list[dict[str, float]] = []
        for idx, analyses in enumerate(runs, start=1):
            m = evaluate_config(
                retrievers["all-MiniLM-L6-v2"],
                "all-MiniLM-L6-v2",
                harder,
                oos,
                analyses=analyses,
                mode="summary",
            )
            run_metrics.append(m)
            print(
                f"| Run {idx} | {m['recall_at_1']:.4f} | {m['recall_at_4']:.4f} | "
                f"{m['mrr']:.4f} | {m['hinglish_recall_at_4']:.4f} | "
                f"{m['min_correct_in_scope']:.4f} | {m['max_top_oos']:.4f} |"
            )

        print("\n=== SUMMARY-MODE MEAN & RANGE (3 RUNS) ===")
        print("| Metric | Mean | Min | Max |")
        print("| :--- | ---: | ---: | ---: |")
        for key, label in (
            ("recall_at_1", "Recall@1"),
            ("recall_at_4", "Recall@4"),
            ("mrr", "MRR"),
            ("hinglish_recall_at_4", "Hinglish R@4"),
            ("min_correct_in_scope", "Min Correct In-Scope"),
            ("max_top_oos", "Max Top OOS"),
        ):
            vals = [rm[key] for rm in run_metrics]
            print(f"| {label} | {sum(vals)/len(vals):.4f} | {min(vals):.4f} | {max(vals):.4f} |")


if __name__ == "__main__":
    main()
