"""Evaluation script computing Recall@k, MRR, and sample answer quality checks."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.ingest import get_chroma_collection, ingest_tickets
from src.pipeline import SupportRAGPipeline
from src.retriever import TicketRetriever

logging.basicConfig(level=logging.WARNING)

EVAL_QUERIES: list[tuple[str, str]] = [
    ("My credit card was charged twice on checkout", "T-1001"),
    ("UPI payment debited from bank but order failed", "T-1002"),
    ("Need a GST tax invoice PDF for my business order", "T-1003"),
    ("My refund was approved 10 days ago but still not in bank", "T-1008"),
    ("Refund went to store wallet instead of my credit card", "T-1009"),
    ("Not receiving SMS OTP on my mobile when logging in", "T-1015"),
    ("Account locked after too many wrong password attempts", "T-1016"),
    ("Lost my phone with authenticator 2FA app", "T-1018"),
    ("Package delayed 3 days with no tracking updates", "T-1022"),
    ("Order marked delivered at front door but nothing arrived", "T-1024"),
    ("Ceramic coffee mug arrived broken and shattered", "T-1029"),
    ("Received blue shirt instead of black jacket I ordered", "T-1035"),
    ("Cancel button is disabled 10 minutes after placing order", "T-1041"),
    ("Promo code SAVE20 did not apply discount at checkout", "T-1046"),
    ("Mobile app crashes when tapping Proceed to Pay", "T-1052"),
    ("Monthly Pro subscription billed again after I cancelled", "T-1058"),
]


def evaluate_retrieval(k: int = 4) -> tuple[float, float]:
    """Compute Recall@k and Mean Reciprocal Rank (MRR) over EVAL_QUERIES."""
    settings = get_settings()
    collection = get_chroma_collection(settings)
    if collection.count() == 0:
        ingest_tickets(settings=settings)

    retriever = TicketRetriever(settings=settings)
    hits = 0
    reciprocal_ranks: list[float] = []

    print(f"Evaluating retrieval on {len(EVAL_QUERIES)} queries (k={k})...\n")
    print("| Query | Expected | Top-K IDs | Rank | Hit |")
    print("| :--- | :--- | :--- | ---: | :---: |")

    for query, expected_id in EVAL_QUERIES:
        results = retriever.retrieve(query, top_k=k, similarity_threshold=0.0)
        ids = [r.id for r in results]
        if expected_id in ids:
            rank = ids.index(expected_id) + 1
            hits += 1
            rr = 1.0 / rank
            hit_str = "YES"
        else:
            rank = 0
            rr = 0.0
            hit_str = "NO"
        reciprocal_ranks.append(rr)
        print(f"| {query[:45]} | {expected_id} | {', '.join(ids)} | {rank or '-'} | {hit_str} |")

    recall_at_k = hits / len(EVAL_QUERIES)
    mrr = sum(reciprocal_ranks) / len(EVAL_QUERIES)
    print(f"\nRecall@{k}: {recall_at_k:.4f} ({hits}/{len(EVAL_QUERIES)})")
    print(f"MRR@{k}:    {mrr:.4f}")
    return recall_at_k, mrr


def check_sample_answer_quality() -> None:
    """Run one in-scope and one out-of-scope pipeline check if an API key is configured."""
    settings = get_settings()
    api_key, _, _ = settings.get_llm_credentials()
    if not api_key or api_key.startswith("PASTE_"):
        print("\nSkipping live LLM answer-quality check (no API key configured).")
        return

    pipeline = SupportRAGPipeline(settings=settings)
    in_scope = pipeline.run("My credit card was charged twice on checkout")
    out_of_scope = pipeline.run("I want to adopt a golden retriever puppy")

    print("\n--- Sample Answer Quality Check ---")
    print(
        f"In-scope  -> category={in_scope.analysis.category}, "
        f"confidence={in_scope.confidence}, escalate={in_scope.escalate}, "
        f"citations={[t.id for t in in_scope.retrieved_tickets]}"
    )
    print(f"Solution preview: {in_scope.suggested_solution[:240]}...")
    print(
        f"Out-of-scope -> confidence={out_of_scope.confidence}, "
        f"escalate={out_of_scope.escalate}"
    )


if __name__ == "__main__":
    evaluate_retrieval(k=4)
    check_sample_answer_quality()
