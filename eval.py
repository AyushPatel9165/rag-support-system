"""Evaluation script: standard + held-out paraphrased queries, OOS escalation, and threshold sweep."""

from __future__ import annotations

import logging

from app.config import get_app_settings
from app.ingest import get_chroma_collection, ingest_kb
from app.retriever import HybridRetriever

logging.basicConfig(level=logging.WARNING)

STANDARD_QUERIES: list[tuple[str, str]] = [
    ("My payment was deducted twice for the same order", "T-1001"),
    ("Charged twice on credit card when UPI timed out", "T-1002"),
    ("Need GST tax invoice PDF with company billing details", "T-1028"),
    ("Unrecognized recurring $19.99 charge on monthly statement", "T-1029"),
    ("Debit card keeps getting declined despite sufficient balance", "T-1030"),
    ("Refund approved 10 days ago but money not in bank", "T-1003"),
    ("Refund went to store wallet instead of original card", "T-1004"),
    ("Returned two items but partial refund missing sales tax", "T-1046"),
    ("Warehouse received my return 5 days ago, no refund yet", "T-1047"),
    ("Cancelled order before dispatch 6 days ago, refund still processing", "T-1049"),
    ("Not receiving OTP on registered mobile number for login", "T-1005"),
    ("Login fails with invalid session or expired OTP", "T-1006"),
    ("Lost phone with two-factor authenticator app", "T-1031"),
    ("Password reset email link says expired immediately", "T-1032"),
    ("Google sign-in redirects back to login in endless loop", "T-1033"),
    ("Order delayed two days with no tracking update", "T-1011"),
    ("Express 24-hour delivery stuck in transit after 4 days", "T-1012"),
    ("Tracking shows delivered at front door but nothing arrived", "T-1034"),
    ("International shipment stuck in customs clearance for 6 days", "T-1035"),
    ("Mobile app crashes when tapping Proceed to Pay on Android", "T-1037"),
    ("Clicking Download Invoice opens 404 Not Found page", "T-1038"),
    ("Shopping cart empties automatically when refreshing browser tab", "T-1039"),
]

# 10 NEW paraphrased held-out queries avoiding exact ticket wording
HELD_OUT_PARAPHRASES: list[tuple[str, str]] = [
    ("Money left my bank account twice for a single purchase", "T-1001"),
    ("My reimbursement has not landed in my checking account yet", "T-1003"),
    ("I cannot sign in because the verification code never arrives by text", "T-1005"),
    ("The porcelain drinking cup came broken in pieces", "T-1007"),
    ("Courier dropped off the wrong garment color and size", "T-1009"),
    ("Parcel has been sitting idle with no movement since earlier this week", "T-1011"),
    ("I tried to abort my purchase right after buying, but the option is greyed out", "T-1013"),
    ("Discount voucher did not reduce the final bill at checkout", "T-1015"),
    ("My profile got blocked after entering the wrong passphrase multiple times", "T-1017"),
    ("Need to switch the drop-off location to my workplace while courier is en route", "T-1020"),
]

OUT_OF_SCOPE_QUERIES: list[str] = [
    "What is the capital of France",
    "Write a short poem about rain",
    "How do I bake a vanilla cake at home",
    "Who won the cricket world cup",
    "My pet cat is not eating food since two days",
]

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]


def evaluate_set(
    retriever: HybridRetriever,
    queries: list[tuple[str, str]],
    use_hybrid: bool,
    threshold: float = 0.0,
) -> tuple[dict[str, float], list[tuple[str, str, list[tuple[str, float]]]]]:
    """Compute Hit@1, Hit@3, MRR and return failed query details."""
    hit1 = 0
    hit3 = 0
    rrs: list[float] = []
    failures: list[tuple[str, str, list[tuple[str, float]]]] = []

    for query, expected in queries:
        results = retriever.retrieve(
            query, top_k=3, similarity_threshold=threshold, use_hybrid=use_hybrid
        )
        ids = [r.id for r in results]
        if ids and ids[0] == expected:
            hit1 += 1
        if expected in ids:
            hit3 += 1
            rrs.append(1.0 / (ids.index(expected) + 1))
        else:
            rrs.append(0.0)
            failures.append((query, expected, [(r.id, r.score) for r in results]))

    n = len(queries)
    return {"hit_at_1": hit1 / n, "hit_at_3": hit3 / n, "mrr": sum(rrs) / n}, failures


def main() -> None:
    """Run evaluation on standard (22), held-out paraphrased (10), and OOS (5) queries."""
    settings = get_app_settings()
    if get_chroma_collection(settings).count() == 0:
        ingest_kb(settings=settings)

    retriever = HybridRetriever(settings=settings)

    print("=== STANDARD SET (22 Queries, threshold=0.0) ===")
    print("| Mode | Hit@1 | Hit@3 | MRR |")
    print("| :--- | ---: | ---: | ---: |")
    for label, use_h in (("Dense Only", False), ("Hybrid (BM25 + Dense)", True)):
        m, fails = evaluate_set(retriever, STANDARD_QUERIES, use_hybrid=use_h, threshold=0.0)
        print(f"| {label} | {m['hit_at_1']:.4f} | {m['hit_at_3']:.4f} | {m['mrr']:.4f} |")
        if fails:
            print(f"\nFailed queries ({label} - Standard):")
            for q, exp, got in fails:
                print(f"  - Query: {q!r} | Expected: {exp} | Retrieved: {got}")

    print("\n=== HELD-OUT PARAPHRASED SET (10 Queries, threshold=0.0) ===")
    print("| Mode | Hit@1 | Hit@3 | MRR |")
    print("| :--- | ---: | ---: | ---: |")
    for label, use_h in (("Dense Only", False), ("Hybrid (BM25 + Dense)", True)):
        m, fails = evaluate_set(retriever, HELD_OUT_PARAPHRASES, use_hybrid=use_h, threshold=0.0)
        print(f"| {label} | {m['hit_at_1']:.4f} | {m['hit_at_3']:.4f} | {m['mrr']:.4f} |")
        if fails:
            print(f"\nFailed queries ({label} - Held-Out):")
            for q, exp, got in fails:
                print(f"  - Query: {q!r} | Expected: {exp} | Retrieved: {got}")

    print("\n=== THRESHOLD SWEEP (Hybrid: 10 Held-Out + 5 Out-of-Scope) ===")
    print("| Threshold | Held-Out Hit@3 | Held-Out False-Esc | OOS Escalation Acc |")
    print("| ---: | ---: | ---: | ---: |")
    for thresh in THRESHOLDS:
        m, _ = evaluate_set(retriever, HELD_OUT_PARAPHRASES, use_hybrid=True, threshold=thresh)
        false_esc = sum(
            1
            for q, _ in HELD_OUT_PARAPHRASES
            if not retriever.retrieve(q, top_k=3, similarity_threshold=thresh, use_hybrid=True)
        ) / len(HELD_OUT_PARAPHRASES)
        oos_acc = sum(
            1
            for q in OUT_OF_SCOPE_QUERIES
            if not retriever.retrieve(q, top_k=3, similarity_threshold=thresh, use_hybrid=True)
        ) / len(OUT_OF_SCOPE_QUERIES)
        print(f"| {thresh:.2f} | {m['hit_at_3']:.4f} | {false_esc:.4f} | {oos_acc:.4f} |")

    print("\n=== OUT-OF-SCOPE MAX HYBRID SCORES ===")
    for q in OUT_OF_SCOPE_QUERIES:
        top1 = retriever.retrieve(q, top_k=1, similarity_threshold=0.0, use_hybrid=True)
        score = top1[0].score if top1 else 0.0
        tid = top1[0].id if top1 else "-"
        print(f"  - {q!r} -> {tid} (hybrid={score:.4f})")


if __name__ == "__main__":
    main()
