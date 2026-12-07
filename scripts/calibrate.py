"""Calibration script for evaluating in-scope vs out-of-scope similarity scores."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data_loader import load_tickets
from src.embedder import Embedder
from src.vector_store import VectorStore, format_ticket_for_embedding

IN_SCOPE_QUERIES: list[tuple[str, str]] = [
    ("EN", "My payment was deducted twice for the same order"),
    ("EN", "Refund was approved last week but money has not arrived yet"),
    ("EN", "I am not receiving OTP on my phone when logging in"),
    ("EN", "The coffee mug arrived with a cracked handle"),
    ("EN", "I received the wrong item instead of the wireless mouse I ordered"),
    ("Hinglish", "Mera payment do baar cut ho gaya but order confirm nahi hua"),
    ("Hinglish", "OTP nahi aa raha login nahi ho pa raha"),
    ("Hinglish", "Refund cancel ke baad bhi nahi aaya"),
    ("Hinglish", "Delivery bahut late ho gayi hai tracking update nahi ho raha"),
    ("Hinglish", "Promo code lagaya tha par full price charge ho gaya"),
]

OUT_OF_SCOPE_QUERIES: list[tuple[str, str]] = [
    ("EN (OOS)", "I want to buy a new car"),
    ("EN (OOS)", "What is the weather today"),
    ("Hinglish (OOS)", "Mujhe job chahiye"),
    ("EN (OOS)", "How do I bake a chocolate cake at home"),
    ("Hinglish (OOS)", "Kal cricket match kitne baje shuru hoga"),
]


def main() -> None:
    """Run retrieval calibration and print a markdown report table."""
    settings = get_settings()
    tickets = load_tickets(settings.kb_path)
    embedder = Embedder(model_name=settings.embed_model)
    embeddings = embedder.encode(
        [format_ticket_for_embedding(t) for t in tickets], normalize=True
    )

    store = VectorStore()
    store.build(tickets, embeddings)

    in_scores: list[float] = []
    out_scores: list[float] = []

    print(f"Model: `{settings.embed_model}` | KB tickets: {store.size}\n")
    print("| Scope | Lang | Query | Top-1 Ticket | Top-1 Score |")
    print("| :--- | :--- | :--- | :--- | ---: |")

    for lang, query in IN_SCOPE_QUERIES:
        top = store.search(embedder.encode_query(query, normalize=True), top_k=1)[0]
        in_scores.append(top.score)
        print(f"| In-Scope | {lang} | {query} | {top.id} | {top.score:.4f} |")

    for lang, query in OUT_OF_SCOPE_QUERIES:
        top = store.search(embedder.encode_query(query, normalize=True), top_k=1)[0]
        out_scores.append(top.score)
        print(f"| Out-of-Scope | {lang} | {query} | {top.id} | {top.score:.4f} |")

    min_in = min(in_scores)
    max_out = max(out_scores)
    midpoint = round((min_in + max_out) / 2, 2)

    print("\n### Summary")
    print(f"- `min(in-scope)`: **{min_in:.4f}**")
    print(f"- `max(out-of-scope)`: **{max_out:.4f}**")
    print(f"- Suggested `CONFIDENCE_THRESHOLD` (midpoint): **{midpoint:.2f}**")


if __name__ == "__main__":
    main()
