"""Interactive CLI runner for the Customer Support Ticket Resolution RAG system."""

from __future__ import annotations

import sys

from src.api import build_pipeline


def main() -> int:
    """Prompt user for a complaint, run the RAG pipeline, and print results."""
    print("Loading knowledge base and embedding model...")
    pipeline = build_pipeline()
    print(f"Ready! Indexed {pipeline.vector_store.size} tickets.\n")

    try:
        complaint = input("Enter customer complaint: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        return 0

    if not complaint:
        print("Error: Complaint cannot be empty.", file=sys.stderr)
        return 1

    try:
        result = pipeline.resolve(complaint)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error resolving complaint: {exc}", file=sys.stderr)
        return 1

    print("\n--- Resolution ---")
    print(result.answer)
    print("\n--- Metadata ---")
    print(f"Sources: {', '.join(result.sources) if result.sources else 'None'}")
    print(f"Confidence: {result.confidence}")
    print(f"Needs human review: {result.needs_human_review}")
    print(f"Latency: {result.latency_ms:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
