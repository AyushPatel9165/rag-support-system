"""FAISS-backed in-memory vector store for resolved support tickets."""

from __future__ import annotations

import faiss
import numpy as np

from src.schemas import RetrievedTicket, TicketRecord


def format_ticket_for_embedding(ticket: TicketRecord) -> str:
    """Format a ticket record into the canonical string used for embedding."""
    return f"Complaint: {ticket.complaint} Resolution: {ticket.resolution}"


class VectorStore:
    """In-memory FAISS IndexFlatIP vector store with parallel ticket metadata."""

    def __init__(self) -> None:
        """Initialize an empty vector store."""
        self._index: faiss.IndexFlatIP | None = None
        self._tickets: list[TicketRecord] = []

    @property
    def size(self) -> int:
        """Return the number of indexed tickets."""
        return len(self._tickets)

    @property
    def categories(self) -> list[str]:
        """Return sorted unique ticket categories in the store."""
        return sorted({t.category for t in self._tickets})

    def build(self, tickets: list[TicketRecord], embeddings: np.ndarray) -> None:
        """Build the FAISS IndexFlatIP index from tickets and normalized embeddings.

        Args:
            tickets: List of TicketRecord metadata aligned with embeddings.
            embeddings: 2D float32 numpy array of shape (len(tickets), dim).

        Raises:
            ValueError: If tickets and embeddings are empty or mismatched.
        """
        if not tickets:
            raise ValueError("Cannot build vector store with an empty ticket list.")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(tickets):
            raise ValueError(
                f"Embeddings shape {embeddings.shape} does not match {len(tickets)} tickets."
            )

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self._index = index
        self._tickets = list(tickets)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[RetrievedTicket]:
        """Search for the top-K most similar tickets to a query embedding.

        Args:
            query_embedding: 2D float32 array of shape (1, dim).
            top_k: Maximum number of results to return.

        Returns:
            List of RetrievedTicket objects sorted by descending similarity score.

        Raises:
            RuntimeError: If the index has not been built yet.
        """
        if self._index is None or not self._tickets:
            raise RuntimeError("VectorStore index has not been built.")

        k = max(1, min(top_k, len(self._tickets)))
        query = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        faiss.normalize_L2(query)

        scores, indices = self._index.search(query, k)
        results: list[RetrievedTicket] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(self._tickets):
                continue
            ticket = self._tickets[idx]
            results.append(
                RetrievedTicket(
                    id=ticket.ticket_id,
                    complaint=ticket.complaint,
                    resolution=ticket.resolution,
                    category=ticket.category,
                    product=ticket.product,
                    score=round(float(score), 4),
                )
            )
        return results
