"""ChromaDB retriever with top-k search, similarity thresholding, and category filtering."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingest import get_chroma_collection
from src.security import sanitize_input

logger = logging.getLogger(__name__)


def truncate_at_word_boundary(text: str, max_length: int = 360) -> str:
    """Truncate text at a word boundary without cutting mid-word, appending '...'."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_length:
        return normalized
    cutoff = normalized[:max_length].rsplit(" ", 1)[0]
    if not cutoff:
        cutoff = normalized[:max_length]
    return f"{cutoff}..."


class RetrievedTicket(BaseModel):
    """A retrieved resolved ticket with similarity score and snippet."""

    id: str
    score: float
    snippet: str
    category: str
    priority: str
    resolution: str


class TicketRetriever:
    """Retrieves similar resolved tickets from persistent ChromaDB."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: SentenceTransformer | None = None,
        collection: Any | None = None,
    ) -> None:
        """Initialize retriever with SentenceTransformer and ChromaDB collection."""
        self.settings = settings or get_settings()
        self._embedder = embedder or SentenceTransformer(self.settings.embed_model)
        self._collection = collection or get_chroma_collection(self.settings)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        category_filter: str | None = None,
    ) -> list[RetrievedTicket]:
        """Search ChromaDB for similar tickets above the similarity threshold."""
        cleaned = sanitize_input(query)
        k = top_k if top_k is not None else self.settings.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.settings.similarity_threshold
        )

        total_docs = self._collection.count()
        if total_docs == 0:
            logger.warning("ChromaDB collection is empty. Run ingestion first.")
            return []

        n_results = max(1, min(k, total_docs))
        query_embedding = self._embedder.encode(
            [cleaned],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        query_kwargs: dict[str, Any] = {
            "query_embeddings": query_embedding,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if category_filter and category_filter.strip().lower() != "general":
            query_kwargs["where"] = {"category": category_filter.strip().lower()}

        raw = self._collection.query(**query_kwargs)
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results_by_id: dict[str, RetrievedTicket] = {}
        for tid, doc, meta, dist in zip(ids, docs, metas, distances, strict=True):
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            if score < threshold:
                continue
            meta_dict = meta or {}
            snippet = f"{doc} | Resolution: {meta_dict.get('resolution', '')}"
            ticket = RetrievedTicket(
                id=str(tid),
                score=score,
                snippet=truncate_at_word_boundary(snippet, max_length=360),
                category=str(meta_dict.get("category", "general")),
                priority=str(meta_dict.get("priority", "medium")),
                resolution=str(meta_dict.get("resolution", "")),
            )
            existing = results_by_id.get(ticket.id)
            if existing is None or ticket.score > existing.score:
                results_by_id[ticket.id] = ticket

        return sorted(results_by_id.values(), key=lambda ticket: (-ticket.score, ticket.id))
