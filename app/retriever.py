"""Hybrid retriever combining ChromaDB dense vector search and BM25 lexical scoring."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from app.config import AppSettings, get_app_settings
from app.ingest import TicketRow, get_chroma_collection, load_kb_rows
from app.security import sanitize_input

logger = logging.getLogger(__name__)

# A ticket must have at least this dense (semantic) similarity to be returned.
# Stops unrelated queries from passing only because BM25 (divide-by-max) always
# gives the best lexical match a score of 1.0.
DENSE_MIN_SCORE = float(os.getenv("DENSE_MIN_SCORE", "0.30"))

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def truncate_at_word_boundary(text: str, max_length: int = 320) -> str:
    """Truncate text cleanly at a word boundary and append '...'."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_length:
        return normalized
    cutoff = normalized[:max_length].rsplit(" ", 1)[0] or normalized[:max_length]
    return f"{cutoff}..."


class BM25Index:
    """Lightweight pure-Python BM25Okapi index over support ticket texts."""

    def __init__(self, rows: list[TicketRow], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._rows = rows
        self._doc_tokens = [_tokenize(r.bm25_text) for r in rows]
        self._doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0

        df: Counter[str] = Counter()
        for freq in self._doc_freqs:
            df.update(freq.keys())
        n_docs = len(rows)
        self._idf = {
            term: math.log((n_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score_all(self, query: str) -> dict[str, float]:
        """Return normalized BM25 scores in [0.0, 1.0] keyed by ticket_id."""
        q_tokens = _tokenize(query)
        if not q_tokens or not self._rows:
            return {}

        raw_scores: dict[str, float] = {}
        for row, freq, dl in zip(self._rows, self._doc_freqs, self._doc_lens, strict=True):
            total = 0.0
            for term in q_tokens:
                if term not in freq:
                    continue
                idf = self._idf.get(term, 0.0)
                tf = freq[term]
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avgdl))
                total += idf * ((tf * (self._k1 + 1.0)) / denom)
            if total > 0.0:
                raw_scores[row.ticket_id] = total

        max_score = max(raw_scores.values(), default=0.0)
        if max_score <= 0.0:
            return {}
        return {tid: round(val / max_score, 4) for tid, val in raw_scores.items()}


class RetrievedTicket(BaseModel):
    """Retrieved ticket with hybrid, dense, and BM25 scores."""

    id: str
    score: float
    dense_score: float
    bm25_score: float
    category: str
    priority: str
    snippet: str
    resolution: str


class HybridRetriever:
    """Retrieves support tickets using hybrid (BM25 + dense vector) scoring."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        embedder: SentenceTransformer | None = None,
        collection: Any | None = None,
        rows: list[TicketRow] | None = None,
    ) -> None:
        self.settings = settings or get_app_settings()
        self._embedder = embedder or SentenceTransformer(self.settings.embed_model)
        self._collection = collection or get_chroma_collection(self.settings)
        self._rows = rows if rows is not None else load_kb_rows(self.settings.kb_path)
        self._rows_by_id = {r.ticket_id: r for r in self._rows}
        self._bm25 = BM25Index(self._rows)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        category_filter: str | None = None,
        use_hybrid: bool = True,
        dense_min_score: float | None = None,
    ) -> list[RetrievedTicket]:
        """Search ChromaDB + BM25, fuse scores, and filter by threshold and dense floor."""
        cleaned = sanitize_input(query, max_length=self.settings.max_complaint_length)
        k = top_k if top_k is not None else self.settings.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.settings.similarity_threshold
        )
        dense_floor = dense_min_score if dense_min_score is not None else DENSE_MIN_SCORE

        total_docs = self._collection.count()
        if total_docs == 0:
            logger.warning("ChromaDB collection is empty. Run `python -m app.ingest`.")
            return []

        query_embedding = self._embedder.encode(
            [cleaned],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        # Fetch a wider candidate pool so BM25 + dense fusion can re-rank cleanly
        candidate_k = min(max(k * 3, 12), total_docs)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": query_embedding,
            "n_results": candidate_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if category_filter and category_filter.strip().lower() != "all":
            query_kwargs["where"] = {"category": category_filter.strip()}

        raw = self._collection.query(**query_kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        dense_scores: dict[str, tuple[float, str, dict[str, Any]]] = {}
        for tid, doc, meta, dist in zip(ids, docs, metas, distances, strict=True):
            d_score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            dense_scores[str(tid)] = (d_score, str(doc), dict(meta or {}))

        bm25_scores = self._bm25.score_all(cleaned) if use_hybrid else {}
        alpha = self.settings.hybrid_alpha if use_hybrid else 1.0

        candidates: list[RetrievedTicket] = []
        for tid, (d_score, doc, meta) in dense_scores.items():
            if d_score < dense_floor:
                continue
            b_score = bm25_scores.get(tid, 0.0)
            combined = round(alpha * d_score + (1.0 - alpha) * b_score, 4)
            if combined < threshold:
                continue
            resolution = str(meta.get("resolution", ""))
            snippet = truncate_at_word_boundary(f"{doc} | Resolution: {resolution}")
            candidates.append(
                RetrievedTicket(
                    id=tid,
                    score=combined,
                    dense_score=d_score,
                    bm25_score=b_score,
                    category=str(meta.get("category", "General")),
                    priority=str(meta.get("priority", "Medium")),
                    snippet=snippet,
                    resolution=resolution,
                )
            )

        candidates.sort(key=lambda t: (-t.score, t.id))
        return candidates[:k]
