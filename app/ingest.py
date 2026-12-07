"""Idempotent knowledge base ingestion into persistent ChromaDB (`python -m app.ingest`)."""

from __future__ import annotations

import csv
import datetime
import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import AppSettings, get_app_settings

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "ticket_id",
    "complaint",
    "resolution",
    "category",
    "product",
    "priority",
    "resolved_at",
}


@dataclass(frozen=True)
class TicketRow:
    """Cleaned resolved ticket row."""

    ticket_id: str
    complaint: str
    resolution: str
    category: str
    product: str
    priority: str
    resolved_at: str

    @property
    def document_text(self) -> str:
        """Text embedded into the vector index."""
        return f"Complaint: {self.complaint}"

    @property
    def bm25_text(self) -> str:
        """Text indexed for lexical BM25 matching."""
        return f"{self.complaint} {self.category} {self.product}"

    @property
    def metadata(self) -> dict[str, str]:
        """Metadata stored alongside the vector."""
        return {
            "ticket_id": self.ticket_id,
            "complaint": self.complaint,
            "resolution": self.resolution,
            "category": self.category,
            "product": self.product,
            "priority": self.priority,
            "resolved_at": self.resolved_at,
        }


def load_kb_rows(csv_path: Path) -> list[TicketRow]:
    """Load and deduplicate ticket rows from CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge base CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty: {csv_path}")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        deduped: dict[str, TicketRow] = {}
        for row in reader:
            tid = (row.get("ticket_id") or "").strip()
            complaint = (row.get("complaint") or "").strip()
            resolution = (row.get("resolution") or "").strip()
            if not tid or not complaint or not resolution:
                continue
            deduped[tid] = TicketRow(
                ticket_id=tid,
                complaint=complaint,
                resolution=resolution,
                category=(row.get("category") or "General").strip(),
                product=(row.get("product") or "General").strip(),
                priority=(row.get("priority") or "Medium").strip(),
                resolved_at=(row.get("resolved_at") or "unknown").strip(),
            )

    if not deduped:
        raise ValueError(f"No valid tickets found in {csv_path}")
    return list(deduped.values())


def get_chroma_collection(settings: AppSettings) -> chromadb.Collection:
    """Open or create the persistent ChromaDB cosine collection."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_kb(
    settings: AppSettings | None = None,
    embedder: SentenceTransformer | None = None,
) -> dict[str, int]:
    """Upsert all KB rows into ChromaDB idempotently."""
    cfg = settings or get_app_settings()
    rows = load_kb_rows(cfg.kb_path)
    model = embedder or SentenceTransformer(cfg.embed_model)

    documents = [r.document_text for r in rows]
    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    collection = get_chroma_collection(cfg)
    collection.upsert(
        ids=[r.ticket_id for r in rows],
        documents=documents,
        embeddings=embeddings,
        metadatas=[r.metadata for r in rows],
    )
    total = collection.count()
    logger.info("Ingested %d tickets into '%s' (total=%d).", len(rows), cfg.chroma_collection, total)
    return {"loaded": len(rows), "upserted": len(rows), "collection_total": total}


def append_and_index_ticket(
    ticket: TicketRow,
    settings: AppSettings | None = None,
    embedder: SentenceTransformer | None = None,
) -> int:
    """Append a new ticket to the KB CSV and upsert it into ChromaDB.

    Raises:
        ValueError: If ticket_id already exists in the KB.
    """
    cfg = settings or get_app_settings()
    existing = load_kb_rows(cfg.kb_path)
    if any(r.ticket_id == ticket.ticket_id for r in existing):
        raise ValueError(f"Ticket ID '{ticket.ticket_id}' already exists.")

    resolved_at = ticket.resolved_at or datetime.date.today().isoformat()
    row_to_write = TicketRow(
        ticket_id=ticket.ticket_id,
        complaint=ticket.complaint,
        resolution=ticket.resolution,
        category=ticket.category,
        product=ticket.product,
        priority=ticket.priority,
        resolved_at=resolved_at,
    )

    needs_newline = False
    if cfg.kb_path.stat().st_size > 0:
        with cfg.kb_path.open("rb") as rb:
            rb.seek(-1, 2)
            needs_newline = rb.read(1) != b"\n"

    with cfg.kb_path.open("a", encoding="utf-8", newline="") as handle:
        if needs_newline:
            handle.write("\n")
        writer = csv.writer(handle)
        writer.writerow([
            row_to_write.ticket_id,
            row_to_write.complaint,
            row_to_write.resolution,
            row_to_write.category,
            row_to_write.product,
            row_to_write.priority,
            row_to_write.resolved_at,
        ])

    model = embedder or SentenceTransformer(cfg.embed_model)
    emb = model.encode(
        [row_to_write.document_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    collection = get_chroma_collection(cfg)
    collection.upsert(
        ids=[row_to_write.ticket_id],
        documents=[row_to_write.document_text],
        embeddings=emb,
        metadatas=[row_to_write.metadata],
    )
    return collection.count()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = ingest_kb()
    logger.info("Ingestion summary: %s", result)
