"""Idempotent CSV ingestion into persistent ChromaDB."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "ticket_id",
    "subject",
    "description",
    "category",
    "priority",
    "resolution",
    "resolved_date",
}


@dataclass(frozen=True)
class TicketRow:
    """Cleaned ticket record parsed from CSV."""

    ticket_id: str
    subject: str
    description: str
    category: str
    priority: str
    resolution: str
    resolved_date: str

    @property
    def document_text(self) -> str:
        """Combined text used for embedding."""
        return f"Subject: {self.subject}\nDescription: {self.description}"

    @property
    def metadata(self) -> dict[str, str]:
        """Metadata stored alongside the embedding in ChromaDB."""
        return {
            "ticket_id": self.ticket_id,
            "subject": self.subject,
            "category": self.category,
            "priority": self.priority,
            "resolution": self.resolution,
            "resolved_date": self.resolved_date,
        }


def load_and_clean_csv(csv_path: Path) -> list[TicketRow]:
    """Load tickets from CSV, handling missing values and duplicate ticket_ids.

    Rows missing ticket_id or both subject and description are skipped.
    Duplicate ticket_ids keep the latest occurrence so ingestion is deterministic.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge base CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty: {csv_path}")
        missing_cols = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(
                f"CSV file {csv_path} missing required columns: {sorted(missing_cols)}"
            )

        deduped: dict[str, TicketRow] = {}
        skipped = 0
        for row in reader:
            ticket_id = (row.get("ticket_id") or "").strip()
            subject = (row.get("subject") or "").strip()
            description = (row.get("description") or "").strip()
            resolution = (row.get("resolution") or "").strip()
            if not ticket_id or (not subject and not description) or not resolution:
                skipped += 1
                continue

            category = (row.get("category") or "general").strip().lower()
            priority = (row.get("priority") or "medium").strip().lower()
            resolved_date = (row.get("resolved_date") or "unknown").strip()

            deduped[ticket_id] = TicketRow(
                ticket_id=ticket_id,
                subject=subject or description[:80],
                description=description or subject,
                category=category,
                priority=priority,
                resolution=resolution,
                resolved_date=resolved_date,
            )

    if skipped:
        logger.warning("Skipped %d malformed/incomplete rows from %s", skipped, csv_path)
    if not deduped:
        raise ValueError(f"No valid tickets found in {csv_path}")

    return list(deduped.values())


def get_chroma_collection(settings: Settings) -> chromadb.Collection:
    """Open or create the persistent ChromaDB cosine-similarity collection."""
    chroma_dir = settings.resolved_chroma_dir
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_tickets(
    settings: Settings | None = None,
    embedder: SentenceTransformer | None = None,
) -> dict[str, int]:
    """Ingest cleaned CSV tickets into ChromaDB idempotently via upsert.

    Returns:
        Summary counts: {"loaded": N, "upserted": N, "collection_total": M}.
    """
    cfg = settings or get_settings()
    rows = load_and_clean_csv(cfg.resolved_kb_path)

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
    logger.info(
        "Ingested %d tickets into ChromaDB collection '%s' (total=%d).",
        len(rows),
        cfg.chroma_collection,
        total,
    )
    return {
        "loaded": len(rows),
        "upserted": len(rows),
        "collection_total": total,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    summary = ingest_tickets()
    logger.info("Ingestion complete: %s", summary)
