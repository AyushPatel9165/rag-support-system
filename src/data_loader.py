"""Knowledge base loader for CSV and JSON ticket datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.schemas import TicketRecord

REQUIRED_FIELDS = {
    "ticket_id",
    "complaint",
    "resolution",
    "category",
    "product",
    "priority",
    "resolved_at",
}


def load_tickets(path: str | Path) -> list[TicketRecord]:
    """Load resolved tickets from a CSV or JSON file.

    Args:
        path: Path to the knowledge base file (.csv or .json).

    Returns:
        A list of validated TicketRecord instances.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is unsupported, required fields are missing,
            or the dataset is empty.
    """
    kb_path = Path(path)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {kb_path}")

    suffix = kb_path.suffix.lower()
    if suffix == ".csv":
        rows = _load_csv(kb_path)
    elif suffix == ".json":
        rows = _load_json(kb_path)
    else:
        raise ValueError(f"Unsupported knowledge base format: {suffix}. Use .csv or .json.")

    if not rows:
        raise ValueError(f"Knowledge base file is empty: {kb_path}")

    tickets: list[TicketRecord] = []
    for idx, row in enumerate(rows, start=1):
        missing = REQUIRED_FIELDS - set(row.keys())
        if missing:
            raise ValueError(
                f"Row {idx} in {kb_path} is missing required fields: {sorted(missing)}"
            )
        tickets.append(TicketRecord(**{k: str(row[k]).strip() for k in REQUIRED_FIELDS}))

    return tickets


def _load_csv(path: Path) -> list[dict[str, str]]:
    """Read rows from a UTF-8 CSV file."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        missing = REQUIRED_FIELDS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV file {path} is missing required columns: {sorted(missing)}"
            )
        return list(reader)


def _load_json(path: Path) -> list[dict[str, object]]:
    """Read ticket objects from a JSON array file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"JSON knowledge base {path} must contain a top-level list.")
    return data
