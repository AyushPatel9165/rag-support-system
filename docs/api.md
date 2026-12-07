# API Reference (`app/main.py`)

Base URL (local): `http://127.0.0.1:8000` (Swagger UI at `/docs`).

## `GET /health`

Returns service status and the number of vectors currently indexed in ChromaDB.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "tickets_indexed": 55
}
```

## `POST /resolve`

Analyzes a customer complaint, runs hybrid retrieval (`BM25 + Dense`), and generates a grounded resolution or escalates to a human agent.

**Request Body:**
```json
{
  "complaint": "Money left my bank account twice for a single purchase",
  "top_k": 4,
  "category": "Billing"
}
```
- `complaint` (`str`, required, `min_length=1`, max `4000` chars after sanitization)
- `top_k` (`int | null`, optional, `1..20`, defaults to `TOP_K=4`)
- `category` (`str | null`, optional metadata filter)

**Error Responses:**
- `422`: Empty or overly long complaint
- `502`: Upstream LLM provider error (`OpenAIError`)
- `503`: Pipeline not initialized
- `504`: LLM request timed out (`APITimeoutError`)

## `POST /tickets`

Appends a newly resolved ticket to `data/resolved_tickets.csv`, upserts its embedding into ChromaDB, and refreshes the in-memory `BM25Index`.

**Request Body:**
```json
{
  "ticket_id": "T-1056",
  "complaint": "Unable to download GST invoice from order history.",
  "resolution": "Regenerated PDF invoice and sent download link via email.",
  "category": "Billing",
  "product": "Web Portal",
  "priority": "Low",
  "resolved_at": "2026-12-07"
}
```
- `priority`: must match `^(Low|Medium|High)$`
- **Status Codes:** `201 Created`, `409 Conflict` (duplicate `ticket_id`), `422 Unprocessable Entity` (validation error)

## `POST /ingest`

Triggers idempotent ingestion of `data/resolved_tickets.csv` into ChromaDB and refreshes the active `HybridRetriever` index.

**Response (`200 OK`):**
```json
{
  "loaded": 55,
  "upserted": 55,
  "collection_total": 55
}
```
- **Error Responses:** `404` (CSV missing), `422` (invalid CSV schema/empty), `500` (ingestion failure).
