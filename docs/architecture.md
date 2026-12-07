# System Architecture

## Overview

The active application lives in `app/` with a Streamlit frontend in `ui.py` and an offline benchmark in `eval.py`. (`src/` is legacy and kept only for backward compatibility with older tests.)

```mermaid
flowchart LR
    U[Streamlit UI<br/>ui.py] -->|POST /resolve| API[FastAPI<br/>app/main.py]
    API --> SEC[Sanitize & PII Mask<br/>app/security.py]
    SEC --> ANA[Analyze Complaint<br/>LLM + TicketAnalysis]
    ANA --> RET[HybridRetriever<br/>app/retriever.py]
    RET -->|Dense Cosine| CHROMA[(ChromaDB<br/>chroma_db_app)]
    RET -->|Lexical BM25Okapi| CSV[(data/resolved_tickets.csv)]
    RET -->|Top-K >= 0.40| GEN[Grounded Generation<br/>OpenAI-compatible LLM]
    RET -->|Score < 0.40 or empty| ESC[Escalate to Human]
```

## Components

| Module | Responsibility |
| :--- | :--- |
| `app/config.py` | Loads `AppSettings` from environment variables via `python-dotenv` (`similarity_threshold=0.40`, `hybrid_alpha=0.70`, `top_k=4`, `max_complaint_length=4000`). |
| `app/ingest.py` | `load_kb_rows()`, idempotent `ingest_kb()` into ChromaDB (`hnsw:space=cosine`), and `append_and_index_ticket()` for live `POST /tickets` updates. |
| `app/retriever.py` | `HybridRetriever` combining ChromaDB dense cosine similarity (`1 - distance`) and pure-Python `BM25Index` normalized to `[0, 1]`. |
| `app/pipeline.py` | `SupportPipeline`: `analyze()` -> `retrieve()` -> `generate_solution()`, with Pydantic schema validation and rule fallbacks. |
| `app/security.py` | `sanitize_input()` (empty/length checks), `mask_pii()` (email, phone, 13–19 digit card redaction), and `escape_prompt_delimiters()`. |
| `app/main.py` | FastAPI lifespan initialization, CORS middleware, `/health`, `/ingest`, `/tickets`, and `/resolve`. |
| `ui.py` | Streamlit interface calling `/health` and `/resolve` with `top_k` and optional `category` filtering. |

## Hybrid Scoring & Escalation

- **Hybrid score:** `alpha * dense_score + (1 - alpha) * bm25_score` (`alpha = 0.70` default).
- **Thresholding:** Candidates with `hybrid_score < similarity_threshold` (`0.40`) are filtered out. If no tickets remain, `escalate=True` and `confidence="low"` are returned without calling the generation LLM.
- **Confidence tiers (`_derive_confidence`):**
  - `high`: top hybrid score `>= 0.65`
  - `medium`: top hybrid score `>= similarity_threshold` (`0.40`)
  - `low`: empty results or below threshold
- **Category & Priority:** Produced by the LLM in `SupportPipeline.analyze()` (`_ANALYZE_PROMPT`, validated by `TicketAnalysis`), with `.capitalize()` normalization on `priority` and a rule fallback (`category="General"`, `priority="Medium"`) if the LLM call or JSON parse fails.
