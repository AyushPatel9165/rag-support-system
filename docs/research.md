# R&D & Design Notes — RAG Customer Support Ticket Resolution System

## 1. System Design & Pipeline
The system implements a four-stage Retrieval-Augmented Generation (RAG) pipeline:
1. **Analyze (`src/analyzer.py`)**: Classifies an incoming complaint into strict JSON (`category`, `priority`, `sentiment`, `summary`) validated via Pydantic, retrying once on parse/validation failure before falling back to safe defaults.
2. **Retrieve (`src/retriever.py`)**: Embeds the query with `all-MiniLM-L6-v2` (L2-normalized) and queries persistent ChromaDB (`hnsw:space="cosine"`), converting distance to similarity (`1 - distance`) and filtering by `SIMILARITY_THRESHOLD`.
3. **Generate (`src/generator.py`)**: Constructs a grounded prompt using only retrieved tickets, citing ticket IDs and never inventing policies. If no tickets pass the threshold, it short-circuits to `"escalate to human agent"`.
4. **Format (`src/pipeline.py`)**: Returns structured JSON (`analysis`, `retrieved_tickets`, `suggested_solution`, `confidence`, `confidence_score`, `escalate`).

## 2. Key Design Choices
- **Embedding Scope (`src/ingest.py`)**: Only `subject + description` is embedded, while `resolution` is stored in metadata. This prevents solution-text leakage from biasing query-to-complaint similarity.
- **Idempotent Ingestion (`src/ingest.py`)**: Deduplicates `ticket_id`s from CSV and uses ChromaDB `collection.upsert(...)` so re-running ingestion never creates duplicate records.
- **Similarity Threshold (`0.35` → `0.50`)**: Raising `SIMILARITY_THRESHOLD` to `0.50` filters out tangential matches (`~0.43–0.46`) and routes out-of-domain queries cleanly to human escalation without calling the LLM.
- **Confidence Score (`confidence_score`)**: Computed as `0.7 * top_score + 0.3 * mean(retrieved_scores)` (or `0.0` if no tickets match). This is an **uncalibrated retrieval-similarity heuristic** for ranking/triage display—not a calibrated probability or validated confidence measure.
- **Security & Privacy (`src/security.py`)**: Masks emails, phone numbers, and card-like digit sequences before sending prompts to the LLM; escapes `<` and `>` delimiters inside untrusted text; and keeps application logs free of complaint text.

## 3. Limitations
- `all-MiniLM-L6-v2` is English-centric; non-English or code-mixed queries require a multilingual embedding model.
- Local `chromadb.PersistentClient` is single-node and not intended for high-concurrency multi-worker writes.
- `confidence_score` and `SIMILARITY_THRESHOLD=0.50` are heuristic and have not been calibrated with Platt scaling or isotonic regression on production ticket outcomes.

## 4. Sources Consulted
- Installed Python package APIs in the workspace (`fastapi`, `chromadb`, `sentence-transformers`, `openai`, `pydantic`, `pydantic-settings`, `streamlit`, `pytest`, `ruff`) and the `sentence-transformers/all-MiniLM-L6-v2` model card/identifier.
- No external web documentation or third-party articles were consulted during this audit.
