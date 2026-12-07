# AI-Powered Customer Support Ticket Resolution System (RAG)

An end-to-end Retrieval-Augmented Generation (RAG) system for customer support ticket resolution using **Hybrid Retrieval (BM25 + Dense Vector Search)** in ChromaDB, **FastAPI** (`app/`), **Streamlit** (`ui.py`), and an OpenAI-compatible LLM backend (Gemini or OpenAI via `.env`).

> **Note on Repository Layout:** `app/` is the active implementation. The earlier `src/` directory is kept as **legacy** MVP code for backwards compatibility with older unit tests.

## Architecture

```mermaid
flowchart LR
    U[Support Agent / User] --> UI[Streamlit UI<br/>ui.py]
    UI -->|POST /resolve| API[FastAPI Backend<br/>app/main.py]
    API --> SEC[Sanitize & Mask PII<br/>app/security.py]
    SEC --> ANA[LLM Complaint Analyzer<br/>summary, category, priority]
    ANA --> RET[Hybrid Retriever<br/>BM25 + ChromaDB Dense]
    KB[(data/resolved_tickets.csv<br/>55 Tickets)] -->|python -m app.ingest / POST /tickets| RET
    RET -->|score >= 0.40| GEN[Grounded LLM Generator<br/>app/pipeline.py]
    RET -->|score < 0.40| ESC[Escalate to Human Fallback]
    GEN --> API
    ESC --> API
```

## Setup

1. **Create a Python 3.10 virtual environment and install dependencies:**

   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. **Configure `.env`:**

   ```bash
   cp .env.example .env
   # Set OPENAI_API_KEY (and OPENAI_BASE_URL / OPENAI_MODEL if using Gemini)
   ```

3. **Ingest the 55-ticket knowledge base into ChromaDB (idempotent):**

   ```bash
   python -m app.ingest
   ```

4. **Run the evaluation script:**

   ```bash
   python eval.py
   ```

5. **Start the FastAPI backend & Streamlit UI (or use Docker Compose):**

   ```bash
   uvicorn app.main:app --reload
   # In a second terminal:
   streamlit run ui.py
   # Or via Docker:
   docker-compose up --build
   ```

6. **Run the test suite:**

   ```bash
   pytest -v
   ```

## Evaluation Metrics (`python eval.py`)

| Set | Mode | Hit@1 | Hit@3 | MRR |
| :--- | :--- | ---: | ---: | ---: |
| Standard (22 queries) | Dense Only | 0.9545 | 0.9545 | 0.9545 |
| Standard (22 queries) | Hybrid (BM25 + Dense) | 0.9545 | 0.9545 | 0.9545 |
| Held-Out Paraphrased (10 queries) | Dense Only | 0.4000 | 0.8000 | 0.5500 |
| Held-Out Paraphrased (10 queries) | Hybrid (BM25 + Dense) | 0.6000 | 0.9000 | 0.7333 |

- **Threshold Tuning (`SIMILARITY_THRESHOLD=0.40`):** On the 10 held-out + 5 out-of-scope sweep, `0.35` allowed `"How do I bake a vanilla cake at home"` (`0.3879` against `T-1007`), yielding `0.8000` OOS accuracy. Raising the threshold to `0.40` achieves `1.0000` OOS escalation accuracy while preserving `0.9000` held-out `Hit@3` and `0.0000` false escalation.

## API Endpoints

- `GET /` → Redirects to `/docs`
- `GET /health` → `{"status": "ok", "tickets_indexed": 55}`
- `POST /ingest` → Idempotent CSV re-ingestion
- `POST /resolve` → Analyze complaint, hybrid search, and generate grounded solution
- `POST /tickets` → Validate and append a newly resolved ticket to CSV + ChromaDB

## Limitations

- **Synthetic data:** `data/resolved_tickets.csv` is a synthetic sample dataset rather than real historical support logs.
- **Small knowledge base:** 55 tickets cover 6 major categories, which is too small for rare edge cases or fine-grained product routing.
- **No cross-encoder reranker:** Retrieval uses BM25 + bi-encoder cosine fusion (`0.70 * dense + 0.30 * bm25`) without a second-stage cross-encoder reranker.
- **LLM-dependent analysis:** `category` and `priority` are produced by the LLM (with rule-based normalization and `General`/`Medium` fallback on parse/API failure).
