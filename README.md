# AI-Powered Customer Support Ticket Resolution System (RAG)

A production-style Retrieval-Augmented Generation (RAG) system that analyzes incoming customer complaints, retrieves similar resolved tickets from persistent **ChromaDB**, and generates grounded, policy-safe step-by-step resolutions using **Google Gemini** (or **OpenAI** via `.env` configuration). Includes a **FastAPI** backend and a **Streamlit** frontend.

## Architecture

```mermaid
flowchart LR
    U[Customer / Agent] --> ST[Streamlit UI<br/>app/streamlit_app.py]
    ST -->|POST /resolve| API[FastAPI Backend<br/>src/api.py]
    API --> SEC[Sanitize + Mask PII<br/>src/security.py]
    SEC --> ANA[Complaint Analyzer<br/>src/analyzer.py]
    ANA --> RET[ChromaDB Retriever<br/>all-MiniLM-L6-v2]
    KB[(data/resolved_tickets.csv<br/>65 Tickets)] -->|src/ingest.py| RET
    RET --> GEN[Grounded Generator<br/>Gemini / OpenAI]
    GEN --> API
```

## Project Structure

```text
rag-support-system/
├── data/resolved_tickets.csv     # 65 sample resolved tickets
├── src/
│   ├── config.py                 # Pydantic settings & provider switching
│   ├── security.py               # PII masking, sanitization, prompt-injection defense
│   ├── ingest.py                 # Idempotent CSV -> ChromaDB ingestion
│   ├── analyzer.py               # Strict JSON {category, priority, sentiment, summary}
│   ├── retriever.py              # Top-k ChromaDB search + threshold + category filter
│   ├── generator.py              # Grounded step-by-step resolution + escalation
│   ├── pipeline.py               # analyze -> retrieve -> generate -> format
│   └── api.py                    # FastAPI: GET /, GET /health, POST /ingest, POST /resolve
├── app/streamlit_app.py          # Streamlit agent UI
├── tests/                        # Pytest unit & integration tests
├── evaluate.py                   # Recall@k, MRR, and sample quality check
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure `.env`:**

   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY (or switch LLM_PROVIDER=openai and set OPENAI_API_KEY)
   ```

3. **Ingest the knowledge base into ChromaDB (idempotent):**

   ```bash
   python -m src.ingest
   ```

4. **Start the FastAPI backend:**

   ```bash
   uvicorn src.api:app --reload
   ```

5. **Start the Streamlit UI (in a separate terminal):**

   ```bash
   streamlit run app/streamlit_app.py
   ```

6. **Run tests & evaluation:**

   ```bash
   pytest -v
   python evaluate.py
   ```

## Example Request & Response

```bash
curl -s -X POST http://127.0.0.1:8000/resolve \
  -H "Content-Type: application/json" \
  -d '{"complaint": "My credit card was charged twice on checkout"}'
```

```json
{
  "analysis": {
    "category": "billing",
    "priority": "high",
    "sentiment": "negative",
    "summary": "Customer's credit card was charged twice during checkout."
  },
  "retrieved_tickets": [
    {
      "id": "T-1001",
      "score": 0.7812,
      "snippet": "Subject: Duplicate payment charged on checkout..."
    }
  ],
  "suggested_solution": "1. Verify duplicate authorization in payment gateway logs [T-1001]...",
  "confidence": "high",
  "confidence_score": 0.6538,
  "escalate": false
}
```

> **Confidence Score Heuristic:** `confidence_score = 0.7 * top_score + 0.3 * mean(retrieved_scores)` (or `0.0` when no tickets exceed `SIMILARITY_THRESHOLD=0.50`). This is an uncalibrated retrieval-similarity heuristic, not a probability or validated confidence score.

## Limitations

- **English-focused embeddings:** `all-MiniLM-L6-v2` is optimized for English; multilingual or code-mixed tickets would benefit from a multilingual embedding model.
- **Single-node ChromaDB:** Local `PersistentClient` is suited for small-to-medium KBs; high-concurrency production deployments should use a client/server Chroma instance or managed vector DB.
- **Keyword-based escalation check:** Escalation relies on similarity thresholding plus detecting `"escalate to human agent"` in the generated text.
