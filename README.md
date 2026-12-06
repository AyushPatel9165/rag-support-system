# AI-Powered Customer Support Ticket Resolution System (RAG)

A support-ticket app that searches resolved cases in **ChromaDB** and suggests a response. It uses **Google Gemini** or **OpenAI**, with a **FastAPI** backend and **Streamlit** frontend.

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

> **Confidence Score Heuristic:** `confidence_score = 0.7 * top_score + 0.3 * mean(retrieved_scores)` (or `0.0` when no tickets exceed `SIMILARITY_THRESHOLD=0.45`). This is an uncalibrated retrieval-similarity heuristic, not a probability or validated confidence score.

## Limitations

- **Evaluation results:** Experiments 1–3 use 12 harder in-scope and 5 out-of-scope queries (17 total); the full retrieval sweep uses 28 in-scope (including those 12) and 5 out-of-scope queries; injection ranking uses 3 injection-in-complaint cases. At summary threshold `0.45`, Hard-12 Recall@4 is `0.9167` and OOS correct escalation is `1.0000`; at `0.40`, the values are `1.0000` and `0.8000`.
- **Summary-mode results:** In three passes, Recall@4 was `1.0000` each time and mean MRR was `0.9398` (range `0.9028–0.9583`). Pass 1 reused cached analyzer results.
- **Retrieval defaults:** `SIMILARITY_THRESHOLD=0.45` and `RETRIEVAL_QUERY_MODE=summary`.
- **Summary-mode limitation:** 3x majority reverted (Option B rejected due to 3x latency/429 risk); single call; instability documented. `summary` mode depends on Gemini's phrasing even at `temperature=0.0` (Gemini rejects `seed`). Option A (`raw` mode) was re-tested and rejected because Hinglish (`"Mera paisa kat gaya par order confirm nahi hua"`) drops to `tickets=[]` (`confidence_score=0.0`, `escalate=True`). Near-boundary scores (`top_score - threshold < 0.05`) are marked `confidence="medium"` and escalated (`escalate=True`). `RETRIEVAL_QUERY_MODE=summary` remains the default.
- **Threshold limitation:** a relevant ticket scoring just below `0.45` can be filtered out, potentially leaving a less relevant match instead of triggering escalation.
- **Raw-mode harder-query performance:** On the 12 harder queries, `all-MiniLM-L6-v2` raw mode scored Recall@4 `0.9167`, MRR `0.8750`, and Hinglish Recall@4 `0.6667`.
- **Injection ranking:** For the `T-1008` complaint, the raw top four include `T-1049`; summary mode returns `T-1008` first with score `0.7852`.
- **Single-node ChromaDB:** Local `PersistentClient` is suited for small-to-medium KBs; high-concurrency production deployments should use a client/server Chroma instance or managed vector DB.
- **Heuristic escalation & confidence:** `confidence_score` is an uncalibrated retrieval-similarity heuristic, and escalation relies on thresholding plus detecting `"escalate to human agent"` in the generated text.
