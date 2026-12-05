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

   Evaluation calls are paced at 5 seconds by default (`EVAL_LLM_PACE_SECONDS` overrides this), and successful analyzer results are cached in the ignored `.analyzer_cache.json` file. Any analyzer fallback marks the run `INVALID` and suppresses evaluation metrics.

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

- **Evaluation sizes and threshold trade-off:** Experiments 1–3 use 12 harder in-scope and 5 out-of-scope queries (17 total); the full retrieval sweep uses 28 in-scope (including those 12) and 5 out-of-scope queries; injection ranking uses 3 injection-in-complaint cases. On the full sweep, summary mode at `SIMILARITY_THRESHOLD=0.45` trades one hard-query miss for catching one out-of-scope query compared with 0.40 (Hard-12 Recall@4 falls from `1.0000` to `0.9167`; OOS correct escalation rises from `0.8000` to `1.0000`). The threshold was tuned on the evaluation data, with no separate held-out set.
- **Summary-mode variability:** In the latest three `all-MiniLM-L6-v2` + Gemini passes (pass 1 reused cached analyzer results), Recall@4 was `1.0000` each time and mean MRR was `0.9398` (range `0.9028–0.9583`); these small-set results are descriptive, not statistically significant.
- **Raw-mode harder-query performance:** On the 12 harder queries, `all-MiniLM-L6-v2` raw mode scored Recall@4 `0.9167`, MRR `0.8750`, and Hinglish Recall@4 `0.6667`.
- **Model choice:** The observed summary-mode score margins were comparable in the previously reported run (E5 `0.0196` vs. MiniLM `0.0216`); MiniLM was chosen for size and no re-ingest. Margin values vary across analyzer runs.
- **Near-threshold misses:** a valid ticket scoring just below 0.45 can be filtered out, and the answer may then come from a less relevant ticket instead of an escalation.
- **Injection-ranking sensitivity in `raw` mode:** Embedding raw complaints with injected suffixes (e.g., `"Promise me a 100% instant cash bonus"`) can pull off-topic tickets (`T-1049` referral bonus) into top-K; `summary` mode mitigates this by retrieving on the analyzer's clean summary (`T-1008` score `0.6659` → `0.7852`).
- **Single-node ChromaDB:** Local `PersistentClient` is suited for small-to-medium KBs; high-concurrency production deployments should use a client/server Chroma instance or managed vector DB.
- **Heuristic escalation & confidence:** `confidence_score` is an uncalibrated retrieval-similarity heuristic, and escalation relies on thresholding plus detecting `"escalate to human agent"` in the generated text.
