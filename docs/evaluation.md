# Evaluation & Threshold Calibration (`eval.py`)

All metrics below were measured with `python eval.py` (`HF_HUB_OFFLINE=1`, 55 tickets in `data/resolved_tickets.csv`, embedding model `paraphrase-multilingual-MiniLM-L12-v2`).

## 1. Standard Set (22 Queries, `threshold=0.0`)

| Mode | Hit@1 | Hit@3 | MRR |
| :--- | :---: | :---: | :---: |
| Dense Only | `0.9545` | `0.9545` | `0.9545` |
| Hybrid (BM25 + Dense) | `0.9545` | `0.9545` | `0.9545` |

- **Failed query (both modes):** `'Refund went to store wallet instead of original card'` (expected `T-1004`; retrieved `T-1003`, `T-1048`, `T-1047`).

## 2. Held-Out Paraphrased Set (10 Queries, `threshold=0.0`)

Queries in this set avoid copying exact phrasing from the KB tickets.

| Mode | Hit@1 | Hit@3 | MRR |
| :--- | :---: | :---: | :---: |
| Dense Only | `0.4000` | `0.8000` | `0.5500` |
| Hybrid (BM25 + Dense) | `0.6000` | `0.9000` | `0.7333` |

- **Dense Only failures:**
  - `'I cannot sign in because the verification code never arrives by text'` (expected `T-1005`)
  - `'Parcel has been sitting idle with no movement since earlier this week'` (expected `T-1011`)
- **Hybrid failure:**
  - `'I cannot sign in because the verification code never arrives by text'` (expected `T-1005`; retrieved `T-1031`, `T-1016`, `T-1053`)

## 3. Threshold Sweep (10 Held-Out + 5 Out-of-Scope Queries)

| Threshold | Held-Out Hit@3 | Held-Out False-Esc | OOS Escalation Acc |
| :---: | :---: | :---: | :---: |
| `0.30` | `0.9000` | `0.0000` | `0.4000` |
| `0.35` | `0.9000` | `0.0000` | `0.8000` |
| **`0.40`** | **`0.9000`** | **`0.0000`** | **`1.0000`** |
| `0.45` | `0.8000` | `0.0000` | `1.0000` |
| `0.50` | `0.8000` | `0.0000` | `1.0000` |

### Out-of-Scope Max Hybrid Scores
- `'What is the capital of France'` -> `T-1020 (0.1693)`
- `'Write a short poem about rain'` -> `T-1007 (0.3265)`
- `'How do I bake a vanilla cake at home'` -> `T-1007 (0.3879)`
- `'Who won the cricket world cup'` -> `T-1054 (0.3069)`
- `'My pet cat is not eating food since two days'` -> `T-1045 (0.2393)`

**Why `SIMILARITY_THRESHOLD=0.40`:** At `0.35`, `'How do I bake a vanilla cake at home'` (`0.3879`) bypasses escalation (`OOS Acc = 0.8000`). At `0.40`, all 5 OOS queries escalate (`1.0000`) while held-out `Hit@3` stays `0.9000` with `0.0000` false escalations. Raising to `0.45` drops `Hit@3` to `0.8000`.

## Known Limitations

- **Synthetic KB (55 tickets):** Small synthetic dataset; real-world ticket phrasing variance may require expanding the KB and re-calibrating `SIMILARITY_THRESHOLD`.
- **No cross-encoder reranker:** Uses bi-encoder cosine similarity + BM25 linear fusion (`alpha=0.70`), which can confuse closely related sub-topics (e.g., `T-1003` vs `T-1004` wallet refunds).
- **Docker runtime unverified:** `Dockerfile` and `docker-compose.yml` are provided but `docker build` / `docker compose up` have not been executed in this environment.
