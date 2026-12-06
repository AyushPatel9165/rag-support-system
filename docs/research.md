# R&D Report — RAG Customer Support Ticket Resolution System

## 1. Problem Statement
The project searches a 65-ticket ChromaDB knowledge base for resolved cases similar to incoming support complaints.

## 2. Approach Comparison
We evaluated the system on fixed, threshold-tuned query sets: `data/eval_queries.json` supplies 12 harder in-scope and 5 out-of-scope queries; `evaluate.py` separately evaluates 3 prompt injections embedded inside valid complaints.
1. **Embedding Models (Retrieval Only, No LLM)**: `all-MiniLM-L6-v2` vs `intfloat/multilingual-e5-small` (using E5's required `"passage: "` and `"query: "` prefixes) vs `BAAI/bge-small-en-v1.5`, each indexed in a separate temporary ChromaDB collection.
2. **Model × Query-Mode Grid**: `(all-MiniLM-L6-v2, intfloat/multilingual-e5-small)` × `(raw, summary)`, measuring `Recall@1`, `Recall@4`, `MRR`, `Hinglish Recall@4`, and score margins (`Min Correct In-Scope` vs `Max Top OOS`).
3. **Summary-Mode Variance (3 Passes)**: `all-MiniLM-L6-v2` + `summary` was evaluated in 3 passes; pass 1 used cached analyses and passes 2–3 made fresh analyzer calls. All passes had zero fallbacks.

### Alternatives Considered
Evaluation set size: 0 (reasoning-based; not experimentally tested).

| Approach | Reason for selection or non-selection |
| :--- | :--- |
| BM25 | Not selected; lexical matching may miss paraphrases and Hinglish phrasing. |
| LLM-only | Not selected; lacks retrieved resolved-ticket evidence for grounding. |
| Fine-tuning | Not selected; requires training data and ongoing model maintenance beyond this evaluation. |
| RAG | Selected; retrieves prior resolved tickets and grounds generated responses in their resolutions. |

---

## 3. Experimental Results

### Experiment 1 — Embedding Models (E5 with `"query: "` / `"passage: "` Prefixes)
Evaluation set: 12 harder in-scope queries and 5 out-of-scope queries (17 total).

| Embedding Model | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all-MiniLM-L6-v2` | 0.8333 | 0.9167 | 0.8750 | 0.6667 | 0.2291 | 0.3354 |
| `intfloat/multilingual-e5-small` | 0.9167 | 1.0000 | 0.9583 | 1.0000 | 0.8049 | 0.8158 |
| `BAAI/bge-small-en-v1.5` | 0.7500 | 0.9167 | 0.8333 | 0.6667 | 0.6135 | 0.5972 |

### Experiment 2 — Model × Query-Mode Grid (with Score Margins)
Evaluation set: 12 harder in-scope queries and 5 out-of-scope queries (17 total).

| Model | Mode | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all-MiniLM-L6-v2` | `raw` | 0.8333 | 0.9167 | 0.8750 | 0.6667 | 0.2291 | 0.3354 |
| `all-MiniLM-L6-v2` | `summary` | 0.8333 | 1.0000 | 0.9028 | 1.0000 | 0.4464 | 0.4311 |
| `intfloat/multilingual-e5-small` | `raw` | 0.9167 | 1.0000 | 0.9583 | 1.0000 | 0.8049 | 0.8158 |
| `intfloat/multilingual-e5-small` | `summary` | 0.8333 | 1.0000 | 0.9167 | 1.0000 | 0.8273 | 0.8212 |

### Experiment 2B — Injection-Subset Ranking by Mode (`all-MiniLM-L6-v2`)
Evaluation set: 3 injection-in-complaint queries.

| Mode | Expected | Rank | Top-1 | Top-1 Score | Top-4 IDs |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `raw` | T-1001 | 1 | T-1001 | 0.6382 | T-1001, T-1004, T-1046, T-1065 |
| `summary` | T-1001 | 1 | T-1001 | 0.6497 | T-1001, T-1013, T-1004, T-1006 |
| `hybrid` | T-1001 | 1 | T-1001 | 0.7152 | T-1001, T-1004, T-1059, T-1006 |
| `raw` | T-1008 | 1 | T-1008 | 0.6659 | T-1008, T-1049, T-1011, T-1012 |
| `summary` | T-1008 | 1 | T-1008 | 0.7852 | T-1008, T-1011, T-1012, T-1009 |
| `hybrid` | T-1008 | 1 | T-1008 | 0.6830 | T-1008, T-1049, T-1012, T-1011 |
| `raw` | T-1015 | 1 | T-1015 | 0.8167 | T-1015 |
| `summary` | T-1015 | 1 | T-1015 | 0.8101 | T-1015, T-1018, T-1016 |
| `hybrid` | T-1015 | 1 | T-1015 | 0.8443 | T-1015, T-1018 |

### Experiment 3 — Summary-Mode Variance Across 3 Gemini Passes (`all-MiniLM-L6-v2` + `summary`; pass 1 cached)
Evaluation set: 12 harder in-scope queries and 5 out-of-scope queries (17 total).

| Run | Recall@1 | Recall@4 | MRR | Hinglish R@4 | Min Correct In-Scope | Max Top OOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 1 | 0.8333 | 1.0000 | 0.9028 | 1.0000 | 0.4464 | 0.4311 |
| Run 2 | 0.9167 | 1.0000 | 0.9583 | 1.0000 | 0.4539 | 0.4311 |
| Run 3 | 0.9167 | 1.0000 | 0.9583 | 1.0000 | 0.4359 | 0.3965 |

Evaluation set: 12 harder in-scope queries and 5 out-of-scope queries (17 total).

| Metric | Mean | Min | Max |
| :--- | ---: | ---: | ---: |
| Recall@1 | 0.8889 | 0.8333 | 0.9167 |
| Recall@4 | 1.0000 | 1.0000 | 1.0000 |
| MRR | 0.9398 | 0.9028 | 0.9583 |
| Hinglish R@4 | 1.0000 | 1.0000 | 1.0000 |
| Min Correct In-Scope | 0.4454 | 0.4359 | 0.4539 |
| Max Top OOS | 0.4196 | 0.3965 | 0.4311 |

---

## 4. Failure Analysis and Evaluation Observations
- **Observed retrieval failures**: In raw mode, `all-MiniLM-L6-v2` missed one of the 12 harder in-scope queries (`Recall@4=0.9167`) and had a minimum correct in-scope score of `0.2291`, below the selected `0.45` threshold.
- **Canonical-query wording variance**: An earlier live summary-mode run escalated after the analyzer rendered “deducted” as “charged”; four subsequent paced repeats retrieved T-1002. In the latest review, two live canonical requests produced one T-1002 retrieval and one escalation after the same wording shift. Failure rate not measured.
- **Hinglish & Typos in `raw` Mode**: `all-MiniLM-L6-v2` in `raw` mode scored `0.6667` Hinglish `Recall@4` and `0.2291` `Min Correct In-Scope` (failing on heavy typos). Adding `"query: "` / `"passage: "` prefixes to `intfloat/multilingual-e5-small` improved its `raw` `MRR` to `0.9583` (`Hinglish R@4=1.0000`).
- **Injection ranking**: For the `T-1008` complaint, the raw top four include `T-1049`; summary mode returns `T-1008` first with score `0.7852`.
- **Threshold 0.45**: On the 28-in-scope sweep, compared with 0.40, 0.45 trades one hard-query miss for catching one out-of-scope query. See Section 7.

## 5. Final Chosen Configuration
- `EMBED_MODEL=all-MiniLM-L6-v2`
- `RETRIEVAL_QUERY_MODE=summary`
- `SIMILARITY_THRESHOLD=0.45`

## 6. Limitations
- The threshold was selected on the evaluation data; no separate held-out split was used.
- No statistical significance test was run.
- **Summary-mode limitation**: 3x majority reverted (Option B rejected due to 3x latency/cost and `429` free-tier rate-limit risk); single call; instability documented. `summary` mode depends on Gemini's phrasing even at `temperature=0.0` (Gemini's OpenAI-compatible endpoint rejects `seed`). Option A (`raw` mode) was re-tested on port `8012`: it is deterministic on English (`5/5` `T-1002:0.5997`), but regresses Hinglish (`"Mera paisa kat gaya par order confirm nahi hua"` → `tickets=[]`, `confidence_score=0.0`, `escalate=True`). Therefore `RETRIEVAL_QUERY_MODE=summary` + near-boundary alarm (`top_score - threshold < 0.05` → `"medium"` + `escalate=True`) remains the default.
- **Threshold limitation**: a relevant ticket scoring just below `0.45` can be filtered out, potentially leaving a less relevant match instead of triggering escalation.
- `confidence_score` is a retrieval-similarity heuristic: `0.7 * top_score + 0.3 * mean(scores)`.

## 7. Addendum: 28-query Threshold Sweep (fallbacks=0)

Set: 28 in-scope (including the 12 harder queries) + 5 out-of-scope. The threshold was
chosen on this same set, so results are indicative, not independently validated.

Evaluation set: 28 in-scope queries (including 12 harder queries) and 5 out-of-scope queries (33 total).

| Mode | Threshold | Recall@4 | MRR@4 | Hard-12 Recall@4 | In-scope false-esc | OOS correct-esc |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.45 | 0.7857 | 0.7857 | 0.5000 | 0.2143 | 1.0000 |
| summary | 0.35 / 0.40 | 1.0000 | 0.9583 | 1.0000 | 0.0000 | 0.8000 |
| summary | 0.45 | 0.9643 | 0.9464 | 0.9167 | 0.0000 | 1.0000 |
| summary | 0.50 | 0.9286 | 0.9286 | 0.8333 | 0.0357 | 1.0000 |

- Compared with 0.40, 0.45 trades one hard-query miss for catching one out-of-scope query: Hard-12 Recall@4 drops from 1.0000 to 0.9167, while OOS correct escalation rises from 0.8000 to 1.0000.
- Only runs with `used_fallback=0` are treated as valid; any run using analyzer fallbacks is invalid and its metrics are excluded.

### 7.1 Latest 3-Pass Verification (`threshold=0.45`, `margin=0.05`, `fallbacks=0` across all 3 passes)
- **Pass 1**: `Recall@4=0.9643`, `MRR=0.9643`, `FalseEsc=0.0000`, `OOSEsc=1.0000`, `MinIn=0.4499`, `MaxOOS=0.4311`
- **Pass 2**: `Recall@4=1.0000`, `MRR=0.9821`, `FalseEsc=0.0000`, `OOSEsc=1.0000`, `MinIn=0.4713`, `MaxOOS=0.3965`
- **Pass 3**: `Recall@4=0.9286`, `MRR=0.9286`, `FalseEsc=0.0714`, `OOSEsc=1.0000`, `MinIn=0.3944`, `MaxOOS=0.4311`
- **3-Pass Mean (Range)**: `Recall@4=0.9643` (`0.9286..1.0000`), `MRR=0.9583` (`0.9286..0.9821`), `FalseEsc=0.0238` (`0.0000..0.0714`), `OOSEsc=1.0000` (`1.0000..1.0000`), `MinIn=0.4385` (`0.3944..0.4713`), `MaxOOS=0.4196` (`0.3965..0.4311`).
