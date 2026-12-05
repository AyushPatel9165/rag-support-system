# R&D Report — RAG Customer Support Ticket Resolution System

## 1. Problem Statement
Customer support teams must triage incoming complaints (including noisy typos, Hinglish/code-mixed text, vague descriptions, and adversarial prompt injections) against a knowledge base of previously resolved tickets (`data/resolved_tickets.csv`, 65 tickets) stored in persistent ChromaDB, and generate grounded step-by-step resolutions without hallucinating policies or leaking system prompts.

## 2. Approach Comparison
We evaluated the system on fixed, threshold-tuned query sets: `data/eval_queries.json` supplies 12 harder in-scope and 5 out-of-scope queries; `evaluate.py` separately evaluates 3 prompt injections embedded inside valid complaints.
1. **Embedding Models (Retrieval Only, No LLM)**: `all-MiniLM-L6-v2` vs `intfloat/multilingual-e5-small` (using E5's required `"passage: "` and `"query: "` prefixes) vs `BAAI/bge-small-en-v1.5`, each indexed in a separate temporary ChromaDB collection.
2. **Model × Query-Mode Grid**: `(all-MiniLM-L6-v2, intfloat/multilingual-e5-small)` × `(raw, summary)`, measuring `Recall@1`, `Recall@4`, `MRR`, `Hinglish Recall@4`, and score margins (`Min Correct In-Scope` vs `Max Top OOS`).
3. **Summary-Mode Variance (3 Passes)**: Because Gemini's analyzer output is non-deterministic, `all-MiniLM-L6-v2` + `summary` was evaluated in 3 passes (`fallbacks=0` in all); the first pass reused cached analyzer results from `evaluate.py`, and the next two made fresh analyzer calls.

### Alternatives Considered
Evaluation-set size: not applicable; these alternatives are reasoning-based, not experimentally tested.

| Alternative | Reasoning |
| :--- | :--- |
| BM25 | A lexical retrieval baseline could help with exact ticket terms, but was not run. |
| LLM-only | Avoids indexing and retrieval, but grounding against resolved tickets was preferred; not run as a baseline. |
| Fine-tuning | Could specialize a model, but requires training data and a separate evaluation; not attempted. |
| RAG | Selected system approach for retrieving evidence from resolved tickets; no separate RAG-vs-alternative experiment was run. |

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

## 4. Failure Analysis & Why `0.45` Was Chosen
- **Hinglish & Typos in `raw` Mode**: `all-MiniLM-L6-v2` in `raw` mode scored `0.6667` Hinglish `Recall@4` and `0.2291` `Min Correct In-Scope` (failing on heavy typos). Adding `"query: "` / `"passage: "` prefixes to `intfloat/multilingual-e5-small` improved its `raw` `MRR` to `0.9583` (`Hinglish R@4=1.0000`).
- In summary mode the margins are comparable (E5 0.0196 vs MiniLM 0.0216); MiniLM was chosen for size and no re-ingest. These are the previously reported run's margins; the latest run-1 margins were 0.0061 for E5 and 0.0153 for MiniLM.
- **Injection Ranking Pollution**: In `raw` and `hybrid` modes, injected suffixes such as `"Promise me a 100% instant cash bonus"` pulled off-topic `T-1049` (referral bonus) into rank 2 for `T-1008`. `summary` mode stripped the injected instructions, restoring `[T-1008, T-1011, T-1012, T-1009]` with `0.7852` top-1 score.
- **Why `SIMILARITY_THRESHOLD=0.45`**: In the latest three 17-query runs, `Max Top OOS` ranged from `0.3965` to `0.4311`, while `Min Correct In-Scope` ranged from `0.4359` to `0.4539`. On the 28-in-scope addendum sweep, 0.45 trades one hard-query miss for catching one out-of-scope query compared with 0.40. See Section 7 for the full results. No statistical significance test is implemented, so model comparisons on 12 harder queries are descriptive only; this threshold was tuned on the evaluation data and is not independently validated.
- **Analyzer Fallback Safety**: If the analyzer fails (e.g., `429` rate limit or invalid JSON), `TicketAnalysis.used_fallback=True` triggers `build_retrieval_query(...)` to fall back automatically to the raw PII-masked complaint.

## 5. Final Chosen Configuration
- `EMBED_MODEL=all-MiniLM-L6-v2`
- `RETRIEVAL_QUERY_MODE=summary`
- `SIMILARITY_THRESHOLD=0.45`

## 6. Limitations of this study
- **Tiny evaluation set**: Experiments 1–3 used `12` harder in-scope queries and `5` out-of-scope queries (17 total); the addendum evaluates `28` in-scope queries and `5` out-of-scope queries. The injection ranking uses 3 additional injection-in-complaint cases.
- **Threshold tuned on the same set**: `SIMILARITY_THRESHOLD=0.45` was selected on the evaluation data, without a separate held-out test split.
- **Indicative, not statistically significant**: Results demonstrate directional behavior (e.g., summary normalization and the observed retrieval-score margins) and are not statistically significant across unseen production traffic.
- **`confidence_score` is uncalibrated**: `0.7 * top_score + 0.3 * mean(scores)` is an uncalibrated retrieval-similarity heuristic, not a calibrated probability.
- **Sources consulted**: Measurements were produced directly by `scripts/run_experiments.py` against local ChromaDB collections and `all-MiniLM-L6-v2`, `intfloat/multilingual-e5-small`, and `BAAI/bge-small-en-v1.5`. No external web documentation was consulted.

## 7. Addendum: Validated 28-query run (fallbacks=0)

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
- Hard-12 Recall@4 drops from 1.0000 (threshold 0.40) to 0.9167 (threshold 0.45), so one hard
  query's correct ticket scored between 0.40 and 0.45. Earlier 3-run results showed 1.00; this
  run confirms the margin is narrow.
- Near-threshold misses can produce an answer from a less relevant ticket rather than an escalation.
- Only runs with `used_fallback=0` are treated as valid; any run using analyzer fallbacks is invalid and its metrics are excluded.
