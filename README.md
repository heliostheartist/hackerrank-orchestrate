# HackerRank Orchestrate

Personal repository for **HackerRank Orchestrate** challenge solutions.

> **Built with:** Collaborated with **Gemini 4 Neon** (AI coding agent) to design, implement, verify, and evaluate the agent architecture.

---

## Editions

### [`Dec-26-Edition/`](./Dec-26-Edition/) — December 2026: *"Are the Campaigns Working?"*

An AI marketing budget allocation agent and deterministic evaluator built for the December 2026 HackerRank Orchestrate challenge. Across 30 client campaigns and 500 scored requests, the agent decides which ad variants to fund, where to run them, and how much budget to allocate while respecting `as_of` reporting cutoffs, spending caps, secondary metric limits, creative evidence, and A/B test isolation rules.

---

## Architecture (`Dec-26-Edition/code/`)

1. **Deterministic Data & Math Layer (`tools.py`)**
   - Exposes 3 native Gemini tool declarations: `get_case_context`, `compute_performance`, and `inspect_creative`.
   - Enforces `as_of` reporting cutoffs across all SQLite databases (`delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`).
   - Resolves superseding `ad_limits`, converts `remaining_capacity` caps, supports custom unit values from free-text questions, and computes a deterministic greedy `baseline_suggestion`.

2. **Timestamp-Grounded Creative Cache (`build_creative_index.py`)**
   - Pre-indexes all 221 ads once into `code/cache/creative_index.json`.
   - Uses `ffprobe` for exact video durations and `ffmpeg` to extract frames at `video_segment_metrics` midpoints so VLM scene descriptions stay grounded in actual timestamps.

3. **Tool-Calling Agent & Verifier (`main.py`, `verifier.py`, `gemini_client.py`)**
   - Runs concurrent tool-calling inference via the Gemini REST `v1beta` API with a rate-limited multi-model failover pool (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-hydrogen`).
   - Verifies every candidate plan against hard rules (eligibility, `ad_source == 'campaign'`, budget reconciliation, scope/ad caps, `meets_limit`, `null` vs `0` semantics, and `source_id` citations) with 1-shot LLM repair and safe deterministic fallback.

4. **Deterministic Evaluator & Usage Reporter (`evaluation/main.py`)**
   - Audits all 500 rows of `output.csv` and per-case traces across **Evidence**, **Reasoning**, and **Decision**, generating [`evaluation.md`](./Dec-26-Edition/code/evaluation/evaluation.md) and [`usage_report.md`](./Dec-26-Edition/code/evaluation/usage_report.md).

---

## Scored Run Highlights (500 Requests)

| Metric | Result |
| --- | ---: |
| **Overall PASS** | 368 / 500 (73.6%) |
| **Overall PASS_WITH_WARNINGS** | 132 / 500 (26.4%) |
| **Overall FAIL** | **0 / 500 (0.0%)** |
| **Evidence / Reasoning / Decision Pass** | **500 / 500 (100.0%)** |
| **Total Model Calls** | 709 |
| **Total Tokens** | 8,393,177 (~16,786 / request) |
| **Estimated API Cost** | $1.27 total (~0.0025 USD / request) |

See full reports in [`Dec-26-Edition/code/evaluation/evaluation.md`](./Dec-26-Edition/code/evaluation/evaluation.md) and [`Dec-26-Edition/code/evaluation/usage_report.md`](./Dec-26-Edition/code/evaluation/usage_report.md).

---

## Repository Structure

```text
hackerrank-orchestrate/
├── README.md
└── Dec-26-Edition/
    ├── README.md                  # Official challenge overview
    ├── problem_statement.md       # Challenge contract & rules
    ├── SUBMISSION.md              # Packaging & submission guide
    ├── dataset/                   # SQLite DBs, campaign briefs, media assets, CSVs
    └── code/
        ├── README.md              # Detailed solution documentation
        ├── main.py                # Tool-calling agent runner
        ├── tools.py               # Deterministic SQLite + math tools
        ├── verifier.py            # Hard-constraint validator & repair logic
        ├── gemini_client.py       # Gemini v1beta REST client & model pool
        ├── build_creative_index.py# VLM media pre-indexer (ffmpeg/ffprobe)
        ├── cache/                 # Pre-indexed creative metadata & sample traces
        ├── traces/                # Per-case scored agent traces (500 cases)
        └── evaluation/            # Evaluator script, evaluation.md, usage_report.md
```

---

## Quick Start

Requires Python 3.10+ (tested on Python 3.12) and `ffmpeg` / `ffprobe`.

```bash
cd Dec-26-Edition
pip install -r code/requirements.txt
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 1. Verify API connectivity
python3 code/main.py --check-api

# 2. Pre-index media creatives (optional if using cached creative_index.json)
python3 code/build_creative_index.py

# 3. Validate on the 37 sample requests
python3 code/main.py --sample

# 4. Run on all 500 scored requests -> generates output.csv & traces
python3 code/main.py

# 5. Run the deterministic evaluator & token usage report
python3 code/evaluation/main.py
```
