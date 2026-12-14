# Marketing Budget Agent & Evaluator

Solution for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

## Architecture

1. **Deterministic Data & Math Layer (`tools.py`)**:
   - Exposes 3 native Gemini tool declarations: `get_case_context`, `compute_performance`, and `inspect_creative`.
   - Enforces `as_of` reporting cutoffs across `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, and `video_segment_metrics.sqlite`.
   - Resolves superseding `ad_limits` (`effective_on <= as_of`, latest first) and latest signed review snapshots, converts `remaining_capacity` caps, and generates a divisible greedy `baseline_suggestion`.
   - Accepts `custom_unit_values` extracted by the LLM when `net_value` unit contributions appear in free-text request questions.
2. **Timestamp-Grounded Creative Cache (`build_creative_index.py`)**:
   - Indexes all 221 ads into `cache/creative_index.json` once before running the 500 cases.
   - Uses `ffprobe` for exact video durations and `ffmpeg` to extract frames at exact `video_segment_metrics` midpoints so VLM scene descriptions match ground-truth video timestamps.
3. **Tool-Calling Agent & Verifier (`main.py`, `verifier.py`)**:
   - Uses `gemini-3.5-flash-lite` (with rate-limited Free-Tier failover pool in `gemini_client.py`: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-hydrogen`) via Gemini REST `v1beta` with native tool calling and concurrent execution (`ThreadPoolExecutor`).
   - Validates every output against hard rules (eligibility, `ad_source == 'campaign'`, budget reconciliation without subtracting future test costs, scope/ad caps, `meets_limit`, `null` for pending/unavailable vs `0` for measured zero, and `source_id` citation integrity).
   - Performs 1-shot LLM repair on hard errors, falling back safely to deterministic baseline allocations only if repair still violates hard constraints.
   - Saves per-case traces under `traces/<case_id>.json`.
4. **Evaluator & Usage Reporter (`evaluation/main.py`)**:
   - Audits every row of `output.csv` and its trace across **Evidence** (tool retrieval, `as_of` cutoff, valid citations), **Reasoning** (metric accuracy vs SQLite, A/B element isolation vs `ab_tests`, peer comparability, language coverage, video timestamp bounds, test feasibility arithmetic), and **Decision** (eligibility, budget, caps, secondary limits).
   - Writes `evaluation/evaluation.md` (one verdict per scored `case_id`) and `evaluation/usage_report.md` (token & USD cost breakdown).

## Setup

Requires Python 3.10+ (tested on Python 3.12), `ffmpeg` / `ffprobe`, and packages in `requirements.txt`:

```bash
pip install -r code/requirements.txt
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

Optional environment variables in `.env`:
- `GEMINI_MODEL=gemini-3.5-flash-lite` (primary agent model)
- `GEMINI_VISION_MODEL=gemini-3.5-flash-lite` (creative pre-indexer model)
- `GEMINI_MODEL_POOL=gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-4-hydrogen` (rate-limited multi-model failover pool)

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
# 1. Verify API connectivity
python3 code/main.py --check-api

# 2. Pre-index the 221 ads once (resumable)
python3 code/build_creative_index.py

# 3. Optional: validate on the 37 sample requests
python3 code/main.py --sample

# 4. Generate output.csv (500 scored rows at repo root) and traces
python3 code/main.py

# 5. Run the deterministic evaluator & token usage report
python3 code/evaluation/main.py
```

## Notes on Reproducibility & Nondeterminism

- Temperature is set low (`0.1` for agent tool-calling, `0.0` for JSON formatting/repair) to minimize variance, though minor wording differences in `rationale` and qualitative recommendations can occur across runs due to LLM sampling.
- All numeric metrics, cutoff filtering, budget totals, and hard constraint checks are 100% deterministic.
- Estimated Gemini API cost for pre-indexing 213 media ads + running 500 tool-calling requests across the Flash/Lite pool is typically ~$1–$3 USD total (or $0 on Free Tier within quota).

