# HackerRank Orchestrate

Personal archive of my solutions, architectures, and results for **HackerRank Orchestrate** — an agentic AI engineering competition where participants design and build autonomous agents to solve multi-step, evidence-grounded real-world workflows.

---

## Editions Participated

| Edition | Challenge | Coding Agent & Model | Final Rank | Details |
| --- | --- | --- | --- | --- |
| [`Dec-26-Edition/`](./Dec-26-Edition/) | *Are the Campaigns Working?* | Antigravity (`Gemini 4 Carbon`) | `1,471 / 4,448` | [Jump to section](#december-2026-edition--are-the-campaigns-working) |

---

## December 2026 Edition — *"Are the Campaigns Working?"*

- **Folder:** [`Dec-26-Edition/`](./Dec-26-Edition/)
- **Solution Docs:** [`Dec-26-Edition/code/README.md`](./Dec-26-Edition/code/README.md)
- **Coding Agent:** Antigravity
- **Model:** Gemini 4 Carbon

![December 2026 Edition Demo](./Dec-26-Edition/hackerrank-orchestrate-december26.gif)

### Problem
Build an autonomous marketing budget allocation agent across **30 client campaigns** and **500 scored requests**. Given each client's goal, secondary metric limits, `as_of` reporting cutoffs, spending caps, media creatives, and A/B test logs, the agent must decide which ads to fund, where to run them, how much budget to allocate, and provide evidence-grounded rationales and follow-up test proposals.

### Solution & Architecture
- **Deterministic Data & Math Layer (`tools.py`):** 3 native tool declarations (`get_case_context`, `compute_performance`, `inspect_creative`) enforcing strict `as_of` cutoffs across 6 SQLite databases, superseding `ad_limits` resolution, and greedy `baseline_suggestion` math.
- **Timestamp-Grounded Creative Cache (`build_creative_index.py`):** Pre-indexes 221 media ads with `ffprobe`/`ffmpeg` frame extraction at exact `video_segment_metrics` midpoints.
- **Tool-Calling Agent & Verifier (`main.py`, `verifier.py`, `gemini_client.py`):** Concurrent Gemini `v1beta` tool-calling pipeline with a rate-limited model failover pool, hard-constraint verification, 1-shot LLM repair, and deterministic fallback.
- **Self-Evaluation (`evaluation/main.py`):** Audits all 500 traces across Evidence, Reasoning, and Decision (`368 PASS`, `132 PASS_WITH_WARNINGS`, `0 FAIL`).

### Final Rank & Score Breakdown

- **Final Rank:** `1,471 of 4,448`

| Component | Score | Notes |
| --- | :---: | --- |
| **Chat Transcript** | `7.7/10` | Development log & exported agent traces |
| **AI Interview** | `16.8/30` | Technical defense / interview |
| **Output CSV** | `16.2/30` | 500 scored campaign plans |
| **Code ZIP** | `20.7/30` | Agent, evaluator, traces & reports |
| **Total** | `61.4/100` | |

---

## Repository Structure

```text
hackerrank-orchestrate/
├── README.md              # Overview across all HackerRank Orchestrate editions
└── Dec-26-Edition/        # December 2026 challenge, dataset, agent code, traces & reports
```
