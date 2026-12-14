"""Marketing Budget Agent runner using Gemini API native tool calling, ModelPool failover, and deterministic verification."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from gemini_client import (
    ModelPool,
    ModelUnavailableError,
    call_gemini,
    extract_usage_record,
    get_agent_pool_models,
    get_gemini_api_key,
)
from tools import CODE_DIR, DATASET_DIR, GEMINI_TOOL_DECLARATIONS, REPO_ROOT, CaseToolSession, DatasetStore
from verifier import OUTPUT_FIELDS, build_safe_fallback_plan, verify_and_normalize_plan

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

SYSTEM_PROMPT = """You are a senior marketing budget allocation and creative analytics agent.
All three case tools (`get_case_context`, `compute_performance`, `inspect_creative`) are pre-retrieved in the user prompt.
- ONLY call `compute_performance` again with `custom_unit_values=[{"ad_id": ..., "unit_value_usd": ...}]` (and `custom_incentive_cost_usd` if specified) if `objective == "net_value"` and `perf["notes"]` states `outcome_value_usd` is blank while unit values appear in `question`. Otherwise, do NOT call any tools—output the final JSON object immediately!

DECISION & OUTPUT RULES:
- Strictly use ONLY evidence available at or before `as_of`. Never fund `pending` or `unavailable` outcomes/limits, never fund `secondary.meets_limit == false`, never fund ineligible scopes (`eligible == false`), and never fund `peer` ads.
- Respect `budget_usd`, each scope's `max_spend_usd`, and each placement's `active_ad_limit`.
- `placement_metrics` is sorted with `fundable_at_cutoff: true` entries FIRST in exact efficiency rank order. Use `baseline_suggestion.allocations` and `baseline_suggestion.unallocated_budget_usd` verbatim UNLESS the `question` explicitly requires indivisible full-block booking ("No partial blocks", "Book at most one complete block"), custom forecast formulas, or an explicit qualitative exclusion stated in `question`. NEVER copy historical `spend_usd` into `allocation_usd`!
- `unallocated_budget_usd` = `budget_usd - sum(allocations)`. NEVER subtract future A/B test costs from `unallocated_budget_usd`.
- If the question gives A/B test costs/fees or result deadlines, include `estimated_cost_usd` (sum of both arms + any one-time fees), `available_for_test_usd` (= `unallocated_budget_usd`), `fits_budget` (boolean), and `fits_deadline` (boolean, only when a test deadline is specified) in the proposed comparison object.
- When `status` is `"pending"` or `"unavailable"`, set metric `value` to `null` (and `meets_limit` to `null`). Use `0` only for a confirmed measured zero.
- Keep `decision_metrics_json` values matching the confirmed historical metrics in `placement_metrics`; if you report a forecasted/projected block count or projected rate instead, you MUST set its `status` to `"projected"` (never `"confirmed"`).
- Every `source_id` in `evidence_refs_json` (and optional `source_id` in `creative_recommendations_json`, `comparison_id` in analyzed `comparisons_json`) MUST come verbatim from tool outputs.
- For creative timestamp references, cite exact segment ranges (e.g. `00:03–00:04`) from `inspect_creative` / `video_segment_metrics` and include the `segment_report_id` as `source_id`.
- For completed A/B comparisons, only credit a single creative element when the test isolates that element; if multiple elements varied, explicitly note the confound and propose an isolated follow-up test if asked.
- For peer ads, only treat peer metrics as a benchmark when goal, audience, country/market, and measurement window are comparable; otherwise borrow creative ideas only.

Output ONLY a single valid JSON object (no surrounding prose) matching this exact schema (use `[]` when no creative recommendations or comparisons apply):
{
  "allocations_json": [
    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
  ],
  "unallocated_budget_usd": 0,
  "decision_metrics_json": [
    {
      "ad_variant_id": "ad_12",
      "scope": {"scope_id": "scope_110"},
      "spend_usd": 100.0,
      "qualifying_outcomes": 10,
      "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
      "secondary": {"name": "seven_day_uninstall_rate", "value": 4.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 10.0, "meets_limit": true}
    }
  ],
  "creative_recommendations_json": [
    {
      "ad_variant_id": "ad_13",
      "element": "video opening",
      "proposed_change": "Open with the phone shot.",
      "reference": "00:03–00:04",
      "source_id": "video-segment_02",
      "reason": "Highest CTA click rate in the segment."
    }
  ],
  "comparisons_json": [
    {
      "status": "analyzed",
      "comparison_id": "ab-test_01",
      "arms": ["arm_01", "arm_02"],
      "varied": ["video vs text"],
      "held_fixed": ["copy", "CTA", "audience", "placement"],
      "finding": "Arm A vs Arm B primary and secondary metrics and limit pass/fail."
    },
    {
      "status": "proposed",
      "comparison_id": null,
      "arms": ["current opening", "phone shot first"],
      "varied": ["opening scene"],
      "held_fixed": ["copy", "CTA", "audience", "placement"],
      "decision_rule": "Switch if CPO drops and secondary rate stays within limit."
    }
  ],
  "evidence_refs_json": [
    {"source_id": "case_01", "detail": "Budget and secondary limit rules."}
  ],
  "rationale": "Concise 2-4 sentence explanation grounded in the evidence."
}"""


def _extract_json_from_text(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
                return obj[0]
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
            return obj[0]
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_text_parts(content: dict[str, Any]) -> str:
    texts = []
    for p in content.get("parts", []):
        if isinstance(p, dict) and "text" in p and not p.get("thought"):
            texts.append(p["text"])
    return "\n".join(texts).strip()


def _extract_function_calls(content: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for p in content.get("parts", []):
        if isinstance(p, dict) and "functionCall" in p:
            calls.append(p["functionCall"])
    return calls


def _run_case_with_model(
    store: DatasetStore,
    case_row: dict[str, str],
    model: str,
    api_key: str,
    pool: ModelPool,
) -> dict[str, Any]:
    """Execute one full case attempt on a single pinned model (keeps thoughtSignature consistent)."""
    cid = case_row["case_id"]
    session = CaseToolSession(store, cid)
    ctx = session.dispatch("get_case_context", {"case_id": cid})
    perf = session.dispatch("compute_performance", {"case_id": cid})
    cre = session.dispatch("inspect_creative", {"case_id": cid})

    llm_calls: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = [
        {
            "role": "user",
            "parts": [
                {
                    "text": (
                        f"Analyze `{cid}` using these pre-retrieved tool outputs:\n\n"
                        f"### 1. get_case_context\n```json\n{json.dumps(ctx, ensure_ascii=False)}\n```\n\n"
                        f"### 2. compute_performance\n```json\n{json.dumps(perf, ensure_ascii=False)}\n```\n\n"
                        f"### 3. inspect_creative\n```json\n{json.dumps(cre, ensure_ascii=False)}\n```\n\n"
                        "INSTRUCTIONS: Only call `compute_performance` again if `objective == 'net_value'` and "
                        "`perf['notes']` flags blank `outcome_value_usd` while unit values appear in `question`. "
                        "Otherwise output ONLY the final JSON object immediately."
                    )
                }
            ],
        }
    ]

    parsed_plan: dict[str, Any] | None = None
    active_tools = [GEMINI_TOOL_DECLARATIONS[1]]

    for round_idx in range(3):
        resp = call_gemini(
            model=model,
            contents=contents,
            system_instruction=SYSTEM_PROMPT,
            tools=active_tools,
            temperature=0.1,
            max_output_tokens=8192,
            api_key=api_key,
            pool=pool,
        )
        llm_calls.append(extract_usage_record(resp, model=model, purpose=f"agent_round_{round_idx + 1}"))
        candidates = resp.get("candidates") or []
        if not candidates:
            break
        model_content = candidates[0].get("content", {})
        contents.append(model_content)

        fcalls = _extract_function_calls(model_content)
        if not fcalls:
            raw_text = _extract_text_parts(model_content)
            parsed_plan = _extract_json_from_text(raw_text)
            break

        fn_resp_parts = []
        for fc in fcalls:
            fn_name = fc.get("name", "")
            fn_args = fc.get("args") or {}
            res = session.dispatch(fn_name, fn_args)
            fr: dict[str, Any] = {
                "name": fn_name,
                "response": {"result": res},
            }
            if "id" in fc:
                fr["id"] = fc["id"]
            fn_resp_parts.append({"functionResponse": fr})
        contents.append({"role": "user", "parts": fn_resp_parts})

    if session.perf_data is None:
        session.dispatch("compute_performance", {"case_id": cid})

    if parsed_plan is None:
        fmt_contents = list(contents) + [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Convert your analysis into ONLY the final valid JSON object with the exact 7 keys: "
                            + ", ".join(OUTPUT_FIELDS)
                        )
                    }
                ],
            }
        ]
        resp_fmt = call_gemini(
            model=model,
            contents=fmt_contents,
            system_instruction=SYSTEM_PROMPT,
            tools=None,
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=8192,
            api_key=api_key,
            pool=pool,
        )
        llm_calls.append(extract_usage_record(resp_fmt, model=model, purpose="json_format_followup"))
        fmt_cand = (resp_fmt.get("candidates") or [{}])[0].get("content", {})
        parsed_plan = _extract_json_from_text(_extract_text_parts(fmt_cand))

    valid_ids = session.session_valid_source_ids | {cid}
    ok, hard_errors, warnings, norm_plan = verify_and_normalize_plan(
        store, case_row, session.perf_data, valid_ids, parsed_plan or {}
    )

    repaired = False
    used_fallback = False
    initial_hard_errors = list(hard_errors)

    if not ok:
        repair_prompt = (
            "Your previous JSON output failed deterministic verification with these errors:\n"
            + "\n".join(f"- {e}" for e in hard_errors)
            + "\n\nFix EVERY error above using only valid IDs and confirmed metrics from the tool outputs. "
            "Return ONLY the corrected JSON object with all 7 required keys."
        )
        repair_contents = list(contents) + [{"role": "user", "parts": [{"text": repair_prompt}]}]
        resp_rep = call_gemini(
            model=model,
            contents=repair_contents,
            system_instruction=SYSTEM_PROMPT,
            tools=None,
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=8192,
            api_key=api_key,
            pool=pool,
        )
        llm_calls.append(extract_usage_record(resp_rep, model=model, purpose="verifier_repair"))
        rep_cand = (resp_rep.get("candidates") or [{}])[0].get("content", {})
        rep_plan = _extract_json_from_text(_extract_text_parts(rep_cand))
        ok2, hard_errors2, warnings2, norm_plan2 = verify_and_normalize_plan(
            store, case_row, session.perf_data, valid_ids, rep_plan or {}
        )
        if ok2:
            repaired = True
            norm_plan = norm_plan2
            warnings = warnings2
            hard_errors = []
        else:
            used_fallback = True
            norm_plan = build_safe_fallback_plan(
                store, case_row, session.perf_data, valid_ids, partial_llm_plan=rep_plan or parsed_plan
            )
            _, _, warnings, norm_plan = verify_and_normalize_plan(
                store, case_row, session.perf_data, valid_ids, norm_plan
            )
            hard_errors = hard_errors2

    return {
        "case_id": cid,
        "campaign_id": case_row["campaign_id"],
        "as_of": case_row["as_of"],
        "model": model,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_calls": [{"tool": tc["tool"], "args": tc["args"]} for tc in session.tool_calls],
        "valid_source_ids_count": len(valid_ids),
        "llm_calls": llm_calls,
        "verifier_hard_errors_initial": initial_hard_errors,
        "verifier_hard_errors_after_repair": hard_errors if used_fallback else [],
        "repaired": repaired,
        "used_fallback": used_fallback,
        "warnings": warnings,
        "final_plan": norm_plan,
    }


def run_single_case(
    store: DatasetStore,
    case_row: dict[str, str],
    pool: ModelPool,
    api_key: str,
    traces_dir: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Run one case with automatic ModelPool failover and atomic trace persistence."""
    cid = case_row["case_id"]
    trace_path = traces_dir / f"{cid}.json"

    if resume and trace_path.exists():
        try:
            existing = json.loads(trace_path.read_text(encoding="utf-8"))
            if existing.get("case_id") == cid and isinstance(existing.get("final_plan"), dict):
                return existing
        except Exception:
            pass

    tried_models: set[str] = set()
    last_exc: Exception | None = None
    for _ in range(min(3, len(pool.models))):
        chosen_model = pool.pick_model(exclude=tried_models)
        tried_models.add(chosen_model)
        try:
            trace = _run_case_with_model(
                store=store,
                case_row=case_row,
                model=chosen_model,
                api_key=api_key,
                pool=pool,
            )
            traces_dir.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
            return trace
        except ModelUnavailableError as exc:
            last_exc = exc
            continue

    raise RuntimeError(f"Failed case {cid} across models {sorted(tried_models)}: {last_exc}")


def write_output_csv(rows_in_order: list[dict[str, Any]], out_path: Path) -> None:
    """Write output CSV with compact single-line JSON, UTF-8, and LF line endings."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for trace in rows_in_order:
            plan = trace["final_plan"]
            writer.writerow(
                [
                    trace["case_id"],
                    json.dumps(plan["allocations_json"], separators=(",", ":"), ensure_ascii=False),
                    plan["unallocated_budget_usd"],
                    json.dumps(plan["decision_metrics_json"], separators=(",", ":"), ensure_ascii=False),
                    json.dumps(plan["creative_recommendations_json"], separators=(",", ":"), ensure_ascii=False),
                    json.dumps(plan["comparisons_json"], separators=(",", ":"), ensure_ascii=False),
                    json.dumps(plan["evidence_refs_json"], separators=(",", ":"), ensure_ascii=False),
                    plan["rationale"],
                ]
            )


def compare_with_sample_output(pred_csv: Path, sample_gt_csv: Path) -> None:
    """Print quick accuracy metrics comparing predicted sample CSV against sample_output.csv."""
    with pred_csv.open(encoding="utf-8") as f:
        preds = {r["case_id"]: r for r in csv.DictReader(f)}
    with sample_gt_csv.open(encoding="utf-8") as f:
        gts = {r["case_id"]: r for r in csv.DictReader(f)}

    pair_match = 0
    usd_match = 0
    total = len(preds)
    for cid, pr in preds.items():
        gt = gts[cid]
        p_alloc = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
            for a in json.loads(pr["allocations_json"])
        }
        g_alloc = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
            for a in json.loads(gt["allocations_json"])
        }
        if set(p_alloc.keys()) == set(g_alloc.keys()):
            pair_match += 1
        if p_alloc == g_alloc:
            usd_match += 1
        else:
            print(f"  [DIFF] {cid}: pred={p_alloc} | gt={g_alloc}")

    print(f"Sample comparison ({total} cases): pair_match={pair_match}/{total}, exact_usd_match={usd_match}/{total}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Marketing Budget Agent on scored or sample requests")
    parser.add_argument("--sample", action="store_true", help="Run on 37 sample requests instead of 500 scored requests")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N requests")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent worker threads")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing trace files and rerun all cases")
    parser.add_argument("--check-api", action="store_true", help="Send a minimal ping to verify GEMINI_API_KEY")
    args = parser.parse_args()

    api_key = get_gemini_api_key()
    pool_models = get_agent_pool_models()

    if args.check_api:
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is not set.")
        resp = call_gemini(
            model=pool_models[0],
            contents=[{"role": "user", "parts": [{"text": "Reply with OK."}]}],
            max_output_tokens=16,
            api_key=api_key,
        )
        txt = _extract_text_parts((resp.get("candidates") or [{}])[0].get("content", {}))
        print(f"Gemini API check OK (model={pool_models[0]}, pool={pool_models}, response={txt!r})")
        return

    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env or export it.")

    pool = ModelPool(pool_models, min_interval_sec=4.6)
    store = DatasetStore()
    requests_list = store.list_requests(sample=args.sample)
    if args.limit > 0:
        requests_list = requests_list[: args.limit]

    traces_dir = (CODE_DIR / "cache" / "sample_traces") if args.sample else (CODE_DIR / "traces")
    out_path = (CODE_DIR / "cache" / "sample_pred_output.csv") if args.sample else (REPO_ROOT / "output.csv")

    print(f"Running {len(requests_list)} cases (sample={args.sample}, pool={pool_models}, workers={args.workers})...")
    t_start = time.time()
    results_by_cid: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    done = 0

    def _task(row: dict[str, str]) -> dict[str, Any]:
        return run_single_case(
            store=store,
            case_row=row,
            pool=pool,
            api_key=api_key,
            traces_dir=traces_dir,
            resume=not args.fresh,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(_task, r): r["case_id"] for r in requests_list}
        for fut in as_completed(future_map):
            cid = future_map[fut]
            trace = fut.result()
            with lock:
                results_by_cid[cid] = trace
                done += 1
                if done % 10 == 0 or done == len(requests_list):
                    elapsed = time.time() - t_start
                    rep_cnt = sum(1 for t in results_by_cid.values() if t.get("repaired"))
                    fb_cnt = sum(1 for t in results_by_cid.values() if t.get("used_fallback"))
                    print(f"  Progress: {done}/{len(requests_list)} ({elapsed:.1f}s) | repaired={rep_cnt}, fallback={fb_cnt}")

    ordered_traces = [results_by_cid[r["case_id"]] for r in requests_list]
    write_output_csv(ordered_traces, out_path)
    print(f"Wrote {len(ordered_traces)} rows to {out_path}")

    if args.sample:
        compare_with_sample_output(out_path, DATASET_DIR / "sample_output.csv")


if __name__ == "__main__":
    main()
