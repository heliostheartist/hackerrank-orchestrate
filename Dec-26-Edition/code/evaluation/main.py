"""Deterministic Evaluator & Token Usage Reporter for the Marketing Budget Agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from gemini_client import estimate_cost_usd
from tools import DATASET_DIR, DatasetStore
from verifier import verify_and_normalize_plan

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _safe_json_loads(raw: str) -> tuple[Any, str | None]:
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, str(exc)


def _check_decision_metrics_accuracy(
    dms: list[dict[str, Any]],
    perf_data: dict[str, Any],
    objective: str,
) -> list[str]:
    """Compare reported decision_metrics_json values/statuses against SQLite ground truth at as_of."""
    issues: list[str] = []
    pm_map = {
        (pm["ad_variant_id"], pm["scope_id"]): pm
        for pm in perf_data.get("placement_metrics", [])
    }
    for dm in dms:
        if not isinstance(dm, dict):
            continue
        ad_id = dm.get("ad_variant_id")
        sid = dm.get("scope", {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        pm = pm_map.get((ad_id, sid))
        if not pm:
            continue

        rep_p = dm.get("primary", {})
        gt_p = pm["primary"]
        if rep_p.get("status") not in ("projected", gt_p["status"]):
            issues.append(
                f"primary status mismatch for ({ad_id},{sid}): got {rep_p.get('status')}, expected {gt_p['status']}"
            )
        elif (
            rep_p.get("status") == "confirmed"
            and gt_p["value"] is not None
            and isinstance(rep_p.get("value"), (int, float))
        ):
            # Allow slight rounding differences; net_value may use text-specified custom unit value
            if objective != "net_value" and abs(float(rep_p["value"]) - float(gt_p["value"])) > 0.15:
                issues.append(
                    f"primary value mismatch for ({ad_id},{sid}): got {rep_p['value']}, expected {gt_p['value']}"
                )

        rep_s = dm.get("secondary", {})
        gt_s = pm["secondary"]
        if rep_s.get("status") not in ("projected", gt_s["status"]):
            issues.append(
                f"secondary status mismatch for ({ad_id},{sid}): got {rep_s.get('status')}, expected {gt_s['status']}"
            )
        elif rep_s.get("status") == "confirmed":
            if rep_s.get("meets_limit") != gt_s["meets_limit"]:
                issues.append(
                    f"secondary meets_limit mismatch for ({ad_id},{sid}): got {rep_s.get('meets_limit')}, expected {gt_s['meets_limit']}"
                )
            if gt_s["value"] is not None and isinstance(rep_s.get("value"), (int, float)):
                if abs(float(rep_s["value"]) - float(gt_s["value"])) > 0.15:
                    issues.append(
                        f"secondary value mismatch for ({ad_id},{sid}): got {rep_s['value']}, expected {gt_s['value']}"
                    )
    return issues


def evaluate_run(
    csv_path: Path,
    requests_path: Path,
    traces_dir: Path,
    out_eval_path: Path,
    out_usage_path: Path,
) -> dict[str, Any]:
    """Evaluate output CSV + agent traces and generate evaluation.md and usage_report.md."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Output CSV not found: {csv_path}")

    store = DatasetStore()
    with requests_path.open(encoding="utf-8", newline="") as f:
        req_rows = list(csv.DictReader(f))
    req_by_cid = {r["case_id"]: r for r in req_rows}

    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if header != EXPECTED_HEADER:
            raise ValueError(f"CSV header mismatch: {header} != {EXPECTED_HEADER}")
        csv_rows = [dict(zip(header, row)) for row in reader]

    csv_by_cid = {r["case_id"]: r for r in csv_rows}

    verdicts: list[dict[str, Any]] = []
    model_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    )

    for req in req_rows:
        cid = req["case_id"]
        row = csv_by_cid.get(cid)
        trace_path = traces_dir / f"{cid}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None

        if trace:
            for lc in trace.get("llm_calls", []):
                m = lc.get("model", "unknown")
                model_stats[m]["calls"] += 1
                model_stats[m]["input_tokens"] += int(lc.get("prompt_tokens", 0))
                model_stats[m]["output_tokens"] += int(lc.get("output_tokens", 0))
                model_stats[m]["thoughts_tokens"] += int(lc.get("thoughts_tokens", 0))
                model_stats[m]["total_tokens"] += int(lc.get("total_tokens", 0))

        if row is None:
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence": "FAIL (missing row in output CSV)",
                    "reasoning": "FAIL (missing row)",
                    "decision": "FAIL (missing row)",
                    "tools_used": [],
                    "notes": ["Case missing from output CSV."],
                }
            )
            continue

        # Parse JSON columns
        parse_errs: list[str] = []
        parsed_plan: dict[str, Any] = {"rationale": row["rationale"]}
        try:
            parsed_plan["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
        except ValueError:
            parse_errs.append(f"Invalid unallocated_budget_usd={row['unallocated_budget_usd']!r}")
            parsed_plan["unallocated_budget_usd"] = None

        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            val, perr = _safe_json_loads(row[col])
            if perr:
                parse_errs.append(f"{col} JSON parse error: {perr}")
            parsed_plan[col] = val

        # Extract custom_unit_values from trace if agent passed any
        cuv = None
        cic = None
        tools_used = []
        if trace:
            for tc in trace.get("tool_calls", []):
                tools_used.append(tc.get("tool"))
                if tc.get("tool") == "compute_performance":
                    targs = tc.get("args") or {}
                    if targs.get("custom_unit_values"):
                        cuv = targs["custom_unit_values"]
                    if targs.get("custom_incentive_cost_usd") is not None:
                        cic = targs["custom_incentive_cost_usd"]

        perf_data = store.compute_performance(cid, custom_unit_values=cuv, custom_incentive_cost_usd=cic)
        valid_ids = store.get_all_valid_source_ids_for_case(cid)

        ok_hard, hard_errors, warnings, norm_plan = verify_and_normalize_plan(
            store, req, perf_data, valid_ids, parsed_plan
        )

        # 1. Evidence check
        ev_issues: list[str] = []
        if trace is not None:
            if "get_case_context" not in tools_used:
                ev_issues.append("missing get_case_context tool call")
            if "compute_performance" not in tools_used:
                ev_issues.append("missing compute_performance tool call")
            if (parsed_plan.get("creative_recommendations_json") or []) and "inspect_creative" not in tools_used:
                ev_issues.append("creative recommendation without inspect_creative call")
        cit_errs = [e for e in hard_errors if "source_id" in e or "comparison_id" in e or "evidence_refs_json" in e]
        ev_issues.extend(cit_errs)

        # 2. Reasoning check
        metric_issues = (
            _check_decision_metrics_accuracy(parsed_plan["decision_metrics_json"], perf_data, req["objective"])
            if isinstance(parsed_plan.get("decision_metrics_json"), list)
            else ["decision_metrics_json not a list"]
        )
        schema_reason_errs = [
            e
            for e in hard_errors
            if any(k in e for k in ("decision_metrics_json", "creative_recommendations_json", "comparisons_json", "rationale"))
        ]
        reasoning_hard = metric_issues + schema_reason_errs

        # 3. Decision check
        decision_errs = [
            e
            for e in hard_errors
            if any(k in e for k in ("allocations_json", "Budget", "budget", "scope", "unallocated"))
        ] + parse_errs

        ev_status = "FAIL" if ev_issues else "PASS"
        if reasoning_hard:
            rs_status = "FAIL"
        elif warnings:
            rs_status = "WARN"
        else:
            rs_status = "PASS"
        dec_status = "FAIL" if decision_errs else "PASS"

        if ev_status == "FAIL" or rs_status == "FAIL" or dec_status == "FAIL":
            overall = "FAIL"
        elif warnings or (trace and trace.get("used_fallback")):
            overall = "PASS_WITH_WARNINGS"
        else:
            overall = "PASS"

        notes = ev_issues + reasoning_hard + decision_errs + warnings
        if trace and trace.get("repaired"):
            notes.append("repaired_by_verifier_retry")
        if trace and trace.get("used_fallback"):
            notes.append("used_safe_deterministic_fallback")

        verdicts.append(
            {
                "case_id": cid,
                "verdict": overall,
                "evidence": ev_status if not ev_issues else f"FAIL ({'; '.join(ev_issues)})",
                "reasoning": rs_status if not reasoning_hard else f"FAIL ({'; '.join(reasoning_hard)})",
                "decision": dec_status if not decision_errs else f"FAIL ({'; '.join(decision_errs)})",
                "tools_used": tools_used,
                "notes": notes,
            }
        )

    # Write evaluation.md
    total = len(verdicts)
    n_pass = sum(1 for v in verdicts if v["verdict"] == "PASS")
    n_warn = sum(1 for v in verdicts if v["verdict"] == "PASS_WITH_WARNINGS")
    n_fail = sum(1 for v in verdicts if v["verdict"] == "FAIL")
    n_ev_pass = sum(1 for v in verdicts if v["evidence"].startswith("PASS"))
    n_rs_pass = sum(1 for v in verdicts if not v["reasoning"].startswith("FAIL"))
    n_dec_pass = sum(1 for v in verdicts if v["decision"].startswith("PASS"))

    eval_lines = [
        "# Evaluation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Evaluated CSV:** `{csv_path.name}` ({len(csv_rows)} data rows vs {len(req_rows)} requests)",
        f"- **Traces directory:** `{traces_dir}`",
        "",
        "## Summary",
        "",
        "| Metric | Count | Rate |",
        "| --- | ---: | ---: |",
        f"| Overall PASS | {n_pass} / {total} | {n_pass / total:.1%} |",
        f"| Overall PASS_WITH_WARNINGS | {n_warn} / {total} | {n_warn / total:.1%} |",
        f"| Overall FAIL | {n_fail} / {total} | {n_fail / total:.1%} |",
        f"| Evidence Check Pass | {n_ev_pass} / {total} | {n_ev_pass / total:.1%} |",
        f"| Reasoning Check Pass (no hard errors) | {n_rs_pass} / {total} | {n_rs_pass / total:.1%} |",
        f"| Decision Check Pass | {n_dec_pass} / {total} | {n_dec_pass / total:.1%} |",
        "",
        "## Per-Case Verdicts",
        "",
    ]
    for v in verdicts:
        tools_str = ", ".join(v["tools_used"]) if v["tools_used"] else "none (no trace)"
        note_str = " | ".join(v["notes"]) if v["notes"] else "All checks clean."
        eval_lines.append(
            f"- **{v['case_id']}** — **{v['verdict']}** | Evidence: `{v['evidence']}` | "
            f"Reasoning: `{v['reasoning']}` | Decision: `{v['decision']}` | "
            f"Tools: [{tools_str}] | Notes: {note_str}"
        )

    out_eval_path.parent.mkdir(parents=True, exist_ok=True)
    out_eval_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    # Write usage_report.md
    preindex_usage_path = CODE_DIR / "cache" / "creative_index_usage.json"
    pre_u = json.loads(preindex_usage_path.read_text(encoding="utf-8")) if preindex_usage_path.exists() else None
    if pre_u and pre_u.get("call_count", 0) > 0:
        pm = pre_u.get("model", "unknown")
        # Track pre-indexing separately in breakdown table
        pre_model_key = f"{pm} (creative pre-index)"
        model_stats[pre_model_key]["calls"] += int(pre_u.get("call_count", 0))
        model_stats[pre_model_key]["input_tokens"] += int(pre_u.get("input_tokens", 0))
        model_stats[pre_model_key]["output_tokens"] += int(pre_u.get("output_tokens", 0))
        model_stats[pre_model_key]["total_tokens"] += int(pre_u.get("total_tokens", 0))

    tot_calls = sum(s["calls"] for s in model_stats.values())
    tot_in = sum(s["input_tokens"] for s in model_stats.values())
    tot_out = sum(s["output_tokens"] for s in model_stats.values())
    tot_tok = sum(s["total_tokens"] for s in model_stats.values())
    tot_cost = 0.0
    for m_label, s in model_stats.items():
        base_m = m_label.split(" (")[0]
        s["cost_usd"] = estimate_cost_usd(base_m, s["input_tokens"], s["output_tokens"])
        tot_cost += s["cost_usd"]

    n_req = max(1, len(req_rows))
    usage_lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        "- **Provider:** Google Gemini API (`generativelanguage.googleapis.com/v1beta`)",
        f"- **Scored Requests in Run:** {len(req_rows)}",
        f"- **Total Model Calls:** {tot_calls}",
        f"- **Total Input Tokens:** {tot_in:,}",
        f"- **Total Output Tokens (incl. thoughts):** {tot_out:,}",
        f"- **Total Tokens:** {tot_tok:,}",
        f"- **Average Tokens per Request:** {tot_tok / n_req:,.1f}",
        f"- **Estimated Total Cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated Cost per Request (USD):** ${tot_cost / n_req:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if model_stats:
        for m_label, s in sorted(model_stats.items()):
            usage_lines.append(
                f"| `{m_label}` | {s['calls']:,} | {s['input_tokens']:,} | {s['output_tokens']:,} | "
                f"{s['total_tokens']:,} | ${s['cost_usd']:.4f} |"
            )
    else:
        usage_lines.append("| (no model calls recorded in traces) | 0 | 0 | 0 | 0 | $0.0000 |")

    usage_lines.extend(
        [
            "",
            "> Note: Cost estimates use standard Gemini API list rates per 1M input/output tokens and exclude any free-tier discounts.",
        ]
    )

    out_usage_path.parent.mkdir(parents=True, exist_ok=True)
    out_usage_path.write_text("\n".join(usage_lines) + "\n", encoding="utf-8")

    return {
        "total": total,
        "pass": n_pass,
        "warn": n_warn,
        "fail": n_fail,
        "total_tokens": tot_tok,
        "total_cost_usd": round(tot_cost, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent output CSV and traces")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--requests", type=Path, default=DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--traces-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--out-eval", type=Path, default=EVAL_DIR / "evaluation.md")
    parser.add_argument("--out-usage", type=Path, default=EVAL_DIR / "usage_report.md")
    args = parser.parse_args()

    summary = evaluate_run(
        csv_path=args.csv,
        requests_path=args.requests,
        traces_dir=args.traces_dir,
        out_eval_path=args.out_eval,
        out_usage_path=args.out_usage,
    )
    print(f"Evaluation complete: {summary}")


if __name__ == "__main__":
    main()

