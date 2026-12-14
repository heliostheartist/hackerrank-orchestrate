"""Hard-rule verifier, normalizer, reasoning checks, and safe deterministic fallback."""

from __future__ import annotations

import re
from typing import Any

from tools import DatasetStore

OUTPUT_FIELDS = (
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _clean_number(val: float) -> int | float:
    r = round(float(val), 2)
    return int(r) if abs(r - round(r)) < 1e-6 else r


def parse_timestamp_range_sec(ref: str) -> tuple[float, float] | None:
    """Parse MM:SS–MM:SS or MM:SS.d-MM:SS.d into (start_sec, end_sec)."""
    if not isinstance(ref, str):
        return None
    m = re.search(
        r"(\d{1,2}):(\d{2}(?:\.\d+)?)\s*[\u2013\u2014\-–—]\s*(\d{1,2}):(\d{2}(?:\.\d+)?)",
        ref,
    )
    if not m:
        return None
    s_min, s_sec, e_min, e_sec = m.groups()
    start = int(s_min) * 60 + float(s_sec)
    end = int(e_min) * 60 + float(e_sec)
    return start, end


def run_reasoning_warnings(
    store: DatasetStore,
    case_row: dict[str, str],
    perf_data: dict[str, Any],
    plan: dict[str, Any],
) -> list[str]:
    """Run the 4 lightweight reasoning/grounding checks + baseline deviation check."""
    warnings: list[str] = []
    cid = case_row["case_id"]
    question = case_row.get("question", "")

    # 0. Baseline deviation check (informational warning only)
    baseline_allocs = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
        for a in perf_data.get("baseline_suggestion", {}).get("allocations", [])
    }
    plan_allocs = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
        for a in plan.get("allocations_json", [])
        if _is_num(a.get("allocation_usd")) and float(a["allocation_usd"]) > 0
    }
    if plan_allocs != baseline_allocs:
        warnings.append(
            f"deviated_from_baseline: plan={sorted(plan_allocs.items())} vs baseline={sorted(baseline_allocs.items())}"
        )

    # 1. A/B element isolation check against ab_tests
    ab_map = {ab["comparison_id"]: ab for ab in perf_data.get("completed_ab_tests", [])}
    multi_var_cmps = []
    for cmp_obj in plan.get("comparisons_json", []):
        if cmp_obj.get("status") == "analyzed":
            cmp_id = cmp_obj.get("comparison_id")
            if cmp_id and cmp_id in ab_map:
                ab = ab_map[cmp_id]
                changed_txt = " ".join(arm.get("changed_element", "") for arm in ab.get("arms", []))
                # Check if changed_element indicates multiple confounded changes
                if re.search(r"\b(both|and|as well as|multiple)\b", changed_txt.lower()):
                    multi_var_cmps.append(cmp_id)
                varied_list = cmp_obj.get("varied", [])
                if len(varied_list) > 1 or any("," in v or " and " in v.lower() for v in varied_list):
                    multi_var_cmps.append(cmp_id)

    if multi_var_cmps and plan.get("creative_recommendations_json"):
        # Warn if there is no follow-up proposed test isolating a single element
        has_proposed = any(c.get("status") == "proposed" for c in plan.get("comparisons_json", []))
        if not has_proposed:
            warnings.append(
                f"ab_isolation_check: multi-variable comparison(s) {sorted(set(multi_var_cmps))} used without an isolating follow-up test"
            )

    # 2. Peer benchmark comparability check
    peer_ads = {pm["ad_variant_id"]: pm for pm in perf_data.get("peer_benchmarks", [])}
    client_countries = {
        pm["scope"]["country"] for pm in perf_data.get("placement_metrics", []) if pm.get("scope")
    }
    client_windows = {
        w
        for pm in perf_data.get("placement_metrics", [])
        for w in pm.get("secondary", {}).get("window_days", [])
    }
    cited_ids = {ref.get("source_id") for ref in plan.get("evidence_refs_json", [])}
    for peer_id, pm in peer_ads.items():
        if peer_id in cited_ids or any(did in cited_ids for did in pm.get("delivery_ids", [])):
            p_country = pm.get("peer_scope", {}).get("country")
            p_windows = set(pm.get("secondary", {}).get("window_days", []))
            if client_countries and p_country and p_country not in client_countries:
                warnings.append(
                    f"peer_comparability_country: peer {peer_id} ran in {p_country}, client in {sorted(client_countries)}"
                )
            if client_windows and p_windows and not (client_windows & p_windows):
                warnings.append(
                    f"peer_comparability_window: peer {peer_id} window_days={sorted(p_windows)} vs client={sorted(client_windows)}"
                )

    # 3. Language check (copy language + scope audience language)
    scope_langs = {
        pm["scope"]["language"]
        for pm in perf_data.get("placement_metrics", [])
        if pm.get("scope", {}).get("language")
    }
    if "language" in question.lower() or len(scope_langs) > 1:
        rat_low = (plan.get("rationale") or "").lower()
        if "language" not in rat_low and not any(
            tok in rat_low for tok in ("spanish", "english", "french", "hindi", "vietnamese", "es", "en")
        ):
            warnings.append("language_coverage_check: question/scopes involve language but rationale does not mention language")

    # 4. Video timestamp bounds & VSM alignment check
    ads_by_id = {a["ad_id"]: a for a in store.get_campaign_ads(case_row["campaign_id"])}
    creative_data = store.inspect_creative(cid)
    vsm_by_ad = {
        item["ad_id"]: item.get("video_segments", []) for item in creative_data.get("creatives", [])
    }
    for cr in plan.get("creative_recommendations_json", []):
        ref = cr.get("reference")
        ts = parse_timestamp_range_sec(ref) if ref else None
        ad_id = cr.get("ad_variant_id")
        if ts and ad_id and ad_id in ads_by_id:
            start_s, end_s = ts
            if end_s <= start_s or start_s < 0:
                warnings.append(f"timestamp_invalid_range: {ad_id} ref={ref}")
            for mf in ads_by_id[ad_id].get("media_files", []):
                if mf.lower().endswith(".mp4"):
                    dur = store.get_video_duration(mf)
                    if dur is not None and end_s > dur + 0.25:
                        warnings.append(f"timestamp_exceeds_duration: {ad_id} ref={ref} > duration={dur}s")
            segs = vsm_by_ad.get(ad_id, [])
            if segs:
                matched = any(
                    abs(start_s - s["segment_start_ms"] / 1000.0) < 0.2
                    and abs(end_s - s["segment_end_ms"] / 1000.0) < 0.2
                    for s in segs
                )
                if not matched:
                    warnings.append(f"timestamp_not_exact_vsm_segment: {ad_id} ref={ref}")

    # 5. Feasibility arithmetic check on proposed comparisons
    unalloc = float(plan.get("unallocated_budget_usd", 0.0))
    for cmp_obj in plan.get("comparisons_json", []):
        if cmp_obj.get("status") == "proposed" and "estimated_cost_usd" in cmp_obj:
            est = cmp_obj.get("estimated_cost_usd")
            avail = cmp_obj.get("available_for_test_usd")
            fits = cmp_obj.get("fits_budget")
            if _is_num(avail) and abs(float(avail) - unalloc) > 0.05:
                warnings.append(
                    f"test_available_mismatch: available_for_test_usd={avail} != unallocated={unalloc}"
                )
            if _is_num(est) and _is_num(avail) and isinstance(fits, bool):
                expected_fits = float(est) <= float(avail) + 1e-6
                if fits != expected_fits:
                    warnings.append(
                        f"test_fits_budget_mismatch: est={est}, avail={avail}, fits_budget={fits}"
                    )

    return warnings


def _coerce_str_list(val: Any) -> Any:
    """Coerce a string or list of dicts/primitives into a list[str] when needed."""
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                parts = [str(v) for v in item.values() if v is not None]
                if parts:
                    out.append(": ".join(parts))
            elif item is not None:
                out.append(str(item))
        return out
    return val


def _normalize_raw_plan(raw_plan: dict[str, Any], perf_data: dict[str, Any]) -> dict[str, Any]:
    """Normalize common LLM synonym keys into the canonical output.csv schema."""
    out = dict(raw_plan)

    # 1. allocations_json
    if isinstance(out.get("allocations_json"), list):
        norm_allocs = []
        for item in out["allocations_json"]:
            if not isinstance(item, dict):
                norm_allocs.append(item)
                continue
            it = dict(item)
            if "ad_variant_id" not in it and "ad_id" in it:
                it["ad_variant_id"] = it.pop("ad_id")
            if "scope" not in it and isinstance(it.get("scope_id"), str):
                it["scope"] = {"scope_id": it.pop("scope_id")}
            amt = it.get("allocation_usd")
            if _is_num(amt) and float(amt) == 0:
                continue
            norm_allocs.append(it)
        out["allocations_json"] = norm_allocs

    # 2. decision_metrics_json (auto-populate from perf_data if empty/missing when plan has rationale/allocations)
    if (
        (out.get("decision_metrics_json") is None or out.get("decision_metrics_json") == [])
        and "allocations_json" in out
        and "rationale" in out
        and perf_data.get("placement_metrics")
    ):
        out["decision_metrics_json"] = [
            {
                "ad_variant_id": pm["ad_variant_id"],
                "scope": {"scope_id": pm["scope_id"]},
                "spend_usd": pm["spend_usd"],
                "qualifying_outcomes": pm["qualifying_outcomes"],
                "primary": pm["primary"],
                "secondary": {
                    k: pm["secondary"][k]
                    for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")
                },
            }
            for pm in perf_data["placement_metrics"]
        ]
    elif isinstance(out.get("decision_metrics_json"), list):
        norm_dms = []
        for item in out["decision_metrics_json"]:
            if not isinstance(item, dict):
                norm_dms.append(item)
                continue
            it = dict(item)
            if "ad_variant_id" not in it and "ad_id" in it:
                it["ad_variant_id"] = it.pop("ad_id")
            if "scope" not in it and isinstance(it.get("scope_id"), str):
                it["scope"] = {"scope_id": it.pop("scope_id")}
            norm_dms.append(it)
        out["decision_metrics_json"] = norm_dms

    # 3. creative_recommendations_json
    if isinstance(out.get("creative_recommendations_json"), list):
        norm_crs = []
        for item in out["creative_recommendations_json"]:
            if not isinstance(item, dict):
                norm_crs.append(item)
                continue
            it = dict(item)
            if "ad_variant_id" not in it:
                it["ad_variant_id"] = it.pop("ad_id", None)
            if not it.get("element"):
                for syn in ("target", "component", "part", "creative_element", "field"):
                    if isinstance(it.get(syn), str) and it[syn].strip():
                        it["element"] = it.pop(syn)
                        break
            if not it.get("proposed_change"):
                for syn in ("change", "recommendation", "action", "edit", "suggestion", "proposal"):
                    if isinstance(it.get(syn), str) and it[syn].strip():
                        it["proposed_change"] = it.pop(syn)
                        break
            for stray in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                it.pop(stray, None)
            norm_crs.append(it)
        out["creative_recommendations_json"] = norm_crs

    # 4. comparisons_json
    if isinstance(out.get("comparisons_json"), list):
        norm_cmps = []
        for item in out["comparisons_json"]:
            if not isinstance(item, dict):
                norm_cmps.append(item)
                continue
            it = dict(item)
            st = str(it.get("status", "")).strip().lower()
            if st in ("completed", "done", "existing", "historical"):
                it["status"] = "analyzed"
            elif st in ("future", "recommended", "planned", "new"):
                it["status"] = "proposed"
            elif not st:
                it["status"] = "analyzed" if it.get("comparison_id") else "proposed"

            for lk in ("arms", "varied", "held_fixed"):
                if lk in it:
                    it[lk] = _coerce_str_list(it[lk])
                elif lk == "arms" and isinstance(it.get("variants"), list):
                    it["arms"] = _coerce_str_list(it.pop("variants"))

            if it.get("status") == "analyzed":
                if not it.get("finding"):
                    for syn in ("analysis", "summary", "result", "conclusion", "findings", "details"):
                        if isinstance(it.get(syn), str) and it[syn].strip():
                            it["finding"] = it.pop(syn)
                            break
            elif it.get("status") == "proposed":
                it["comparison_id"] = None
                if not it.get("decision_rule"):
                    for syn in ("rule", "switch_rule", "criteria", "success_criteria", "recommendation", "finding", "explanation"):
                        if isinstance(it.get(syn), str) and it[syn].strip():
                            it["decision_rule"] = it.pop(syn)
                            break
            norm_cmps.append(it)
        out["comparisons_json"] = norm_cmps

    # 5. evidence_refs_json
    if isinstance(out.get("evidence_refs_json"), list):
        norm_refs = []
        for item in out["evidence_refs_json"]:
            if not isinstance(item, dict):
                norm_refs.append(item)
                continue
            it = dict(item)
            if "source_id" not in it:
                for syn in ("id", "ref", "record_id"):
                    if isinstance(it.get(syn), str) and it[syn].strip():
                        it["source_id"] = it.pop(syn)
                        break
            if "detail" not in it:
                for syn in ("note", "reason", "claim", "support", "description"):
                    if isinstance(it.get(syn), str) and it[syn].strip():
                        it["detail"] = it.pop(syn)
                        break
            norm_refs.append(it)
        out["evidence_refs_json"] = norm_refs

    return out


def verify_and_normalize_plan(
    store: DatasetStore,
    case_row: dict[str, str],
    perf_data: dict[str, Any],
    valid_source_ids: set[str],
    raw_plan: dict[str, Any],
) -> tuple[bool, list[str], list[str], dict[str, Any]]:
    """Validate hard constraints and JSON schema. Returns (is_valid, hard_errors, warnings, normalized_plan)."""
    hard_errors: list[str] = []
    if not isinstance(raw_plan, dict):
        return False, ["Output is not a JSON object."], [], {}

    norm_input = _normalize_raw_plan(raw_plan, perf_data)
    plan: dict[str, Any] = {}
    for k in OUTPUT_FIELDS:
        if k not in norm_input:
            hard_errors.append(f"Missing required field '{k}'.")
        plan[k] = norm_input.get(k)

    budget = float(case_row["budget_usd"])
    scopes = {s["scope_id"]: s for s in store.get_case_scopes(case_row["case_id"])}
    ads = {a["ad_id"]: a for a in store.get_campaign_ads(case_row["campaign_id"])}
    pm_map = {
        (pm["ad_variant_id"], pm["scope_id"]): pm for pm in perf_data.get("placement_metrics", [])
    }

    # 1. allocations_json
    allocs = plan.get("allocations_json")
    total_alloc = 0.0
    spend_by_scope: dict[str, float] = {}
    seen_alloc_pairs: set[tuple[str, str]] = set()
    if not isinstance(allocs, list):
        hard_errors.append("allocations_json must be a JSON array.")
    else:
        for i, item in enumerate(allocs):
            if not isinstance(item, dict):
                hard_errors.append(f"allocations_json[{i}] must be an object.")
                continue
            ad_id = item.get("ad_variant_id")
            sc_obj = item.get("scope")
            sid = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
            amt = item.get("allocation_usd")
            if not isinstance(ad_id, str) or not isinstance(sid, str) or not _is_num(amt):
                hard_errors.append(
                    f"allocations_json[{i}] must have string ad_variant_id, scope.scope_id, and numeric allocation_usd."
                )
                continue
            amt_f = float(amt)
            if amt_f < 0:
                hard_errors.append(f"allocations_json[{i}] has negative allocation_usd={amt_f}.")
                continue
            if amt_f == 0:
                hard_errors.append(
                    f"allocations_json[{i}] has allocation_usd=0; omit unfunded placements from allocations_json."
                )
                continue

            pair = (ad_id, sid)
            if pair in seen_alloc_pairs:
                hard_errors.append(f"Duplicate allocation for {pair}.")
            seen_alloc_pairs.add(pair)

            sc = scopes.get(sid)
            if not sc:
                hard_errors.append(f"allocations_json[{i}] references unknown scope_id '{sid}'.")
            elif sc["eligible"] != 1:
                hard_errors.append(f"allocations_json[{i}] funds ineligible scope_id '{sid}'.")

            ad = ads.get(ad_id)
            if not ad:
                hard_errors.append(f"allocations_json[{i}] references unknown ad_variant_id '{ad_id}'.")
            elif ad["ad_source"] != "campaign":
                hard_errors.append(f"allocations_json[{i}] funds peer ad '{ad_id}' (only campaign ads allowed).")

            pm = pm_map.get(pair)
            if not pm:
                hard_errors.append(
                    f"allocations_json[{i}] funds {pair} which has no historical delivery by as_of={case_row['as_of']}."
                )
            else:
                p_status = pm["primary"]["status"]
                s_status = pm["secondary"]["status"]
                meets = pm["secondary"]["meets_limit"]
                if p_status in {"pending", "unavailable"}:
                    hard_errors.append(
                        f"allocations_json[{i}] funds {pair} with primary status '{p_status}'."
                    )
                if s_status in {"pending", "unavailable"} or meets is False:
                    hard_errors.append(
                        f"allocations_json[{i}] funds {pair} with secondary status='{s_status}', meets_limit={meets}."
                    )
                lim = pm.get("active_ad_limit")
                if lim and lim.get("effective_cap_usd") is not None:
                    cap = float(lim["effective_cap_usd"])
                    if amt_f > cap + 1e-6:
                        hard_errors.append(
                            f"allocations_json[{i}] allocates ${amt_f} to {pair}, exceeding ad_limit cap ${cap}."
                        )

            total_alloc += amt_f
            spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt_f

    for sid, sp in spend_by_scope.items():
        sc = scopes.get(sid)
        if sc and sc["max_spend_usd"] is not None and sp > float(sc["max_spend_usd"]) + 1e-6:
            hard_errors.append(
                f"Total spend ${sp:.2f} in scope '{sid}' exceeds scope max_spend_usd=${sc['max_spend_usd']}."
            )

    if total_alloc > budget + 1e-6:
        hard_errors.append(f"Total allocated ${total_alloc:.2f} exceeds budget_usd=${budget:.2f}.")

    unalloc = plan.get("unallocated_budget_usd")
    expected_unalloc = round(max(0.0, budget - total_alloc), 2)
    if not _is_num(unalloc):
        hard_errors.append("unallocated_budget_usd must be numeric.")
    else:
        if abs((total_alloc + float(unalloc)) - budget) > 0.02:
            hard_errors.append(
                f"Budget mismatch: sum(allocations)={total_alloc:.2f} + unallocated={float(unalloc):.2f} != budget={budget:.2f}. "
                "Remember: unallocated_budget_usd is computed from rollout allocations only (do not subtract future test costs)."
            )
        else:
            plan["unallocated_budget_usd"] = _clean_number(expected_unalloc)

    # 2. decision_metrics_json
    dms = plan.get("decision_metrics_json")
    if not isinstance(dms, list):
        hard_errors.append("decision_metrics_json must be a JSON array.")
    else:
        for i, dm in enumerate(dms):
            if not isinstance(dm, dict):
                hard_errors.append(f"decision_metrics_json[{i}] must be an object.")
                continue
            sc_obj = dm.get("scope")
            if not isinstance(dm.get("ad_variant_id"), str) or not (
                isinstance(sc_obj, dict) and isinstance(sc_obj.get("scope_id"), str)
            ):
                hard_errors.append(f"decision_metrics_json[{i}] requires ad_variant_id and scope.scope_id.")
            prim = dm.get("primary")
            sec = dm.get("secondary")
            if not isinstance(prim, dict):
                hard_errors.append(f"decision_metrics_json[{i}].primary must be an object.")
            else:
                for rk in ("name", "value", "unit", "status"):
                    if rk not in prim:
                        hard_errors.append(f"decision_metrics_json[{i}].primary missing '{rk}'.")
                st = prim.get("status")
                if st not in VALID_METRIC_STATUSES:
                    hard_errors.append(f"decision_metrics_json[{i}].primary invalid status '{st}'.")
                elif st in {"pending", "unavailable"} and prim.get("value") is not None:
                    hard_errors.append(
                        f"decision_metrics_json[{i}].primary has status '{st}' so value MUST be null (not 0 or number)."
                    )
            if not isinstance(sec, dict):
                hard_errors.append(f"decision_metrics_json[{i}].secondary must be an object.")
            else:
                for rk in ("name", "value", "unit", "status", "operator", "limit", "meets_limit"):
                    if rk not in sec:
                        hard_errors.append(f"decision_metrics_json[{i}].secondary missing '{rk}'.")
                st = sec.get("status")
                if st not in VALID_METRIC_STATUSES:
                    hard_errors.append(f"decision_metrics_json[{i}].secondary invalid status '{st}'.")
                elif st in {"pending", "unavailable"}:
                    if sec.get("value") is not None:
                        hard_errors.append(
                            f"decision_metrics_json[{i}].secondary has status '{st}' so value MUST be null."
                        )
                    if sec.get("meets_limit") is not None:
                        hard_errors.append(
                            f"decision_metrics_json[{i}].secondary has status '{st}' so meets_limit MUST be null."
                        )

    # 3. creative_recommendations_json
    crs = plan.get("creative_recommendations_json")
    if not isinstance(crs, list):
        hard_errors.append("creative_recommendations_json must be a JSON array.")
    else:
        for i, cr in enumerate(crs):
            if not isinstance(cr, dict):
                hard_errors.append(f"creative_recommendations_json[{i}] must be an object.")
                continue
            if "ad_variant_id" not in cr or (
                cr["ad_variant_id"] is not None and not isinstance(cr["ad_variant_id"], str)
            ):
                hard_errors.append(
                    f"creative_recommendations_json[{i}].ad_variant_id must be a string or null."
                )
            elif isinstance(cr["ad_variant_id"], str) and cr["ad_variant_id"] not in ads:
                hard_errors.append(
                    f"creative_recommendations_json[{i}].ad_variant_id '{cr['ad_variant_id']}' not in campaign ads."
                )
            if not isinstance(cr.get("element"), str) or not cr["element"].strip():
                hard_errors.append(f"creative_recommendations_json[{i}].element must be a non-empty string.")
            if not isinstance(cr.get("proposed_change"), str) or not cr["proposed_change"].strip():
                hard_errors.append(
                    f"creative_recommendations_json[{i}].proposed_change must be a non-empty string."
                )
            if cr.get("source_id") is not None and cr["source_id"] not in valid_source_ids:
                hard_errors.append(
                    f"creative_recommendations_json[{i}].source_id '{cr['source_id']}' is not a valid ID at as_of."
                )

    # 4. comparisons_json
    cmps = plan.get("comparisons_json")
    if not isinstance(cmps, list):
        hard_errors.append("comparisons_json must be a JSON array.")
    else:
        for i, cm in enumerate(cmps):
            if not isinstance(cm, dict):
                hard_errors.append(f"comparisons_json[{i}] must be an object.")
                continue
            st = cm.get("status")
            if st not in {"analyzed", "proposed"}:
                hard_errors.append(f"comparisons_json[{i}].status must be 'analyzed' or 'proposed'.")
            for lk in ("arms", "varied", "held_fixed"):
                val = cm.get(lk)
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    hard_errors.append(f"comparisons_json[{i}].{lk} must be a list of strings.")
            if st == "analyzed":
                cid_ref = cm.get("comparison_id")
                if not isinstance(cid_ref, str) or cid_ref not in valid_source_ids:
                    hard_errors.append(
                        f"comparisons_json[{i}] analyzed comparison_id '{cid_ref}' is missing or invalid at as_of."
                    )
                if not isinstance(cm.get("finding"), str) or not cm["finding"].strip():
                    hard_errors.append(f"comparisons_json[{i}] analyzed must include non-empty 'finding'.")
            elif st == "proposed":
                if cm.get("comparison_id") is not None:
                    hard_errors.append(f"comparisons_json[{i}] proposed comparison_id must be null.")
                if not isinstance(cm.get("decision_rule"), str) or not cm["decision_rule"].strip():
                    hard_errors.append(f"comparisons_json[{i}] proposed must include non-empty 'decision_rule'.")

    # 5. evidence_refs_json
    refs = plan.get("evidence_refs_json")
    if not isinstance(refs, list) or len(refs) == 0:
        hard_errors.append("evidence_refs_json must be a non-empty JSON array.")
    else:
        for i, ref in enumerate(refs):
            if not isinstance(ref, dict):
                hard_errors.append(f"evidence_refs_json[{i}] must be an object.")
                continue
            sid = ref.get("source_id")
            det = ref.get("detail")
            if not isinstance(sid, str) or not sid:
                hard_errors.append(f"evidence_refs_json[{i}].source_id must be a non-empty string.")
            elif sid not in valid_source_ids:
                hard_errors.append(
                    f"evidence_refs_json[{i}].source_id '{sid}' does not exist or is not visible at as_of={case_row['as_of']}."
                )
            if not isinstance(det, str) or not det.strip():
                hard_errors.append(f"evidence_refs_json[{i}].detail must be a non-empty string.")

    # 6. rationale
    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        hard_errors.append("rationale must be a non-empty string.")

    warnings: list[str] = []
    if not hard_errors:
        warnings = run_reasoning_warnings(store, case_row, perf_data, plan)

    return len(hard_errors) == 0, hard_errors, warnings, plan


def build_safe_fallback_plan(
    store: DatasetStore,
    case_row: dict[str, str],
    perf_data: dict[str, Any],
    valid_source_ids: set[str],
    partial_llm_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic safe fallback using baseline_suggestion for numeric allocation & metrics."""
    baseline = perf_data.get("baseline_suggestion", {})
    allocs = baseline.get("allocations", [])
    unalloc = _clean_number(baseline.get("unallocated_budget_usd", float(case_row["budget_usd"])))

    dms = []
    refs = [
        {
            "source_id": case_row["case_id"],
            "detail": (
                f"Budget ${case_row['budget_usd']}, objective {case_row['objective']}, "
                f"limit {case_row['secondary_metric']} {case_row['secondary_operator']} {case_row['secondary_limit_pct']}%"
            ),
        }
    ]
    seen_ref_ids = {case_row["case_id"]}

    for pm in perf_data.get("placement_metrics", []):
        dms.append(
            {
                "ad_variant_id": pm["ad_variant_id"],
                "scope": {"scope_id": pm["scope_id"]},
                "spend_usd": pm["spend_usd"],
                "qualifying_outcomes": pm["qualifying_outcomes"],
                "primary": pm["primary"],
                "secondary": {
                    k: pm["secondary"][k]
                    for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")
                },
            }
        )
        for rid in pm.get("outcome_report_ids", []) + pm.get("secondary_report_ids", []):
            if rid in valid_source_ids and rid not in seen_ref_ids:
                seen_ref_ids.add(rid)
                refs.append({"source_id": rid, "detail": f"Metrics for {pm['ad_variant_id']} in {pm['scope_id']}"})
        lim = pm.get("active_ad_limit")
        if lim and lim.get("limit_id") in valid_source_ids and lim["limit_id"] not in seen_ref_ids:
            seen_ref_ids.add(lim["limit_id"])
            refs.append({"source_id": lim["limit_id"], "detail": lim["reason"]})

    # Preserve valid qualitative fields from partial_llm_plan if available
    creative_recs: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    rationale = ""
    if isinstance(partial_llm_plan, dict):
        norm_partial = _normalize_raw_plan(partial_llm_plan, perf_data)
        if isinstance(norm_partial.get("creative_recommendations_json"), list):
            for cr in norm_partial["creative_recommendations_json"]:
                if isinstance(cr, dict) and isinstance(cr.get("element"), str) and isinstance(cr.get("proposed_change"), str):
                    cr_copy = dict(cr)
                    if cr_copy.get("source_id") not in valid_source_ids:
                        cr_copy.pop("source_id", None)
                    creative_recs.append(cr_copy)
        if isinstance(norm_partial.get("comparisons_json"), list):
            for cm in norm_partial["comparisons_json"]:
                if not isinstance(cm, dict) or cm.get("status") not in {"analyzed", "proposed"}:
                    continue
                if not all(isinstance(cm.get(k), list) for k in ("arms", "varied", "held_fixed")):
                    continue
                if cm["status"] == "analyzed":
                    if cm.get("comparison_id") not in valid_source_ids or not (isinstance(cm.get("finding"), str) and cm["finding"].strip()):
                        continue
                else:
                    if not (isinstance(cm.get("decision_rule"), str) and cm["decision_rule"].strip()):
                        continue
                comparisons.append(cm)
        if isinstance(norm_partial.get("rationale"), str) and norm_partial["rationale"].strip():
            rationale = norm_partial["rationale"].strip()

    if not rationale:
        if allocs:
            summary = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})" for a in allocs
            )
            rationale = (
                f"Allocated budget to eligible confirmed placements passing the {case_row['secondary_metric']} "
                f"limit ({summary}), leaving ${unalloc} unallocated."
            )
        else:
            rationale = (
                f"Left the ${unalloc} budget unallocated because no eligible placement had confirmed outcomes "
                f"satisfying the {case_row['secondary_metric']} limit as of {case_row['as_of']}."
            )

    return {
        "allocations_json": allocs,
        "unallocated_budget_usd": unalloc,
        "decision_metrics_json": dms,
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": refs,
        "rationale": rationale,
    }

