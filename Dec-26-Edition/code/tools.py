"""Core deterministic data tools, cutoff-enforced SQL queries, and baseline solver."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import subprocess
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CODE_DIR = Path(__file__).resolve().parent
CREATIVE_INDEX_PATH = CODE_DIR / "cache" / "creative_index.json"

DB_NAMES = (
    "case_scopes.sqlite",
    "ads.sqlite",
    "ad_limits.sqlite",
    "delivery_report.sqlite",
    "outcome_reports.sqlite",
    "secondary_reports.sqlite",
    "ab_tests.sqlite",
    "video_segment_metrics.sqlite",
)


def parse_media_paths(raw_media_path: str | None) -> list[str]:
    """Parse single or newline-separated media paths from ads.sqlite."""
    if not raw_media_path:
        return []
    return [line.strip() for line in raw_media_path.splitlines() if line.strip()]


def detect_media_type(media_files: list[str]) -> str:
    """Classify creative asset type from its media file paths."""
    if not media_files:
        return "text"
    if any(p.lower().endswith(".mp4") for p in media_files):
        return "video"
    if len(media_files) > 1:
        return "carousel"
    return "image"


def format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d matching sample_output.csv."""
    total_sec = ms / 1000.0
    minutes = int(total_sec // 60)
    rem_sec = total_sec - minutes * 60
    if abs(rem_sec - round(rem_sec)) < 1e-6:
        return f"{minutes:02d}:{int(round(rem_sec)):02d}"
    return f"{minutes:02d}:{rem_sec:04.1f}"


def format_ts_range(start_ms: int, end_ms: int) -> str:
    """Format a segment range like 00:03–00:04 or 00:04–00:07.8."""
    return f"{format_ms_timestamp(start_ms)}\u2013{format_ms_timestamp(end_ms)}"


def detect_language_hint(text: str | None) -> str:
    """Lightweight heuristic language hint for ad copy/CTA inspection."""
    if not text or not text.strip():
        return "none"
    t = text.strip()
    if re.search(r"[\u0900-\u097F]", t):
        return "hi (Devanagari)"
    if re.search(r"[\u4e00-\u9fff]", t):
        return "zh"
    if re.search(
        r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
        t.lower(),
    ):
        return "vi"
    if re.search(r"[ñ¿¡]|(\b(?:para|con|los|las|una|por|tu|envío|gratis|compra)\b)", t.lower()):
        return "es"
    if re.search(r"[àâçéèêëîïôûùüÿœæ]|(\b(?:avec|pour|les|des|une|votre|découvrez)\b)", t.lower()):
        return "fr"
    return "en"


def probe_video_duration_sec(rel_media_path: str) -> float | None:
    """Measure video duration in seconds via ffprobe."""
    full_path = DATASET_DIR / rel_media_path
    if not full_path.exists():
        return None
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(full_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return round(float(proc.stdout.strip()), 2)
    except Exception:
        return None
    return None


class DatasetStore:
    """Thread-safe read-only accessor for all challenge inputs and cached creatives."""

    def __init__(self, dataset_dir: Path = DATASET_DIR, creative_index_path: Path = CREATIVE_INDEX_PATH):
        self.dataset_dir = Path(dataset_dir)
        self.creative_index_path = Path(creative_index_path)
        self._local = threading.local()
        self._briefs_by_campaign: dict[str, dict[str, str]] = {}
        self._requests_by_case: dict[str, dict[str, str]] = {}
        self._sample_requests_by_case: dict[str, dict[str, str]] = {}
        self._creative_index: dict[str, dict[str, Any]] = {}
        self._duration_cache: dict[str, float | None] = {}
        self._lock = threading.Lock()
        self._load_static_files()

    def _load_static_files(self) -> None:
        # Map campaign_id -> brief path & text
        for md_path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                self._briefs_by_campaign[m.group(1)] = {
                    "filename": md_path.name,
                    "text": text,
                }

        for attr, fname in (
            ("_requests_by_case", "marketing_requests.csv"),
            ("_sample_requests_by_case", "sample_marketing_requests.csv"),
        ):
            csv_path = self.dataset_dir / fname
            if csv_path.exists():
                mapping = {}
                with csv_path.open(encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        mapping[row["case_id"]] = row
                setattr(self, attr, mapping)

        self.reload_creative_index()

    def reload_creative_index(self) -> None:
        if self.creative_index_path.exists():
            try:
                data = json.loads(self.creative_index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._creative_index = data
            except Exception:
                self._creative_index = {}

    def _conn(self, db_name: str) -> sqlite3.Connection:
        conns = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        if db_name not in conns:
            db_path = self.dataset_dir / db_name
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conns[db_name] = conn
        return conns[db_name]

    def get_request_row(self, case_id: str) -> dict[str, str]:
        if case_id in self._requests_by_case:
            return dict(self._requests_by_case[case_id])
        if case_id in self._sample_requests_by_case:
            return dict(self._sample_requests_by_case[case_id])
        raise KeyError(f"Unknown case_id: {case_id}")

    def list_requests(self, sample: bool = False) -> list[dict[str, str]]:
        fname = "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
        with (self.dataset_dir / fname).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_video_duration(self, rel_media_path: str) -> float | None:
        # Check creative_index first
        with self._lock:
            if rel_media_path in self._duration_cache:
                return self._duration_cache[rel_media_path]
        dur = probe_video_duration_sec(rel_media_path)
        with self._lock:
            self._duration_cache[rel_media_path] = dur
        return dur

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        rows = self._conn("ads.sqlite").execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
            (campaign_id,),
        ).fetchall()
        vsm_conn = self._conn("video_segment_metrics.sqlite")
        del_conn = self._conn("delivery_report.sqlite")
        vsm_dids = {
            r[0] for r in vsm_conn.execute("SELECT DISTINCT delivery_id FROM video_segment_metrics").fetchall()
        }
        ads_out = []
        for row in rows:
            d = dict(row)
            media_files = parse_media_paths(d.get("media_path"))
            ad_dids = {
                r[0]
                for r in del_conn.execute(
                    "SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (d["ad_id"],)
                ).fetchall()
            }
            ads_out.append(
                {
                    "ad_id": d["ad_id"],
                    "campaign_id": d["campaign_id"],
                    "brand": d["brand"],
                    "ad_source": d["ad_source"],
                    "ad_copy": d["ad_copy"],
                    "cta": d["cta"],
                    "copy_language_hint": detect_language_hint(d["ad_copy"]),
                    "media_files": media_files,
                    "media_type": detect_media_type(media_files),
                    "has_video_segments": bool(ad_dids & vsm_dids),
                }
            )
        return ads_out

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn("case_scopes.sqlite").execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY eligible DESC, scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tool 1: get_case_context
    # ------------------------------------------------------------------
    def get_case_context(self, case_id: str) -> dict[str, Any]:
        req = self.get_request_row(case_id)
        brief = self._briefs_by_campaign.get(req["campaign_id"], {"filename": "", "text": ""})
        scopes = self.get_case_scopes(case_id)
        ads = self.get_campaign_ads(req["campaign_id"])
        return {
            "request": {
                "case_id": req["case_id"],
                "campaign_id": req["campaign_id"],
                "question": req["question"],
                "as_of": req["as_of"],
                "decision_deadline": req["decision_deadline"],
                "budget_usd": float(req["budget_usd"]),
                "objective": req["objective"],
                "success_event": req["success_event"],
                "outcome_value_usd": float(req["outcome_value_usd"]) if req["outcome_value_usd"] else None,
                "incentive_cost_usd": float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else None,
                "secondary_metric": req["secondary_metric"],
                "secondary_operator": req["secondary_operator"],
                "secondary_limit_pct": float(req["secondary_limit_pct"]),
            },
            "campaign_brief_file": brief["filename"],
            "campaign_brief": brief["text"],
            "client_scopes": scopes,
            "ads": ads,
        }

    # ------------------------------------------------------------------
    # Internal metric aggregation helper
    # ------------------------------------------------------------------
    def _aggregate_pair_metrics(
        self,
        ad_id: str,
        scope_id: str,
        dels: list[dict[str, Any]],
        as_of: str,
        objective: str,
        success_event: str,
        sec_metric: str,
        sec_op: str,
        sec_lim: float,
        unit_value: float | None,
        incentive_cost: float,
    ) -> dict[str, Any]:
        con_out = self._conn("outcome_reports.sqlite")
        con_sec = self._conn("secondary_reports.sqlite")

        total_spend = round(sum(float(d["spend_usd"]) for d in dels), 2)
        total_impressions = sum(int(d["impressions"]) for d in dels)
        total_clicks = sum(int(d["clicks"]) for d in dels)
        total_video_starts = sum(int(d["video_starts"]) for d in dels if d["video_starts"] is not None)

        funnel_counts: dict[str, int] = defaultdict(int)
        outcome_report_ids: list[str] = []
        secondary_report_ids: list[str] = []
        measurement_defs: set[str] = set()
        pending_settle_dates: list[str] = []

        total_outcomes = 0
        outcome_all_settled = True
        outcome_has_any = False

        sec_num = 0
        sec_den = 0
        sec_window_days: set[int] = set()
        sec_all_settled = True
        sec_has_any = False

        for d in dels:
            did = d["delivery_id"]
            # Funnel events reported <= as_of (latest per event)
            frows = con_out.execute(
                """SELECT report_id, event, count, reported_on FROM outcome_reports
                   WHERE delivery_id = ? AND stage = 'funnel' AND reported_on <= ?
                   ORDER BY event, reported_on DESC, rowid DESC""",
                (did, as_of),
            ).fetchall()
            seen_events = set()
            for fr in frows:
                ev = fr["event"]
                if ev in seen_events:
                    continue
                seen_events.add(ev)
                if fr["count"] is not None:
                    funnel_counts[ev] += int(fr["count"])
                    outcome_report_ids.append(fr["report_id"])

            # Primary outcome report reported <= as_of (latest snapshot supersedes earlier)
            orow = con_out.execute(
                """SELECT * FROM outcome_reports
                   WHERE delivery_id = ? AND event = ? AND stage = 'outcome' AND reported_on <= ?
                   ORDER BY reported_on DESC, rowid DESC LIMIT 1""",
                (did, success_event, as_of),
            ).fetchone()
            if orow:
                outcome_has_any = True
                outcome_report_ids.append(orow["report_id"])
                if orow["measurement_definition"]:
                    measurement_defs.add(orow["measurement_definition"])
                if orow["count"] is None or (orow["settles_on"] and orow["settles_on"] > as_of):
                    outcome_all_settled = False
                    if orow["settles_on"]:
                        pending_settle_dates.append(orow["settles_on"])
                else:
                    total_outcomes += int(orow["count"])
            else:
                outcome_all_settled = False

            # Secondary report reported <= as_of (latest snapshot supersedes earlier)
            srow = con_sec.execute(
                """SELECT * FROM secondary_reports
                   WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
                   ORDER BY reported_on DESC, rowid DESC LIMIT 1""",
                (did, sec_metric, as_of),
            ).fetchone()
            if srow:
                sec_has_any = True
                secondary_report_ids.append(srow["report_id"])
                sec_window_days.add(int(srow["window_days"]))
                if srow["numerator"] is None or (srow["settles_on"] and srow["settles_on"] > as_of):
                    sec_all_settled = False
                    if srow["settles_on"]:
                        pending_settle_dates.append(srow["settles_on"])
                else:
                    sec_num += int(srow["numerator"])
                    sec_den += int(srow["denominator"])
            else:
                sec_all_settled = False

        # Determine primary metric status & value
        if not outcome_has_any:
            primary_status = "unavailable"
            primary_value: float | int | None = None
            reported_outcomes: int | None = None
        elif not outcome_all_settled:
            primary_status = "pending"
            primary_value = None
            reported_outcomes = None
        else:
            primary_status = "confirmed"
            reported_outcomes = total_outcomes
            if objective == "cost_per_outcome":
                if total_outcomes > 0:
                    primary_value = round(total_spend / total_outcomes, 2)
                else:
                    primary_status = "unavailable"
                    primary_value = None
            elif objective == "max_confirmed_outcomes":
                primary_value = total_outcomes
            elif objective == "net_value":
                if unit_value is None:
                    primary_status = "unavailable"
                    primary_value = None
                else:
                    primary_value = round(total_outcomes * (unit_value - incentive_cost) - total_spend, 2)
            else:
                primary_value = round(total_spend / total_outcomes, 2) if total_outcomes > 0 else None

        primary_unit = "count" if objective == "max_confirmed_outcomes" else "USD"

        # Determine secondary metric status & value
        if not sec_has_any:
            sec_status = "unavailable"
            sec_value: float | None = None
            meets_limit: bool | None = None
        elif not sec_all_settled:
            sec_status = "pending"
            sec_value = None
            meets_limit = None
        elif sec_den <= 0:
            sec_status = "unavailable"
            sec_value = None
            meets_limit = None
        else:
            sec_status = "confirmed"
            sec_value = round((sec_num / sec_den) * 100.0, 2)
            meets_limit = (sec_value <= sec_lim) if sec_op == "<=" else (sec_value >= sec_lim)

        return {
            "ad_variant_id": ad_id,
            "scope_id": scope_id,
            "delivery_ids": [d["delivery_id"] for d in dels],
            "delivery_dates": sorted({d["delivery_date"] for d in dels}),
            "spend_usd": total_spend,
            "impressions": total_impressions,
            "clicks": total_clicks,
            "video_starts": total_video_starts if any(d["video_starts"] is not None for d in dels) else None,
            "funnel_counts": dict(funnel_counts),
            "qualifying_outcomes": reported_outcomes,
            "primary": {
                "name": objective,
                "value": primary_value,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {
                "name": sec_metric,
                "value": sec_value,
                "unit": "percent",
                "status": sec_status,
                "operator": sec_op,
                "limit": sec_lim,
                "meets_limit": meets_limit,
                "numerator": sec_num if sec_status == "confirmed" else None,
                "denominator": sec_den if sec_status == "confirmed" else None,
                "window_days": sorted(sec_window_days),
            },
            "outcome_report_ids": list(dict.fromkeys(outcome_report_ids)),
            "secondary_report_ids": list(dict.fromkeys(secondary_report_ids)),
            "measurement_definitions": sorted(measurement_defs),
            "pending_settles_on": sorted(set(pending_settle_dates)),
        }

    # ------------------------------------------------------------------
    # Tool 2: compute_performance
    # ------------------------------------------------------------------
    def compute_performance(
        self,
        case_id: str,
        custom_unit_values: list[dict[str, Any]] | None = None,
        custom_incentive_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        req = self.get_request_row(case_id)
        as_of = req["as_of"]
        budget = float(req["budget_usd"])
        obj = req["objective"]
        success_event = req["success_event"]
        base_unit_val = float(req["outcome_value_usd"]) if req["outcome_value_usd"] else None
        inc_cost = (
            float(custom_incentive_cost_usd)
            if custom_incentive_cost_usd is not None
            else (float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0)
        )
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])

        unit_overrides: dict[str, float] = {}
        if custom_unit_values:
            for item in custom_unit_values:
                if isinstance(item, dict) and item.get("ad_id") and item.get("unit_value_usd") is not None:
                    unit_overrides[str(item["ad_id"])] = float(item["unit_value_usd"])

        scopes = {s["scope_id"]: s for s in self.get_case_scopes(case_id)}
        ads = {a["ad_id"]: a for a in self.get_campaign_ads(req["campaign_id"])}
        scope_ids = list(scopes.keys())

        con_del = self._conn("delivery_report.sqlite")
        con_lim = self._conn("ad_limits.sqlite")
        con_ab = self._conn("ab_tests.sqlite")
        con_sc = self._conn("case_scopes.sqlite")

        # 1. Client deliveries up to as_of
        client_dels_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            for row in con_del.execute(
                f"""SELECT * FROM delivery_report
                    WHERE scope_id IN ({ph}) AND delivery_date <= ?
                    ORDER BY delivery_date, delivery_id""",
                scope_ids + [as_of],
            ).fetchall():
                d = dict(row)
                client_dels_by_pair[(d["ad_id"], d["scope_id"])].append(d)

        # 2. Active & scheduled ad_limits up to as_of
        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        future_limits: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            for row in con_lim.execute(
                f"""SELECT * FROM ad_limits
                    WHERE scope_id IN ({ph}) AND reported_on <= ?
                    ORDER BY effective_on DESC, reported_on DESC, rowid DESC""",
                scope_ids + [as_of],
            ).fetchall():
                ld = dict(row)
                key = (ld["ad_id"], ld["scope_id"])
                if ld["effective_on"] <= as_of:
                    if key not in active_limits:
                        active_limits[key] = ld
                else:
                    future_limits[key].append(ld)

        # 3. Compute client placement metrics
        placement_metrics: list[dict[str, Any]] = []
        candidates_for_baseline: list[dict[str, Any]] = []

        for (ad_id, sid), dels in sorted(client_dels_by_pair.items()):
            sc = scopes[sid]
            ad = ads.get(ad_id)
            u_val = unit_overrides.get(ad_id, base_unit_val)
            m = self._aggregate_pair_metrics(
                ad_id=ad_id,
                scope_id=sid,
                dels=dels,
                as_of=as_of,
                objective=obj,
                success_event=success_event,
                sec_metric=sec_metric,
                sec_op=sec_op,
                sec_lim=sec_lim,
                unit_value=u_val,
                incentive_cost=inc_cost,
            )
            m["scope"] = {
                "scope_id": sid,
                "country": sc["country"],
                "region": sc["region"],
                "audience": sc["audience"],
                "platform": sc["platform"],
                "channel": sc["channel"],
                "device": sc["device"],
                "os": sc["os"],
                "language": sc["language"],
                "age_band": sc["age_band"],
                "eligible": bool(sc["eligible"]),
                "max_spend_usd": sc["max_spend_usd"],
            }
            m["ad_source"] = ad["ad_source"] if ad else "unknown"
            m["brand"] = ad["brand"] if ad else "unknown"

            # Effective ad limit
            lim = active_limits.get((ad_id, sid))
            eff_cap_usd: float | None = None
            cpo = (
                m["spend_usd"] / m["qualifying_outcomes"]
                if m["qualifying_outcomes"] and m["qualifying_outcomes"] > 0
                else None
            )
            if lim:
                caps = []
                if lim["max_spend_usd"] is not None:
                    caps.append(float(lim["max_spend_usd"]))
                if lim["remaining_capacity"] is not None:
                    if int(lim["remaining_capacity"]) == 0:
                        caps.append(0.0)
                    elif cpo is not None:
                        caps.append(round(int(lim["remaining_capacity"]) * cpo, 2))
                eff_cap_usd = min(caps) if caps else None
                m["active_ad_limit"] = {
                    "limit_id": lim["limit_id"],
                    "max_spend_usd": lim["max_spend_usd"],
                    "remaining_capacity": lim["remaining_capacity"],
                    "effective_cap_usd": eff_cap_usd,
                    "effective_on": lim["effective_on"],
                    "reported_on": lim["reported_on"],
                    "reason": lim["reason"],
                }
            else:
                m["active_ad_limit"] = None

            m["scheduled_future_limits"] = future_limits.get((ad_id, sid), [])

            # Evaluate eligibility for baseline greedy suggestion & sorting
            is_fundable = (
                sc["eligible"] == 1
                and ad is not None
                and ad["ad_source"] == "campaign"
                and m["primary"]["status"] == "confirmed"
                and m["secondary"]["status"] == "confirmed"
                and m["secondary"]["meets_limit"] is True
                and bool(m["qualifying_outcomes"])
                and m["qualifying_outcomes"] > 0
                and m["spend_usd"] > 0
            )
            eff_score: float | None = None
            if is_fundable:
                if obj == "cost_per_outcome":
                    eff_score = -float(m["primary"]["value"])
                elif obj == "max_confirmed_outcomes":
                    eff_score = m["qualifying_outcomes"] / m["spend_usd"]
                elif obj == "net_value":
                    nv = float(m["primary"]["value"])
                    eff_score = (nv / m["spend_usd"]) if nv > 0 else None
                else:
                    eff_score = -float(m["primary"]["value"])

            if is_fundable and eff_score is not None:
                scope_cap_val = float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else budget
                ad_cap_val = eff_cap_usd if eff_cap_usd is not None else budget
                max_alloc = round(max(0.0, min(budget, scope_cap_val, ad_cap_val)), 2)
                m["fundable_at_cutoff"] = max_alloc > 0
                m["max_allocatable_usd"] = max_alloc
                m["_eff_score"] = eff_score
                if max_alloc > 0:
                    candidates_for_baseline.append(
                        {
                            "ad_id": ad_id,
                            "scope_id": sid,
                            "eff_score": eff_score,
                            "cpo": cpo,
                            "ad_cap": eff_cap_usd if eff_cap_usd is not None else float("inf"),
                        }
                    )
            else:
                m["fundable_at_cutoff"] = False
                m["max_allocatable_usd"] = 0.0
                m["_eff_score"] = -1e18

            placement_metrics.append(m)

        # Sort placement_metrics: fundable placements first by efficiency rank (best to worst)
        placement_metrics.sort(
            key=lambda x: (1 if x["fundable_at_cutoff"] else 0, x["_eff_score"]),
            reverse=True,
        )
        for pm in placement_metrics:
            pm.pop("_eff_score", None)

        # Build baseline greedy allocation suggestion
        candidates_for_baseline.sort(key=lambda x: x["eff_score"], reverse=True)
        rem_budget = budget
        rem_scope_cap = {
            sid: (float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else float("inf"))
            for sid, sc in scopes.items()
        }
        baseline_allocs: list[dict[str, Any]] = []
        for cand in candidates_for_baseline:
            if rem_budget <= 1e-6:
                break
            sid = cand["scope_id"]
            cap = min(rem_budget, rem_scope_cap[sid], cand["ad_cap"])
            if cap > 1e-6:
                amt = round(cap, 2)
                if amt > 0:
                    baseline_allocs.append(
                        {
                            "ad_variant_id": cand["ad_id"],
                            "scope": {"scope_id": sid},
                            "allocation_usd": amt,
                        }
                    )
                    rem_budget = round(rem_budget - amt, 2)
                    rem_scope_cap[sid] = round(rem_scope_cap[sid] - amt, 2)

        # 4. Also inspect any ad_limits for pairs with NO delivery yet
        unmatched_limits = []
        for (ad_id, sid), lim in active_limits.items():
            if (ad_id, sid) not in client_dels_by_pair:
                unmatched_limits.append(lim)

        # 5. Peer benchmarks (campaign peer ads up to as_of)
        peer_ads = [a for a in ads.values() if a["ad_source"] == "peer"]
        peer_benchmarks: list[dict[str, Any]] = []
        if peer_ads:
            peer_ids = [a["ad_id"] for a in peer_ads]
            ph = ",".join("?" * len(peer_ids))
            peer_dels_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in con_del.execute(
                f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ?",
                peer_ids + [as_of],
            ).fetchall():
                d = dict(row)
                peer_dels_by_pair[(d["ad_id"], d["scope_id"])].append(d)
            for (ad_id, sid), dels in sorted(peer_dels_by_pair.items()):
                sc_row = con_sc.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (sid,)).fetchone()
                sc_dict = dict(sc_row) if sc_row else {"scope_id": sid}
                pm = self._aggregate_pair_metrics(
                    ad_id=ad_id,
                    scope_id=sid,
                    dels=dels,
                    as_of=as_of,
                    objective=obj,
                    success_event=success_event,
                    sec_metric=sec_metric,
                    sec_op=sec_op,
                    sec_lim=sec_lim,
                    unit_value=unit_overrides.get(ad_id, base_unit_val),
                    incentive_cost=inc_cost,
                )
                pm["ad_source"] = "peer"
                pm["brand"] = ads[ad_id]["brand"]
                pm["peer_scope"] = sc_dict
                peer_benchmarks.append(pm)

        # 6. Completed A/B tests relevant to this campaign's deliveries reported <= as_of
        campaign_ad_ids = list(ads.keys())
        completed_ab_tests: list[dict[str, Any]] = []
        if campaign_ad_ids:
            ph_ads = ",".join("?" * len(campaign_ad_ids))
            camp_del_rows = con_del.execute(
                f"SELECT * FROM delivery_report WHERE ad_id IN ({ph_ads}) AND delivery_date <= ?",
                campaign_ad_ids + [as_of],
            ).fetchall()
            camp_del_map = {r["delivery_id"]: dict(r) for r in camp_del_rows}
            if camp_del_map:
                ph_dids = ",".join("?" * len(camp_del_map))
                ab_rows = con_ab.execute(
                    f"""SELECT * FROM ab_tests
                        WHERE delivery_id IN ({ph_dids}) AND reported_on <= ?
                        ORDER BY comparison_id, arm_id, delivery_id""",
                    list(camp_del_map.keys()) + [as_of],
                ).fetchall()
                by_cmp: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
                for r in ab_rows:
                    by_cmp[r["comparison_id"]][r["arm_id"]].append(dict(r))

                for cmp_id, arms_dict in by_cmp.items():
                    arms_summary = []
                    arm_scopes_all: set[str] = set()
                    for arm_id, arm_rows in sorted(arms_dict.items()):
                        arm_dids = [x["delivery_id"] for x in arm_rows]
                        arm_dels = [camp_del_map[did] for did in arm_dids]
                        arm_scope_ids = sorted({d["scope_id"] for d in arm_dels})
                        arm_scopes_all.update(arm_scope_ids)
                        arm_ad_ids = sorted({d["ad_id"] for d in arm_dels})
                        u_val = (
                            unit_overrides.get(arm_ad_ids[0], base_unit_val)
                            if len(arm_ad_ids) == 1
                            else base_unit_val
                        )
                        pooled = self._aggregate_pair_metrics(
                            ad_id=arm_ad_ids[0] if len(arm_ad_ids) == 1 else ",".join(arm_ad_ids),
                            scope_id=arm_scope_ids[0] if len(arm_scope_ids) == 1 else ",".join(arm_scope_ids),
                            dels=arm_dels,
                            as_of=as_of,
                            objective=obj,
                            success_event=success_event,
                            sec_metric=sec_metric,
                            sec_op=sec_op,
                            sec_lim=sec_lim,
                            unit_value=u_val,
                            incentive_cost=inc_cost,
                        )
                        arms_summary.append(
                            {
                                "arm_id": arm_id,
                                "ad_ids": arm_ad_ids,
                                "scope_ids": arm_scope_ids,
                                "delivery_ids": arm_dids,
                                "assignment_method": arm_rows[0]["assignment_method"],
                                "changed_element": arm_rows[0]["changed_element"],
                                "held_fixed": arm_rows[0]["held_fixed"],
                                "reported_on": arm_rows[0]["reported_on"],
                                "spend_usd": pooled["spend_usd"],
                                "qualifying_outcomes": pooled["qualifying_outcomes"],
                                "primary": pooled["primary"],
                                "secondary": pooled["secondary"],
                                "outcome_report_ids": pooled["outcome_report_ids"],
                                "secondary_report_ids": pooled["secondary_report_ids"],
                            }
                        )
                    completed_ab_tests.append(
                        {
                            "comparison_id": cmp_id,
                            "in_current_case_scopes": bool(arm_scopes_all & set(scope_ids)),
                            "arms": arms_summary,
                        }
                    )

        notes: list[str] = []
        if obj == "net_value" and base_unit_val is None and not unit_overrides:
            notes.append(
                "outcome_value_usd is blank in CSV for this net_value case. If the question text specifies "
                "signed contribution or value per qualifying unit, call compute_performance again with "
                "custom_unit_values=[{\"ad_id\": ..., \"unit_value_usd\": ...}]."
            )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "budget_usd": budget,
            "objective": obj,
            "unit_value_used": {
                "default": base_unit_val,
                "overrides": unit_overrides,
                "incentive_cost_usd": inc_cost,
            },
            "placement_metrics": placement_metrics,
            "unmatched_active_limits": unmatched_limits,
            "completed_ab_tests": completed_ab_tests,
            "peer_benchmarks": peer_benchmarks,
            "baseline_suggestion": {
                "allocations": baseline_allocs,
                "unallocated_budget_usd": round(max(0.0, rem_budget), 2),
                "note": (
                    "Baseline divisible greedy allocation over confirmed eligible campaign placements passing "
                    "secondary limits. You MAY deviate if the question specifies indivisible blocks, custom "
                    "forecasts/projections, sample-size caution, or qualitative rules—explain any deviation in rationale."
                ),
            },
            "notes": notes,
        }

    # ------------------------------------------------------------------
    # Tool 3: inspect_creative
    # ------------------------------------------------------------------
    def inspect_creative(self, case_id: str, ad_ids: list[str] | None = None) -> dict[str, Any]:
        req = self.get_request_row(case_id)
        as_of = req["as_of"]
        campaign_ads = {a["ad_id"]: a for a in self.get_campaign_ads(req["campaign_id"])}
        target_ids = [aid for aid in (ad_ids or list(campaign_ads.keys())) if aid in campaign_ads]
        if not target_ids:
            target_ids = list(campaign_ads.keys())

        case_scope_ids = {s["scope_id"] for s in self.get_case_scopes(case_id)}
        con_del = self._conn("delivery_report.sqlite")
        con_vsm = self._conn("video_segment_metrics.sqlite")

        items = []
        for aid in target_ids:
            ad = campaign_ads[aid]
            cached = self._creative_index.get(aid, {})
            durations = {}
            for mf in ad["media_files"]:
                if mf.lower().endswith(".mp4"):
                    dur = cached.get("video_duration_sec") or self.get_video_duration(mf)
                    durations[mf] = dur

            # Video segment metrics up to as_of for this ad
            del_rows = con_del.execute(
                "SELECT delivery_id, scope_id, delivery_date FROM delivery_report WHERE ad_id = ? AND delivery_date <= ?",
                (aid, as_of),
            ).fetchall()
            del_map = {r["delivery_id"]: dict(r) for r in del_rows}
            video_segments = []
            if del_map:
                ph = ",".join("?" * len(del_map))
                vsm_rows = con_vsm.execute(
                    f"""SELECT * FROM video_segment_metrics
                        WHERE delivery_id IN ({ph}) AND reported_on <= ?
                        ORDER BY delivery_id, segment_start_ms""",
                    list(del_map.keys()) + [as_of],
                ).fetchall()
                for vr in vsm_rows:
                    dinfo = del_map[vr["delivery_id"]]
                    starts = int(vr["playbacks_at_start"])
                    ends = int(vr["playbacks_at_end"])
                    cta_c = int(vr["cta_clicks"]) if vr["cta_clicks"] is not None else None
                    video_segments.append(
                        {
                            "segment_report_id": vr["segment_report_id"],
                            "delivery_id": vr["delivery_id"],
                            "scope_id": dinfo["scope_id"],
                            "in_case_scopes": dinfo["scope_id"] in case_scope_ids,
                            "timestamp_range": format_ts_range(vr["segment_start_ms"], vr["segment_end_ms"]),
                            "segment_start_ms": vr["segment_start_ms"],
                            "segment_end_ms": vr["segment_end_ms"],
                            "playbacks_at_start": starts,
                            "playbacks_at_end": ends,
                            "retention_pct": round((ends / starts) * 100.0, 2) if starts > 0 else 0.0,
                            "cta_clicks": cta_c,
                            "cta_clicks_per_100_starts": (
                                round((cta_c / starts) * 100.0, 2) if (cta_c is not None and starts > 0) else None
                            ),
                            "reported_on": vr["reported_on"],
                        }
                    )

            items.append(
                {
                    "ad_id": aid,
                    "brand": ad["brand"],
                    "ad_source": ad["ad_source"],
                    "ad_copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "copy_language_hint": ad["copy_language_hint"],
                    "media_type": ad["media_type"],
                    "media_files": ad["media_files"],
                    "media_durations_sec": durations,
                    "visual_analysis": cached.get("visual_analysis"),
                    "video_segments": video_segments,
                }
            )

        return {"case_id": case_id, "as_of": as_of, "creatives": items}

    # ------------------------------------------------------------------
    # Full valid source_id set at as_of for verifier / evaluator
    # ------------------------------------------------------------------
    def get_all_valid_source_ids_for_case(self, case_id: str) -> set[str]:
        req = self.get_request_row(case_id)
        as_of = req["as_of"]
        valid: set[str] = {case_id}

        scopes = self.get_case_scopes(case_id)
        case_scope_ids = [s["scope_id"] for s in scopes]
        valid.update(case_scope_ids)

        ads = self.get_campaign_ads(req["campaign_id"])
        ad_ids = [a["ad_id"] for a in ads]
        valid.update(ad_ids)

        con_del = self._conn("delivery_report.sqlite")
        con_out = self._conn("outcome_reports.sqlite")
        con_sec = self._conn("secondary_reports.sqlite")
        con_lim = self._conn("ad_limits.sqlite")
        con_ab = self._conn("ab_tests.sqlite")
        con_vsm = self._conn("video_segment_metrics.sqlite")

        # All deliveries for campaign ads <= as_of OR case scopes <= as_of
        dels = []
        if ad_ids:
            ph = ",".join("?" * len(ad_ids))
            dels.extend(
                con_del.execute(
                    f"SELECT delivery_id, scope_id FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ?",
                    ad_ids + [as_of],
                ).fetchall()
            )
        if case_scope_ids:
            ph = ",".join("?" * len(case_scope_ids))
            dels.extend(
                con_del.execute(
                    f"SELECT delivery_id, scope_id FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                    case_scope_ids + [as_of],
                ).fetchall()
            )

        del_ids = sorted({r["delivery_id"] for r in dels})
        valid.update(del_ids)
        valid.update({r["scope_id"] for r in dels})

        if case_scope_ids:
            ph = ",".join("?" * len(case_scope_ids))
            for r in con_lim.execute(
                f"SELECT limit_id FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ?",
                case_scope_ids + [as_of],
            ).fetchall():
                valid.add(r["limit_id"])

        if del_ids:
            ph = ",".join("?" * len(del_ids))
            for r in con_out.execute(
                f"SELECT report_id FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                del_ids + [as_of],
            ).fetchall():
                valid.add(r["report_id"])
            for r in con_sec.execute(
                f"SELECT report_id FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                del_ids + [as_of],
            ).fetchall():
                valid.add(r["report_id"])
            for r in con_ab.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                del_ids + [as_of],
            ).fetchall():
                valid.add(r["comparison_id"])
            for r in con_vsm.execute(
                f"SELECT segment_report_id FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                del_ids + [as_of],
            ).fetchall():
                valid.add(r["segment_report_id"])

        return valid


# Gemini Function Declarations (no additionalProperties!)
GEMINI_TOOL_DECLARATIONS = [
    {
        "name": "get_case_context",
        "description": (
            "Fetch the marketing request, campaign brief, client scopes (eligibility, caps, audience, "
            "language, platform), and all campaign + peer ads for a case_id."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "case_id": {"type": "STRING", "description": "The request case_id (e.g. case_01)."}
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "compute_performance",
        "description": (
            "Compute as_of-filtered delivery, primary outcome, secondary limit, active ad_limits, "
            "completed A/B tests, peer benchmarks, and a baseline greedy allocation suggestion. "
            "For net_value questions that specify per-ad unit contribution/value in the question text, "
            "pass custom_unit_values."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "case_id": {"type": "STRING", "description": "The request case_id."},
                "custom_unit_values": {
                    "type": "ARRAY",
                    "description": "Optional per-ad unit contribution/value overrides extracted from question text.",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "ad_id": {"type": "STRING"},
                            "unit_value_usd": {"type": "NUMBER"},
                        },
                        "required": ["ad_id", "unit_value_usd"],
                    },
                },
                "custom_incentive_cost_usd": {
                    "type": "NUMBER",
                    "description": "Optional incentive cost per outcome override in USD.",
                },
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "inspect_creative",
        "description": (
            "Inspect ad copy, CTA, language hint, pre-indexed visual/video scene descriptions with "
            "timestamps, and as_of-filtered video_segment_metrics."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "case_id": {"type": "STRING", "description": "The request case_id."},
                "ad_ids": {
                    "type": "ARRAY",
                    "description": "Optional list of ad_ids to inspect; omit to inspect all campaign and peer ads.",
                    "items": {"type": "STRING"},
                },
            },
            "required": ["case_id"],
        },
    },
]


class CaseToolSession:
    """Per-case tool execution wrapper that records traces and tracks valid citations."""

    def __init__(self, store: DatasetStore, case_id: str):
        self.store = store
        self.case_id = case_id
        self.tool_calls: list[dict[str, Any]] = []
        self.context_data: dict[str, Any] | None = None
        self.perf_data: dict[str, Any] | None = None
        self.creative_data: dict[str, Any] | None = None
        self.session_valid_source_ids: set[str] = set()

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        # Always bind case_id to the current session's case_id for safety
        if name == "get_case_context":
            res = self.store.get_case_context(self.case_id)
            self.context_data = res
            self.session_valid_source_ids.add(self.case_id)
            for sc in res.get("client_scopes", []):
                self.session_valid_source_ids.add(sc["scope_id"])
            for ad in res.get("ads", []):
                self.session_valid_source_ids.add(ad["ad_id"])
        elif name == "compute_performance":
            cuv = args.get("custom_unit_values")
            cic = args.get("custom_incentive_cost_usd")
            res = self.store.compute_performance(
                self.case_id,
                custom_unit_values=cuv,
                custom_incentive_cost_usd=cic,
            )
            self.perf_data = res
            self._collect_perf_source_ids(res)
        elif name == "inspect_creative":
            ad_ids = args.get("ad_ids")
            res = self.store.inspect_creative(self.case_id, ad_ids=ad_ids)
            self.creative_data = res
            for item in res.get("creatives", []):
                self.session_valid_source_ids.add(item["ad_id"])
                for seg in item.get("video_segments", []):
                    self.session_valid_source_ids.add(seg["segment_report_id"])
                    self.session_valid_source_ids.add(seg["delivery_id"])
                    self.session_valid_source_ids.add(seg["scope_id"])
        else:
            res = {"error": f"Unknown tool: {name}"}

        self.tool_calls.append({"tool": name, "args": args, "result": res})
        return res

    def _collect_perf_source_ids(self, perf: dict[str, Any]) -> None:
        self.session_valid_source_ids.add(perf["case_id"])
        for pm in perf.get("placement_metrics", []) + perf.get("peer_benchmarks", []):
            self.session_valid_source_ids.add(pm["ad_variant_id"])
            self.session_valid_source_ids.add(pm["scope_id"])
            self.session_valid_source_ids.update(pm.get("delivery_ids", []))
            self.session_valid_source_ids.update(pm.get("outcome_report_ids", []))
            self.session_valid_source_ids.update(pm.get("secondary_report_ids", []))
            lim = pm.get("active_ad_limit")
            if lim and lim.get("limit_id"):
                self.session_valid_source_ids.add(lim["limit_id"])
            for fl in pm.get("scheduled_future_limits", []):
                if fl.get("limit_id"):
                    self.session_valid_source_ids.add(fl["limit_id"])
        for ul in perf.get("unmatched_active_limits", []):
            if ul.get("limit_id"):
                self.session_valid_source_ids.add(ul["limit_id"])
        for ab in perf.get("completed_ab_tests", []):
            self.session_valid_source_ids.add(ab["comparison_id"])
            for arm in ab.get("arms", []):
                self.session_valid_source_ids.update(arm.get("ad_ids", []))
                self.session_valid_source_ids.update(arm.get("scope_ids", []))
                self.session_valid_source_ids.update(arm.get("delivery_ids", []))
                self.session_valid_source_ids.update(arm.get("outcome_report_ids", []))
                self.session_valid_source_ids.update(arm.get("secondary_report_ids", []))

