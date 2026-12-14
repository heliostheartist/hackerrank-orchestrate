"""Pre-index all 221 ads (copy, ffprobe durations, VSM timestamps, and batched VLM visual analysis)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sqlite3
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from gemini_client import (
    ModelPool,
    ModelUnavailableError,
    call_gemini,
    estimate_cost_usd,
    extract_usage_record,
    get_gemini_api_key,
    get_vision_pool_models,
)
from tools import (
    CODE_DIR,
    CREATIVE_INDEX_PATH,
    DATASET_DIR,
    detect_language_hint,
    detect_media_type,
    format_ms_timestamp,
    format_ts_range,
    parse_media_paths,
    probe_video_duration_sec,
)

CACHE_DIR = CODE_DIR / "cache"
USAGE_PATH = CACHE_DIR / "creative_index_usage.json"


def _get_known_segments(
    ad_id: str,
    media_type: str,
    duration_sec: float | None,
    con_del: sqlite3.Connection,
    con_vsm: sqlite3.Connection,
) -> list[dict[str, Any]]:
    """Return exact VSM timestamp windows if available, otherwise evenly spaced video windows."""
    if media_type != "video":
        return []
    dids = [r[0] for r in con_del.execute("SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (ad_id,)).fetchall()]
    if dids:
        ph = ",".join("?" * len(dids))
        rows = con_vsm.execute(
            f"""SELECT DISTINCT segment_start_ms, segment_end_ms
                FROM video_segment_metrics
                WHERE delivery_id IN ({ph})
                ORDER BY segment_start_ms, segment_end_ms""",
            dids,
        ).fetchall()
        if rows:
            segs = []
            for s_ms, e_ms in rows:
                mid_sec = round(((s_ms + e_ms) / 2.0) / 1000.0, 2)
                if duration_sec is not None:
                    mid_sec = min(max(0.05, mid_sec), max(0.05, duration_sec - 0.05))
                segs.append(
                    {
                        "segment_start_ms": int(s_ms),
                        "segment_end_ms": int(e_ms),
                        "timestamp_range": format_ts_range(int(s_ms), int(e_ms)),
                        "sample_sec": mid_sec,
                        "source": "video_segment_metrics",
                    }
                )
            return segs

    dur = duration_sec or 10.0
    points = [
        (0, int(min(dur * 0.33, 3.0) * 1000)),
        (int(min(dur * 0.33, 3.0) * 1000), int(dur * 0.67 * 1000)),
        (int(dur * 0.67 * 1000), int(dur * 1000)),
    ]
    segs = []
    for s_ms, e_ms in points:
        if e_ms <= s_ms:
            continue
        mid_sec = round(min(max(0.05, ((s_ms + e_ms) / 2.0) / 1000.0), max(0.05, dur - 0.05)), 2)
        segs.append(
            {
                "segment_start_ms": s_ms,
                "segment_end_ms": e_ms,
                "timestamp_range": format_ts_range(s_ms, e_ms),
                "sample_sec": mid_sec,
                "source": "uniform_sample",
            }
        )
    return segs


def _encode_resized_image_b64(img_path: Path, max_side: int = 768) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_video_frame_b64(video_path: Path, sample_sec: float) -> str | None:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{sample_sec:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(640,iw)':-2",
                "-q:v",
                "5",
                tmp.name,
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and Path(tmp.name).exists() and Path(tmp.name).stat().st_size > 0:
            return base64.b64encode(Path(tmp.name).read_bytes()).decode("ascii")
    return None


def _append_ad_media_parts(parts: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    """Append clearly delimited text + visual media parts for one ad."""
    ad_id = entry["ad_id"]
    media_type = entry["media_type"]
    parts.append(
        {
            "text": (
                f"=== AD_ID: {ad_id} (brand={entry['brand']}, media_type={media_type}, "
                f"duration={entry.get('video_duration_sec')}s, copy={entry.get('ad_copy')!r}, "
                f"cta={entry.get('cta')!r}) ==="
            )
        }
    )
    if media_type in ("image", "carousel"):
        for idx, rel in enumerate(entry["media_files"], start=1):
            img_path = DATASET_DIR / rel
            if not img_path.exists():
                continue
            if media_type == "carousel":
                parts.append({"text": f"[{ad_id}] Carousel slide {idx}:"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": _encode_resized_image_b64(img_path),
                    }
                }
            )
    else:
        vpath = DATASET_DIR / entry["media_files"][0]
        for seg in entry.get("known_segments", []):
            b64 = _extract_video_frame_b64(vpath, float(seg["sample_sec"]))
            if not b64:
                continue
            parts.append(
                {
                    "text": (
                        f"[{ad_id}] Frame from timestamp_range {seg['timestamp_range']} "
                        f"(at {format_ms_timestamp(int(seg['sample_sec'] * 1000))}):"
                    )
                }
            )
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})


def build_seed_entries() -> dict[str, dict[str, Any]]:
    """Create or refresh deterministic seed metadata for all 221 ads."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if CREATIVE_INDEX_PATH.exists():
        try:
            existing = json.loads(CREATIVE_INDEX_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    con_ads = sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True)
    con_ads.row_factory = sqlite3.Row
    con_del = sqlite3.connect(f"file:{DATASET_DIR / 'delivery_report.sqlite'}?mode=ro", uri=True)
    con_vsm = sqlite3.connect(f"file:{DATASET_DIR / 'video_segment_metrics.sqlite'}?mode=ro", uri=True)

    index: dict[str, dict[str, Any]] = {}
    for row in con_ads.execute("SELECT * FROM ads ORDER BY ad_id").fetchall():
        ad_id = row["ad_id"]
        media_files = parse_media_paths(row["media_path"])
        media_type = detect_media_type(media_files)
        dur = probe_video_duration_sec(media_files[0]) if media_type == "video" and media_files else None
        known_segs = _get_known_segments(ad_id, media_type, dur, con_del, con_vsm)

        prev = existing.get(ad_id, {})
        entry: dict[str, Any] = {
            "ad_id": ad_id,
            "campaign_id": row["campaign_id"],
            "brand": row["brand"],
            "ad_source": row["ad_source"],
            "ad_copy": row["ad_copy"],
            "cta": row["cta"],
            "copy_language_hint": detect_language_hint(row["ad_copy"]),
            "media_type": media_type,
            "media_files": media_files,
            "video_duration_sec": dur,
            "known_segments": known_segs,
            "vlm_indexed": bool(prev.get("vlm_indexed", False)),
            "visual_analysis": prev.get("visual_analysis"),
        }
        if media_type == "text" and not entry["vlm_indexed"]:
            entry["vlm_indexed"] = True
            entry["visual_analysis"] = {
                "summary": "Text-only ad (no image or video attached).",
                "language": entry["copy_language_hint"],
            }
        index[ad_id] = entry

    con_ads.close()
    con_del.close()
    con_vsm.close()
    return index


def _analyze_single_ad_with_vlm(
    entry: dict[str, Any], pool: ModelPool, api_key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fallback single-ad VLM call across pool."""
    ad_id = entry["ad_id"]
    media_type = entry["media_type"]
    parts: list[dict[str, Any]] = []
    if media_type in ("image", "carousel"):
        parts.append(
            {
                "text": (
                    f"Analyze this {media_type} ad ({ad_id}). Return compact JSON with keys: "
                    "summary, visible_text, objects_and_scene, offer_or_cta_shown, language."
                )
            }
        )
    else:
        parts.append(
            {
                "text": (
                    f"Analyze these timestamped frames for video ad {ad_id}. Keep exact timestamp_range labels. "
                    "Return compact JSON with keys: overall_summary, language, segments "
                    "(list of {timestamp_range, scene_description, on_screen_text, product_or_demo_shown})."
                )
            }
        )
    _append_ad_media_parts(parts, entry)

    tried: set[str] = set()
    for _ in range(len(pool.models)):
        model = pool.pick_model(exclude=tried)
        tried.add(model)
        try:
            resp = call_gemini(
                model=model,
                contents=[{"role": "user", "parts": parts}],
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=1024,
                api_key=api_key,
                pool=pool,
            )
            usage = extract_usage_record(resp, model=model, purpose=f"creative_index:{ad_id}")
            raw_text = resp["candidates"][0]["content"]["parts"][0].get("text", "{}")
            parsed = json.loads(raw_text)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict):
                return parsed, usage
        except ModelUnavailableError:
            continue
        except json.JSONDecodeError:
            return {"summary": raw_text.strip()}, usage
    raise RuntimeError(f"All vision models failed for {ad_id}")


def _analyze_batch_with_vlm(
    batch: list[dict[str, Any]], pool: ModelPool, api_key: str
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Analyze up to 4 ads in one Gemini call, falling back individually for any missed ad_id."""
    ad_ids = [e["ad_id"] for e in batch]
    parts: list[dict[str, Any]] = [
        {
            "text": (
                f"Analyze the following {len(batch)} ads ({', '.join(ad_ids)}). "
                "Return ONE JSON object keyed by each exact ad_id.\n"
                "- For image/carousel ads: {\"summary\", \"visible_text\", \"objects_and_scene\", \"offer_or_cta_shown\", \"language\"}.\n"
                "- For video ads: {\"overall_summary\", \"language\", \"segments\": [{\"timestamp_range\", \"scene_description\", \"on_screen_text\", \"product_or_demo_shown\"}]} keeping exact timestamp_range labels."
            )
        }
    ]
    for entry in batch:
        _append_ad_media_parts(parts, entry)

    usages: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    tried: set[str] = set()

    for _ in range(len(pool.models)):
        model = pool.pick_model(exclude=tried)
        tried.add(model)
        try:
            resp = call_gemini(
                model=model,
                contents=[{"role": "user", "parts": parts}],
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=4096,
                api_key=api_key,
                pool=pool,
            )
            usages.append(extract_usage_record(resp, model=model, purpose=f"creative_batch:{','.join(ad_ids)}"))
            raw_text = resp["candidates"][0]["content"]["parts"][0].get("text", "{}")
            parsed = json.loads(raw_text)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict):
                for aid in ad_ids:
                    if isinstance(parsed.get(aid), dict):
                        results[aid] = parsed[aid]
            break
        except ModelUnavailableError:
            continue
        except Exception:
            break

    # Fallback individually for any ad_id missed in the batch
    for entry in batch:
        aid = entry["ad_id"]
        if aid not in results:
            try:
                vis, u = _analyze_single_ad_with_vlm(entry, pool=pool, api_key=api_key)
                results[aid] = vis
                usages.append(u)
            except Exception as exc:
                print(f"  [WARN] {aid}: {exc}")

    return results, usages


def _save_usage(usage_records: list[dict[str, Any]]) -> None:
    by_model: dict[str, dict[str, Any]] = {}
    for u in usage_records:
        m = u.get("model", "unknown")
        if m not in by_model:
            by_model[m] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        by_model[m]["calls"] += 1
        by_model[m]["input_tokens"] += int(u.get("prompt_tokens", 0))
        by_model[m]["output_tokens"] += int(u.get("output_tokens", 0))
        by_model[m]["total_tokens"] += int(u.get("total_tokens", 0))
    tot_cost = sum(
        estimate_cost_usd(m, s["input_tokens"], s["output_tokens"]) for m, s in by_model.items()
    )
    tot_in = sum(s["input_tokens"] for s in by_model.values())
    tot_out = sum(s["output_tokens"] for s in by_model.values())
    USAGE_PATH.write_text(
        json.dumps(
            {
                "model": ", ".join(sorted(by_model.keys())),
                "by_model": by_model,
                "call_count": len(usage_records),
                "input_tokens": tot_in,
                "output_tokens": tot_out,
                "total_tokens": tot_in + tot_out,
                "estimated_cost_usd": round(tot_cost, 6),
                "calls": usage_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build timestamp-grounded creative_index.json")
    parser.add_argument("--seed-only", action="store_true", help="Populate deterministic metadata without calling Gemini")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent VLM workers")
    parser.add_argument("--batch-size", type=int, default=4, help="Ads per batched VLM call")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on unindexed ads to process")
    args = parser.parse_args()

    index = build_seed_entries()
    CREATIVE_INDEX_PATH.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Seeded {len(index)} ads into {CREATIVE_INDEX_PATH}")

    if args.seed_only:
        return

    api_key = get_gemini_api_key()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is required for VLM indexing (or run with --seed-only).")

    vision_models = get_vision_pool_models()
    pool = ModelPool(vision_models, min_interval_sec=4.6)

    todo = [e for e in index.values() if not e.get("vlm_indexed") and e.get("media_files")]
    if args.limit > 0:
        todo = todo[: args.limit]
    if not todo:
        print("All media ads are already VLM-indexed!")
        return

    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    print(
        f"Indexing {len(todo)} remaining media ads in {len(batches)} batches "
        f"(pool={vision_models}, workers={args.workers})..."
    )

    usage_records: list[dict[str, Any]] = []
    if USAGE_PATH.exists():
        try:
            prev_u = json.loads(USAGE_PATH.read_text(encoding="utf-8"))
            usage_records = prev_u.get("calls", [])
        except Exception:
            usage_records = []

    lock = threading.Lock()
    done_ads = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futures = [pool_exec.submit(_analyze_batch_with_vlm, b, pool, api_key) for b in batches]
        for fut in as_completed(futures):
            batch_res, batch_usages = fut.result()
            with lock:
                for aid, vis in batch_res.items():
                    index[aid]["visual_analysis"] = vis
                    index[aid]["vlm_indexed"] = True
                done_ads += len(batch_res)
                usage_records.extend(batch_usages)
                CREATIVE_INDEX_PATH.write_text(
                    json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                _save_usage(usage_records)
                print(f"  Progress: {sum(1 for v in index.values() if v.get('vlm_indexed'))}/{len(index)} total indexed")

    print("Creative pre-indexing complete.")


if __name__ == "__main__":
    main()
