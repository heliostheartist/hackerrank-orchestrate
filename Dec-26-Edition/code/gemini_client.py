"""Lightweight Gemini REST v1beta client with .env loader, rate-limited ModelPool, retries, and usage tracking."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent

DEFAULT_AGENT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"

DEFAULT_AGENT_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
]
DEFAULT_VISION_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

# Approximate public pricing (USD per 1M tokens) for usage reporting
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3-flash-preview": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-4-hydrogen": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


class ModelUnavailableError(RuntimeError):
    """Raised when a model hits daily quota or persistent 503/timeout failures."""


class ModelPool:
    """Thread-safe per-model RPM rate limiter and automatic failover pool."""

    def __init__(self, models: list[str], min_interval_sec: float = 4.6):
        self.models = [m for m in models if m]
        if not self.models:
            raise ValueError("ModelPool requires at least one model.")
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._next_slot: dict[str, float] = {m: 0.0 for m in self.models}
        self._exhausted: set[str] = set()

    def pick_model(self, exclude: set[str] | None = None) -> str:
        """Select the available non-exhausted model with the earliest next slot."""
        with self._lock:
            excluded = (exclude or set()) | self._exhausted
            avail = [m for m in self.models if m not in excluded]
            if not avail:
                avail = [m for m in self.models if m not in self._exhausted]
            if not avail:
                raise RuntimeError("All models in pool exhausted")
            return min(avail, key=lambda m: self._next_slot[m])

    def wait_turn(self, model: str) -> None:
        """Reserve a paced slot under lock, then sleep outside the lock."""
        with self._lock:
            now = time.time()
            slot = max(now, self._next_slot.get(model, 0.0))
            self._next_slot[model] = slot + self.min_interval_sec
            delay = max(0.0, slot - now)
        if delay > 0:
            time.sleep(delay)

    def backoff_model(self, model: str, wait_sec: float) -> None:
        """Push a model's next slot forward after a transient 429 or 5xx."""
        with self._lock:
            target = time.time() + max(0.0, wait_sec)
            self._next_slot[model] = max(self._next_slot.get(model, 0.0), target)

    def mark_exhausted(self, model: str, reason: str) -> None:
        """Mark a model exhausted so future calls fail over to other pool models."""
        with self._lock:
            if model not in self._exhausted:
                self._exhausted.add(model)
                print(f"  [POOL] Marked '{model}' exhausted ({reason}).")

    def active_count(self) -> int:
        with self._lock:
            return len(self.models) - len(self._exhausted)


def load_env_files() -> None:
    """Load key=value pairs from repo/.env and code/.env without overwriting existing env vars."""
    for env_path in (REPO_ROOT / ".env", CODE_DIR / ".env"):
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def get_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY or GOOGLE_API_KEY from environment or .env."""
    load_env_files()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return key.strip()


def get_agent_model() -> str:
    load_env_files()
    m = (os.environ.get("GEMINI_MODEL") or DEFAULT_AGENT_MODEL).strip()
    if m in ("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3-flash-preview"):
        return DEFAULT_AGENT_MODEL
    if m == "gemini-2.5-flash-lite":
        return DEFAULT_VISION_MODEL
    return m


def get_vision_model() -> str:
    load_env_files()
    m = (os.environ.get("GEMINI_VISION_MODEL") or DEFAULT_VISION_MODEL).strip()
    if m in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash"):
        return DEFAULT_VISION_MODEL
    return m


def get_agent_pool_models() -> list[str]:
    """Return configured agent model pool (respecting GEMINI_MODEL_POOL if set)."""
    load_env_files()
    raw = os.environ.get("GEMINI_MODEL_POOL", "").strip()
    if raw:
        models = [x.strip() for x in raw.split(",") if x.strip()]
        if models:
            return models
    primary = get_agent_model()
    pool = [primary] + [m for m in DEFAULT_AGENT_POOL if m != primary]
    return pool


def get_vision_pool_models() -> list[str]:
    load_env_files()
    primary = get_vision_model()
    return [primary] + [m for m in DEFAULT_VISION_POOL if m != primary]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost based on standard Gemini API token rates."""
    norm = model.lower().replace("models/", "")
    rates = MODEL_PRICING_USD_PER_1M.get(norm)
    if not rates:
        for prefix, r in MODEL_PRICING_USD_PER_1M.items():
            if norm.startswith(prefix):
                rates = r
                break
    if not rates:
        rates = MODEL_PRICING_USD_PER_1M[DEFAULT_AGENT_MODEL]
    return round((input_tokens / 1_000_000.0) * rates["input"] + (output_tokens / 1_000_000.0) * rates["output"], 6)


def call_gemini(
    *,
    model: str,
    contents: list[dict[str, Any]],
    system_instruction: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    response_mime_type: str | None = None,
    temperature: float = 0.1,
    max_output_tokens: int = 8192,
    timeout_sec: int = 35,
    max_retries: int = 3,
    api_key: str | None = None,
    pool: ModelPool | None = None,
) -> dict[str, Any]:
    """Call Gemini v1beta generateContent using header auth (x-goog-api-key)."""
    key = (api_key or get_gemini_api_key()).strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env or export it in your shell."
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": key,
    }
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if response_mime_type and not tools:
        gen_cfg["responseMimeType"] = response_mime_type

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if tools:
        payload["tools"] = [{"functionDeclarations": tools}]

    last_err: Exception | None = None
    for attempt in range(max_retries):
        if pool is not None:
            pool.wait_turn(model)
        t0 = time.time()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
            latency_ms = int((time.time() - t0) * 1000)
            if resp.status_code == 429:
                body_low = resp.text.lower()
                if (
                    "requests per day" in body_low
                    or "per_day" in body_low
                    or re.search(r"retry in \d+h", body_low)
                ):
                    if pool is not None:
                        pool.mark_exhausted(model, "daily quota")
                    raise ModelUnavailableError(f"Gemini 429 daily quota on {model}: {resp.text[:300]}")
                m = re.search(r"retry in ([0-9.]+)s", resp.text, re.I)
                wait = float(m.group(1)) + 1.5 if m else 15.0
                last_err = RuntimeError(f"Gemini HTTP 429 on {model}: {resp.text[:300]}")
                if pool is not None:
                    pool.backoff_model(model, wait)
                else:
                    time.sleep(wait)
                continue

            if resp.status_code in (500, 502, 503, 504):
                wait = 6.0 * (attempt + 1)
                last_err = ModelUnavailableError(f"Gemini HTTP {resp.status_code} on {model}: {resp.text[:300]}")
                if pool is not None:
                    pool.backoff_model(model, wait)
                else:
                    time.sleep(wait)
                continue

            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini HTTP {resp.status_code} on {model}: {resp.text[:500]}")

            data = resp.json()
            data["_latency_ms"] = latency_ms
            return data
        except requests.RequestException as exc:
            wait = 6.0 * (attempt + 1)
            last_err = ModelUnavailableError(f"Gemini network error on {model}: {type(exc).__name__}")
            if pool is not None:
                pool.backoff_model(model, wait)
            else:
                time.sleep(wait)

    if isinstance(last_err, ModelUnavailableError):
        raise last_err
    raise ModelUnavailableError(str(last_err or f"Gemini call failed on {model} after {max_retries} retries."))


def extract_usage_record(resp: dict[str, Any], model: str, purpose: str) -> dict[str, Any]:
    """Normalize token usage metadata from a Gemini response."""
    um = resp.get("usageMetadata", {})
    prompt_toks = int(um.get("promptTokenCount", 0))
    cand_toks = int(um.get("candidatesTokenCount", 0))
    thought_toks = int(um.get("thoughtsTokenCount", 0))
    out_toks = cand_toks + thought_toks
    total_toks = int(um.get("totalTokenCount", prompt_toks + out_toks))
    return {
        "model": model,
        "purpose": purpose,
        "prompt_tokens": prompt_toks,
        "candidates_tokens": cand_toks,
        "thoughts_tokens": thought_toks,
        "output_tokens": out_toks,
        "total_tokens": total_toks,
        "latency_ms": int(resp.get("_latency_ms", 0)),
    }
