"""Security, PII redaction, CORS, rate-limiting, and quota helpers for SmartBI API."""

from collections import deque
from datetime import date
import os
import re
from threading import Lock
import time
from typing import Any

PII_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "customer_name",
        "customer_id",
        "postal_code",
    }
)

_SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{10,}|GEMINI_API_KEY\s*=\s*\S+)")


def parse_allowed_origins() -> list[str]:
    """Parse comma-separated CORS origins from ALLOWED_ORIGINS with safe local defaults."""
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if raw:
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def sanitize_error_message(exc: Exception | str) -> str:
    """Return a clean public error string without API keys or sensitive file paths."""
    msg = str(exc) if not isinstance(exc, str) else exc
    msg = _SECRET_PATTERN.sub("[REDACTED_SECRET]", msg)
    return msg[:300]


def scrub_pii_from_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Remove PII columns from row dictionaries and report whether any redaction occurred."""
    redacted = False
    cleaned: list[dict[str, Any]] = []
    for row in records:
        if not isinstance(row, dict):
            cleaned.append(row)
            continue
        new_row: dict[str, Any] = {}
        for key, value in row.items():
            if str(key).strip().lower() in PII_COLUMN_NAMES:
                redacted = True
                continue
            new_row[key] = value
        cleaned.append(new_row)
    return cleaned, redacted


def scrub_pii_recursive(payload: Any) -> Any:
    """Recursively strip PII keys from nested JSON-serializable payloads."""
    if isinstance(payload, list):
        return [scrub_pii_recursive(item) for item in payload]
    if isinstance(payload, dict):
        result: dict[str, Any] = {}
        for key, value in payload.items():
            if str(key).strip().lower() in PII_COLUMN_NAMES:
                continue
            result[key] = scrub_pii_recursive(value)
        return result
    return payload


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter for public API protection."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Record request if within budget; return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class DailyGeminiQuotaGuard:
    """Thread-safe daily cap on live Gemini API calls to protect free-tier quota."""

    def __init__(self, max_daily_calls: int | None = None) -> None:
        env_cap = os.getenv("MAX_DAILY_GEMINI_CALLS", "200")
        try:
            parsed = int(env_cap)
        except ValueError:
            parsed = 200
        self.max_daily_calls = max_daily_calls if max_daily_calls is not None else max(0, parsed)
        self._current_day = date.today().isoformat()
        self._count = 0
        self._lock = Lock()

    def consume_if_available(self) -> tuple[bool, int, int]:
        """Try consuming one daily Gemini slot; return (allowed, used_today, cap)."""
        today = date.today().isoformat()
        with self._lock:
            if today != self._current_day:
                self._current_day = today
                self._count = 0
            if self._count >= self.max_daily_calls:
                return False, self._count, self.max_daily_calls
            self._count += 1
            return True, self._count, self.max_daily_calls

    def status(self) -> dict[str, int | str]:
        """Return non-sensitive daily Gemini usage counters."""
        today = date.today().isoformat()
        with self._lock:
            if today != self._current_day:
                self._current_day = today
                self._count = 0
            return {
                "date": self._current_day,
                "used_today": self._count,
                "max_daily_calls": self.max_daily_calls,
            }
