"""Live connection smoke test for the Google Gemini API (Phase 5)."""

from pathlib import Path
import sys
import time

# Allow running directly via `python scripts/test_gemini_connection.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_settings  # noqa: E402
from services.gemini_client import (  # noqa: E402
    GeminiClient,
    GeminiClientError,
    sanitize_error_message,
)

TEST_PROMPT = "Reply with GEMINI_CONNECTION_OK only."


def main() -> int:
    """Verify configured Gemini credentials and print model response and latency."""
    cfg = load_settings()
    print(f"Configured model   : {cfg.gemini_model}")
    print(f"Timeout (seconds)  : {cfg.gemini_timeout_seconds}")
    print(f"Max retries        : {cfg.gemini_max_retries}")

    try:
        client = GeminiClient(app_settings=cfg)
        start = time.perf_counter()
        reply = client.generate_text(TEST_PROMPT)
        latency_seconds = time.perf_counter() - start
    except GeminiClientError as exc:
        safe_error = sanitize_error_message(str(exc), cfg.gemini_api_key)
        print(f"Connection status  : FAILED")
        print(f"Error              : {type(exc).__name__}: {safe_error}")
        return 1

    print("Connection status  : SUCCESS")
    print(f"Response latency   : {latency_seconds:.3f}s")
    print(f"Model response     : {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
