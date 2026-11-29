# Google Gemini API Setup & Client Guide

## 1. Purpose of Gemini in This Project

Within the **Smart Business Intelligence Assistant**, the Gemini LLM client (`services/gemini_client.py`) serves as the shared language-model layer for downstream modules:
- **Text-to-SQL (Phase 7):** Translates natural-language business questions into validated SQLite `SELECT` / `WITH` queries using the database schema.
- **Evidence-Grounded Insight Generation (Phase 14):** Converts SQL results, forecasting outputs, detected anomalies, and retrieved RAG chunks into structured, evidence-checked explanations.

This module intentionally stays independent of SQLite, Streamlit, forecasting, and anomaly detection.

---

## 2. Official SDK Used

- **Package:** `google-genai` (`google-genai>=3.0.0`, installed `3.6.1`)
- **Import:** `from google import genai`
- **Why:** `google-genai` is the current official Google Gemini Python SDK. Legacy `google-generativeai` is not used.

---

## 3. Selected Model & Rationale

- **Default Model (`GEMINI_MODEL`):** `gemini-3.5-flash-lite`
- **Reason for Selection (per official Gemini API documentation):**
  - `gemini-2.0-flash` is shut down, and `gemini-2.5-flash` is deprecated (with API requests automatically routing to `gemini-3.5-flash-lite` effective December 1, 2026).
  - `gemini-3.5-flash-lite` is a **Stable** Flash-Lite model available on the **Free Tier**, optimized for low-latency, high-throughput structured parsing and data analysis workloads.
  - Because `GEMINI_MODEL` is configurable via `.env` (or per-call override), you can switch to other active models such as `gemini-3.6-flash` or `gemini-3.8-flash` without changing code.

---

## 4. API Key Setup Instructions

1. Create a Google Gemini API key in Google AI Studio.
2. Copy `.env.example` to `.env` in the project root:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Open `.env` and set your key:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   ```
4. Never paste real keys into `.env.example` or commit `.env` to Git.

---

## 5. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required, no default)* | Secret API key loaded via `python-dotenv` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Configurable Gemini model identifier |
| `GEMINI_TIMEOUT_SECONDS` | `30` | HTTP request timeout in seconds (converted to ms for `HttpOptions`) |
| `GEMINI_MAX_RETRIES` | `3` | Maximum retry attempts for transient failures only |

---

## 6. Gemini Client Usage Example

```python
from services.gemini_client import GeminiClient

client = GeminiClient()
reply = client.generate_text(
    prompt="Summarize why SQL safety validation matters.",
    system_instruction="Be concise.",
)
print(reply)
```

---

## 7. Error-Handling & Retry Strategy

`services/gemini_client.py` maps SDK/transport failures into sanitized application exceptions:
- **Non-retryable (fail immediately):**
  - `GeminiConfigurationError`: missing/placeholder `GEMINI_API_KEY`, empty prompt, invalid parameters.
  - `GeminiAuthenticationError`: HTTP `401` / `403` invalid credentials.
  - `GeminiModelError`: HTTP `404` unavailable or unsupported model.
  - `GeminiEmptyResponseError`: empty or whitespace-only response text.
  - `GeminiAPIError`: other non-retryable `4xx` / unexpected errors.
- **Retryable with exponential backoff (`base_backoff * 2^attempt` up to `GEMINI_MAX_RETRIES`):**
  - `GeminiRateLimitError` (`429` / `RESOURCE_EXHAUSTED`)
  - `GeminiTimeoutError` (request timeout)
  - `GeminiNetworkError` (connection / transport error)
  - HTTP `5xx` server errors (`GeminiAPIError`)

The client never silently switches models or returns fabricated fallback text on failure.

---

## 8. Rate-Limit & Quota Limitations

- Gemini API Free Tier accounts are subject to per-minute and daily request/token rate limits enforced by Google AI Studio (exact limits depend on account tier and model).
- Repeated bursts (e.g., Phase 7 / Phase 16 evaluation loops) may trigger HTTP `429` errors; `GeminiClient` applies bounded exponential backoff retries and raises `GeminiRateLimitError` if quota remains exhausted.

---

## 9. Live Connection Test Results

Run command (reading directly from `.env`, no overrides):
```powershell
.\.venv\Scripts\python.exe scripts/test_gemini_connection.py
```

Observed results:
- **Configured model:** `gemini-3.5-flash-lite`
- **Connection status:** `SUCCESS`
- **Measured response latency:** `1.031s`
- **Model response:** `GEMINI_CONNECTION_OK`

Additional live observations during setup:
- `gemini-2.5-flash` returned `404 NOT_FOUND` (`This model models/gemini-2.5-flash is no longer available to new users`).
- `gemini-3.8-flash` temporarily returned `503 UNAVAILABLE` under high demand, exercising exponential backoff (`1.00s`, `2.00s`, `4.00s`) cleanly without exposing credentials.

---

## 10. Security Precautions

- `.env` is listed in `.gitignore` and verified untracked by Git.
- `.env.example` contains placeholder values only.
- `Settings.gemini_api_key` uses `field(default="", repr=False)` and `GeminiClient.__repr__()` omits the key.
- `sanitize_error_message()` redacts API key substrings and common key patterns (`AIza...`, `AQ....`, `key=...`) from all raised exceptions and warning logs.
