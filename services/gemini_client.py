"""Reusable Google Gemini API client wrapper using the official google-genai SDK."""

from collections.abc import Callable
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import httpx2

from config.settings import Settings, load_settings

logger = logging.getLogger(__name__)

_KEY_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{10,}|AQ\.[0-9A-Za-z\-_]{10,})")
_PLACEHOLDER_KEY = "your_gemini_api_key_here"


class GeminiClientError(Exception):
    """Base application-level error raised by GeminiClient."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when configuration or caller input (API key, model, prompt) is invalid."""


class GeminiAuthenticationError(GeminiClientError):
    """Raised when the Gemini API rejects credentials (401/403)."""


class GeminiModelError(GeminiClientError):
    """Raised when the requested Gemini model is unavailable or unsupported (404)."""


class GeminiRateLimitError(GeminiClientError):
    """Raised when Gemini API rate-limit or quota is exhausted (429)."""


class GeminiTimeoutError(GeminiClientError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class GeminiNetworkError(GeminiClientError):
    """Raised when a network or transport failure prevents reaching Gemini."""


class GeminiEmptyResponseError(GeminiClientError):
    """Raised when Gemini returns an empty or whitespace-only text response."""


class GeminiAPIError(GeminiClientError):
    """Raised for other non-retryable or unexpected Gemini API errors."""


def sanitize_error_message(message: str, api_key: str = "") -> str:
    """Remove any API key tokens from error strings before logging or raising."""
    cleaned = str(message)
    if api_key and api_key.strip():
        cleaned = cleaned.replace(api_key.strip(), "[REDACTED]")
    cleaned = _KEY_PATTERN.sub("[REDACTED]", cleaned)
    cleaned = re.sub(r"(key=)[^&\s]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


class GeminiClient:
    """Thin, reliable wrapper around google.genai.Client with retry and error handling."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        app_settings: Settings | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        base_backoff_seconds: float = 1.0,
    ) -> None:
        """Initialize the Gemini client from explicit arguments or application settings."""
        cfg = app_settings or load_settings()

        raw_key = cfg.gemini_api_key if api_key is None else api_key
        cleaned_key = (raw_key or "").strip()
        if not cleaned_key or cleaned_key == _PLACEHOLDER_KEY:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Add a valid GEMINI_API_KEY to your local .env file."
            )

        resolved_model = (cfg.gemini_model if model is None else model).strip()
        if not resolved_model:
            raise GeminiConfigurationError("GEMINI_MODEL must be a non-empty model name.")

        resolved_timeout = (
            cfg.gemini_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        if resolved_timeout <= 0:
            raise GeminiConfigurationError("timeout_seconds must be greater than 0.")

        resolved_retries = cfg.gemini_max_retries if max_retries is None else max_retries
        if resolved_retries < 0:
            raise GeminiConfigurationError("max_retries must be 0 or greater.")

        self._api_key = cleaned_key
        self.model = resolved_model
        self.timeout_seconds = resolved_timeout
        self.max_retries = resolved_retries
        self._sleep = sleep_fn
        self._base_backoff_seconds = base_backoff_seconds

        if client is not None:
            self._client = client
        else:
            http_options = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=http_options,
            )

    def __repr__(self) -> str:
        """Return a safe representation without exposing the API key."""
        return (
            f"GeminiClient(model={self.model!r}, "
            f"timeout_seconds={self.timeout_seconds}, "
            f"max_retries={self.max_retries})"
        )

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        top_p: float | None = None,
        model: str | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
    ) -> str:
        """Generate text from Gemini with validation and transient-error retries."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise GeminiConfigurationError("Prompt must be a non-empty string.")

        target_model = self.model if model is None else model.strip()
        if not target_model:
            raise GeminiConfigurationError("Model name must be a non-empty string.")

        config_kwargs: dict[str, Any] = {
            "http_options": types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
        }
        if system_instruction is not None and system_instruction.strip():
            config_kwargs["system_instruction"] = system_instruction.strip()
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        if top_p is not None:
            config_kwargs["top_p"] = top_p
        if response_mime_type is not None:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)

        last_error: GeminiClientError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None) if response is not None else None
                if not isinstance(text, str) or not text.strip():
                    raise GeminiEmptyResponseError(
                        f"Gemini model '{target_model}' returned an empty response."
                    )
                return text.strip()
            except GeminiEmptyResponseError:
                raise
            except Exception as exc:
                mapped_error, retryable = self._classify_exception(exc, target_model)
                last_error = mapped_error
                if retryable and attempt < self.max_retries:
                    delay = self._base_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Transient Gemini error on attempt %d/%d (%s). Retrying in %.2fs.",
                        attempt + 1,
                        self.max_retries + 1,
                        type(mapped_error).__name__,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise mapped_error from exc

        assert last_error is not None  # pragma: no cover
        raise last_error

    def _classify_exception(
        self,
        exc: Exception,
        target_model: str,
    ) -> tuple[GeminiClientError, bool]:
        """Map SDK/transport exceptions to sanitized application errors and retryability."""
        safe_msg = sanitize_error_message(str(exc), self._api_key)

        if isinstance(exc, (TimeoutError, httpx2.TimeoutException)):
            return (
                GeminiTimeoutError(
                    f"Gemini request timed out after {self.timeout_seconds}s: {safe_msg}"
                ),
                True,
            )

        if isinstance(exc, (ConnectionError, httpx2.TransportError, OSError)):
            return (
                GeminiNetworkError(f"Network error contacting Gemini API: {safe_msg}"),
                True,
            )

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()

            if code in (401, 403) or "API_KEY_INVALID" in safe_msg or status in (
                "UNAUTHENTICATED",
                "PERMISSION_DENIED",
            ):
                return (
                    GeminiAuthenticationError(
                        f"Gemini API authentication failed (HTTP {code}): {safe_msg}"
                    ),
                    False,
                )

            if code == 404 or status == "NOT_FOUND":
                return (
                    GeminiModelError(
                        f"Gemini model '{target_model}' was not found or is unavailable: {safe_msg}"
                    ),
                    False,
                )

            if code == 429 or status == "RESOURCE_EXHAUSTED":
                return (
                    GeminiRateLimitError(
                        f"Gemini API rate limit or quota exceeded (HTTP 429): {safe_msg}"
                    ),
                    True,
                )

            if isinstance(code, int) and code >= 500:
                return (
                    GeminiAPIError(
                        f"Gemini service error (HTTP {code}): {safe_msg}"
                    ),
                    True,
                )

            return (
                GeminiAPIError(f"Gemini API request failed (HTTP {code}): {safe_msg}"),
                False,
            )

        return (
            GeminiAPIError(f"Unexpected Gemini client error: {safe_msg}"),
            False,
        )
