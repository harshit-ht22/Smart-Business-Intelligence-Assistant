"""Mocked unit tests for services/gemini_client.py and Phase 5 settings."""

import logging
from pathlib import Path
from types import SimpleNamespace

from google.genai import errors as genai_errors
import httpx2
import pytest

from config.settings import load_settings
from services.gemini_client import (
    GeminiAPIError,
    GeminiAuthenticationError,
    GeminiClient,
    GeminiConfigurationError,
    GeminiEmptyResponseError,
    GeminiModelError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)


class FakeModels:
    """Simple programmable fake for client.models.generate_content."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_fake_client(outcomes: list[object]) -> tuple[SimpleNamespace, FakeModels]:
    models = FakeModels(outcomes)
    return SimpleNamespace(models=models), models


def test_settings_loads_timeout_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GEMINI_TIMEOUT_SECONDS and GEMINI_MAX_RETRIES are loaded from .env."""
    for var in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_TIMEOUT_SECONDS", "GEMINI_MAX_RETRIES"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=dummy-key-for-test",
                "GEMINI_MODEL=gemini-3.5-flash-lite",
                "GEMINI_TIMEOUT_SECONDS=45",
                "GEMINI_MAX_RETRIES=2",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_settings(env_file=env_file)
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.gemini_timeout_seconds == 45
    assert cfg.gemini_max_retries == 2


def test_missing_or_placeholder_api_key_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GeminiClient fails cleanly when GEMINI_API_KEY is missing or placeholder."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    cfg = load_settings(env_file=tmp_path / "missing.env")

    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        GeminiClient(app_settings=cfg)

    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        GeminiClient(api_key="", app_settings=cfg)


def test_successful_initialization_and_text_generation() -> None:
    """Verify client initialization, model configuration, and text generation."""
    fake_sdk, fake_models = _make_fake_client([SimpleNamespace(text="  GEMINI_CONNECTION_OK  ")])
    client = GeminiClient(
        api_key="AIzaFakeTestKey1234567890",
        model="gemini-3.5-flash-lite",
        timeout_seconds=25,
        max_retries=2,
        client=fake_sdk,
    )

    reply = client.generate_text(
        "Say ok",
        system_instruction="Be concise.",
        temperature=0.0,
        max_output_tokens=64,
    )

    assert reply == "GEMINI_CONNECTION_OK"
    assert len(fake_models.calls) == 1
    assert fake_models.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert fake_models.calls[0]["config"].system_instruction == "Be concise."
    assert fake_models.calls[0]["config"].temperature == 0.0
    assert fake_models.calls[0]["config"].max_output_tokens == 64
    assert "AIzaFakeTestKey1234567890" not in repr(client)


def test_configurable_model_selection() -> None:
    """Verify model can be configured at initialization or per call."""
    fake_sdk, fake_models = _make_fake_client(
        [SimpleNamespace(text="first"), SimpleNamespace(text="second")]
    )
    client = GeminiClient(
        api_key="AIzaFakeTestKey1234567890",
        model="gemini-3.6-flash",
        client=fake_sdk,
    )

    assert client.generate_text("hello") == "first"
    assert client.generate_text("hello", model="gemini-3.8-flash") == "second"
    assert fake_models.calls[0]["model"] == "gemini-3.6-flash"
    assert fake_models.calls[1]["model"] == "gemini-3.8-flash"


@pytest.mark.parametrize("bad_prompt", ["", "   ", "\n\t"])
def test_empty_prompt_rejected(bad_prompt: str) -> None:
    """Verify empty or whitespace-only prompts raise GeminiConfigurationError."""
    fake_sdk, fake_models = _make_fake_client([])
    client = GeminiClient(api_key="AIzaFakeTestKey1234567890", client=fake_sdk)

    with pytest.raises(GeminiConfigurationError, match="Prompt"):
        client.generate_text(bad_prompt)
    assert fake_models.calls == []


@pytest.mark.parametrize("bad_response", [SimpleNamespace(text=""), SimpleNamespace(text="   "), SimpleNamespace(text=None)])
def test_empty_model_response_raises_error(bad_response: object) -> None:
    """Verify empty or None responses raise GeminiEmptyResponseError."""
    fake_sdk, _ = _make_fake_client([bad_response])
    client = GeminiClient(api_key="AIzaFakeTestKey1234567890", client=fake_sdk)

    with pytest.raises(GeminiEmptyResponseError):
        client.generate_text("Hi")


def test_invalid_credentials_fails_without_retry() -> None:
    """Verify HTTP 401/403 authentication errors fail immediately with 0 retries."""
    auth_err = genai_errors.ClientError(
        401,
        {"error": {"message": "API_KEY_INVALID for key AIzaFakeSecret123456789", "status": "UNAUTHENTICATED"}},
    )
    fake_sdk, fake_models = _make_fake_client([auth_err])
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        max_retries=3,
        client=fake_sdk,
    )

    with pytest.raises(GeminiAuthenticationError) as exc_info:
        client.generate_text("Test")

    assert len(fake_models.calls) == 1
    assert "AIzaFakeSecret123456789" not in str(exc_info.value)


def test_unsupported_model_fails_without_retry() -> None:
    """Verify HTTP 404 model errors raise GeminiModelError without retrying."""
    not_found = genai_errors.ClientError(
        404,
        {"error": {"message": "models/bad-model is not found", "status": "NOT_FOUND"}},
    )
    fake_sdk, fake_models = _make_fake_client([not_found])
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        model="bad-model",
        max_retries=3,
        client=fake_sdk,
    )

    with pytest.raises(GeminiModelError):
        client.generate_text("Test")
    assert len(fake_models.calls) == 1


def test_rate_limit_retries_and_succeeds() -> None:
    """Verify 429 rate-limit retries with exponential backoff and succeeds on recovery."""
    rate_limit = genai_errors.ClientError(
        429,
        {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    delays: list[float] = []
    fake_sdk, fake_models = _make_fake_client(
        [rate_limit, rate_limit, SimpleNamespace(text="RECOVERED")]
    )
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        max_retries=2,
        client=fake_sdk,
        sleep_fn=delays.append,
        base_backoff_seconds=0.5,
    )

    assert client.generate_text("Test") == "RECOVERED"
    assert len(fake_models.calls) == 3
    assert delays == [0.5, 1.0]


def test_rate_limit_exhausted_raises_error() -> None:
    """Verify exhausted 429 retries raise GeminiRateLimitError."""
    rate_limit = genai_errors.ClientError(
        429,
        {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    fake_sdk, fake_models = _make_fake_client([rate_limit, rate_limit])
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        max_retries=1,
        client=fake_sdk,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(GeminiRateLimitError):
        client.generate_text("Test")
    assert len(fake_models.calls) == 2


def test_network_failure_retries_and_raises() -> None:
    """Verify transient network errors retry up to max_retries then raise GeminiNetworkError."""
    net_err = httpx2.ConnectError("DNS lookup failed")
    fake_sdk, fake_models = _make_fake_client([net_err, net_err])
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        max_retries=1,
        client=fake_sdk,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(GeminiNetworkError):
        client.generate_text("Test")
    assert len(fake_models.calls) == 2


def test_timeout_retries_and_raises() -> None:
    """Verify timeouts retry up to max_retries then raise GeminiTimeoutError."""
    timeout_err = httpx2.ReadTimeout("Timed out")
    fake_sdk, fake_models = _make_fake_client([timeout_err, timeout_err])
    client = GeminiClient(
        api_key="AIzaFakeSecret123456789",
        timeout_seconds=10,
        max_retries=1,
        client=fake_sdk,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(GeminiTimeoutError, match="10s"):
        client.generate_text("Test")
    assert len(fake_models.calls) == 2


def test_secret_is_never_leaked_in_logs_or_exceptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify API keys embedded in upstream errors never appear in logs or raised exceptions."""
    secret = "AIzaSuperSecretKeyShouldNeverLeak999"
    upstream_err = RuntimeError(f"Request failed with key={secret} in URL")
    fake_sdk, _ = _make_fake_client([upstream_err])
    client = GeminiClient(
        api_key=secret,
        max_retries=1,
        client=fake_sdk,
        sleep_fn=lambda _: None,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(GeminiAPIError) as exc_info:
            client.generate_text("Test")

    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret not in caplog.text
