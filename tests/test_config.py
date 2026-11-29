"""Configuration and repository structure tests for Phase 2."""

from pathlib import Path
import subprocess

import pytest

import config.settings as settings_module
from config.settings import BASE_DIR, Settings, load_settings


def test_import_config_settings_exposes_defaults() -> None:
    """Verify config.settings imports cleanly and resolves project paths."""
    assert isinstance(settings_module.settings, Settings)
    assert settings_module.settings.base_dir == BASE_DIR
    assert settings_module.settings.data_dir == BASE_DIR / "data"
    assert settings_module.settings.database_path.name == "business_intelligence.db"
    assert settings_module.settings.max_sql_rows > 0


def test_load_settings_from_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_settings reads values from a .env file using python-dotenv."""
    for var_name in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "DATABASE_PATH",
        "CHROMA_PERSIST_DIR",
        "EMBEDDING_MODEL",
        "SQL_MAX_ROWS",
        "MAX_SQL_ROWS",
        "LOG_LEVEL",
    ):
        monkeypatch.delenv(var_name, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=test-placeholder-value",
                "GEMINI_MODEL=gemini-2.5-flash",
                "DATABASE_PATH=data/custom.db",
                "CHROMA_PERSIST_DIR=rag/custom_chroma",
                "EMBEDDING_MODEL=all-MiniLM-L6-v2",
                "MAX_SQL_ROWS=150",
                "LOG_LEVEL=debug",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_settings(env_file=env_file)

    assert loaded.gemini_model == "gemini-2.5-flash"
    assert loaded.database_path == (BASE_DIR / "data/custom.db").resolve()
    assert loaded.chroma_persist_dir == (BASE_DIR / "rag/custom_chroma").resolve()
    assert loaded.embedding_model == "all-MiniLM-L6-v2"
    assert loaded.max_sql_rows == 150
    assert loaded.log_level == "DEBUG"
    assert loaded.require_gemini_api_key() == "test-placeholder-value"
    assert "test-placeholder-value" not in repr(loaded)


def test_require_gemini_api_key_rejects_missing_or_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing or placeholder API keys raise a clear ValueError."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    loaded = load_settings(env_file=tmp_path / "nonexistent.env")

    assert not loaded.has_gemini_api_key()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        loaded.require_gemini_api_key()


@pytest.mark.parametrize("bad_value", ["0", "-10", "not-an-int"])
def test_invalid_max_sql_rows_raises_value_error(
    bad_value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid MAX_SQL_ROWS values fail fast with ValueError."""
    monkeypatch.delenv("SQL_MAX_ROWS", raising=False)
    monkeypatch.setenv("MAX_SQL_ROWS", bad_value)
    with pytest.raises(ValueError, match="MAX_SQL_ROWS"):
        load_settings(env_file=tmp_path / "nonexistent.env")


def test_required_repository_layout_exists() -> None:
    """Verify folders and entry files match AGENTS.md section 5."""
    expected_paths = [
        "app.py",
        "app",
        "config",
        "config/settings.py",
        "data/raw",
        "data/processed",
        "database",
        "services",
        "services/text_to_sql",
        "services/sql_safety",
        "services/analytics",
        "services/forecasting",
        "services/anomaly_detection",
        "services/investigator",
        "services/insights",
        "models/forecasting",
        "models/anomaly",
        "rag",
        "scripts",
        "tests",
        "docs/ROADMAP.md",
        "docs/PROGRESS.md",
        ".env.example",
        "requirements.txt",
        "README.md",
    ]
    for relative_path in expected_paths:
        assert (BASE_DIR / relative_path).exists(), f"Missing path: {relative_path}"


def test_sensitive_and_generated_paths_are_git_ignored() -> None:
    """Verify .env, .venv, database files, and model artifacts are ignored by Git."""
    ignored_candidates = [
        ".env",
        ".venv",
        "data/business_intelligence.db",
        "models/forecasting/lstm.keras",
        "models/anomaly/cnn.keras",
        "rag/chroma_db/chroma.sqlite3",
    ]
    for candidate in ignored_candidates:
        result = subprocess.run(
            ["git", "check-ignore", "-q", candidate],
            cwd=BASE_DIR,
            check=False,
        )
        assert result.returncode == 0, f"Expected Git to ignore {candidate}"
