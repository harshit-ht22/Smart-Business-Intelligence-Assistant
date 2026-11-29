"""Application configuration loaded from environment variables and `.env`."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(raw_path: str, base_dir: Path = BASE_DIR) -> Path:
    """Resolve a relative path against the project root or return an absolute path."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def _parse_positive_int(raw_value: str, name: str) -> int:
    """Parse a positive integer setting and raise a clear ValueError on invalid input."""
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value}.")
    return value


def _parse_non_negative_int(raw_value: str, name: str) -> int:
    """Parse a non-negative integer setting and raise a clear ValueError on invalid input."""
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}.") from exc
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to 0, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable configuration settings for the Smart BI Assistant."""

    base_dir: Path
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    database_path: Path
    models_dir: Path
    forecasting_models_dir: Path
    anomaly_models_dir: Path
    rag_dir: Path
    chroma_persist_dir: Path
    gemini_model: str
    gemini_timeout_seconds: int
    gemini_max_retries: int
    embedding_model: str
    sql_max_rows: int
    sql_query_timeout_seconds: int
    max_sql_rows: int
    log_level: str
    gemini_api_key: str = field(default="", repr=False)

    def has_gemini_api_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        cleaned = self.gemini_api_key.strip()
        return bool(cleaned) and cleaned != "your_gemini_api_key_here"

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise a clear configuration error."""
        if not self.has_gemini_api_key():
            raise ValueError(
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Copy .env.example to .env and set a valid GEMINI_API_KEY."
            )
        return self.gemini_api_key.strip()


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    target_env = Path(env_file) if env_file is not None else BASE_DIR / ".env"
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=env_file is not None)

    data_dir = BASE_DIR / "data"
    models_dir = BASE_DIR / "models"
    rag_dir = BASE_DIR / "rag"

    database_path = _resolve_path(
        os.getenv("DATABASE_PATH", "data/business_intelligence.db")
    )
    chroma_persist_dir = _resolve_path(
        os.getenv("CHROMA_PERSIST_DIR", "rag/chroma_db")
    )

    if os.getenv("SQL_MAX_ROWS") is not None:
        sql_max_rows = _parse_positive_int(
            os.getenv("SQL_MAX_ROWS", "1000"),
            name="SQL_MAX_ROWS",
        )
    elif os.getenv("MAX_SQL_ROWS") is not None:
        sql_max_rows = _parse_positive_int(
            os.getenv("MAX_SQL_ROWS", "1000"),
            name="MAX_SQL_ROWS",
        )
    else:
        sql_max_rows = 1000

    sql_query_timeout_seconds = _parse_positive_int(
        os.getenv("SQL_QUERY_TIMEOUT_SECONDS", "5"),
        name="SQL_QUERY_TIMEOUT_SECONDS",
    )
    gemini_timeout_seconds = _parse_positive_int(
        os.getenv("GEMINI_TIMEOUT_SECONDS", "30"),
        name="GEMINI_TIMEOUT_SECONDS",
    )
    gemini_max_retries = _parse_non_negative_int(
        os.getenv("GEMINI_MAX_RETRIES", "3"),
        name="GEMINI_MAX_RETRIES",
    )

    return Settings(
        base_dir=BASE_DIR,
        data_dir=data_dir,
        raw_data_dir=data_dir / "raw",
        processed_data_dir=data_dir / "processed",
        database_path=database_path,
        models_dir=models_dir,
        forecasting_models_dir=models_dir / "forecasting",
        anomaly_models_dir=models_dir / "anomaly",
        rag_dir=rag_dir,
        chroma_persist_dir=chroma_persist_dir,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_timeout_seconds=gemini_timeout_seconds,
        gemini_max_retries=gemini_max_retries,
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        sql_max_rows=sql_max_rows,
        sql_query_timeout_seconds=sql_query_timeout_seconds,
        max_sql_rows=sql_max_rows,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
    )


settings = load_settings()
