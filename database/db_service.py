"""Read-only SQLite execution service protected by AST validation and SQLite guards."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
from typing import Any

import pandas as pd

from config.settings import settings
from services.sql_safety.validator import ALLOWED_TABLES, SQLSafetyValidator

BLOCKED_SQLITE_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
        "randomblob",
        "zeroblob",
        "sqlite_version",
        "sqlite_source_id",
        "sqlite_compileoption_get",
        "sqlite_compileoption_used",
        "sqlite_offset",
        "edit",
        "readfile",
        "writefile",
    }
)


class DatabaseServiceError(Exception):
    """Base error raised by DatabaseService."""


class SQLValidationError(DatabaseServiceError):
    """Raised when an externally supplied SQL query fails safety validation."""


class QueryTimeoutError(DatabaseServiceError):
    """Raised when query execution exceeds the configured timeout."""


class QueryExecutionError(DatabaseServiceError):
    """Raised when SQLite fails while executing a validated read-only query."""


@dataclass(frozen=True)
class QueryResult:
    """Structured result returned from a read-only database query."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    execution_time_ms: float
    validated_sql: str
    applied_limit: int

    def to_dataframe(self) -> pd.DataFrame:
        """Convert query columns and rows into a pandas DataFrame."""
        return pd.DataFrame(self.rows, columns=self.columns)


class DatabaseService:
    """Read-only SQLite query service enforcing defense-in-depth protections.

    Note: This layer provides defense-in-depth for an academic prototype; it never
    exposes a public method that executes unvalidated external SQL.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
        validator: SQLSafetyValidator | None = None,
    ) -> None:
        """Initialize the read-only service with database path, limits, and validator."""
        self.db_path = Path(db_path) if db_path is not None else settings.database_path
        self.max_rows = settings.sql_max_rows if max_rows is None else max_rows
        if self.max_rows <= 0:
            raise ValueError("max_rows must be greater than 0.")

        resolved_timeout = (
            float(settings.sql_query_timeout_seconds)
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        if resolved_timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")
        self.timeout_seconds = resolved_timeout

        self.validator = validator or SQLSafetyValidator(
            allowed_tables=ALLOWED_TABLES,
            max_rows=self.max_rows,
        )

    def execute_query(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
    ) -> QueryResult:
        """Validate external SQL, execute it in read-only mode, and return QueryResult."""
        validation = self.validator.validate(sql)
        if not validation.is_valid or validation.validated_sql is None:
            raise SQLValidationError(
                validation.reason or "SQL query rejected by safety validator."
            )

        if not self.db_path.is_file():
            raise DatabaseServiceError(
                f"SQLite database file not found: {self.db_path}"
            )

        validated_sql = validation.validated_sql
        bound_params = tuple(params) if params is not None else ()
        conn = self._open_read_only_connection()
        start_time = time.perf_counter()
        deadline = time.monotonic() + self.timeout_seconds

        def _progress_check() -> int:
            # Return non-zero to interrupt SQLite VM execution after deadline.
            return 1 if time.monotonic() > deadline else 0

        try:
            conn.set_progress_handler(_progress_check, 10000)
            cursor = (
                conn.execute(validated_sql, bound_params)
                if bound_params
                else conn.execute(validated_sql)
            )
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = cursor.fetchmany(self.max_rows)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)

            return QueryResult(
                columns=columns,
                rows=[tuple(row) for row in rows],
                row_count=len(rows),
                execution_time_ms=elapsed_ms,
                validated_sql=validated_sql,
                applied_limit=validation.applied_limit or self.max_rows,
            )
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "interrupted" in msg:
                raise QueryTimeoutError(
                    f"Query exceeded timeout of {self.timeout_seconds:.2f}s."
                ) from exc
            raise QueryExecutionError(f"SQLite execution error: {exc}") from exc
        except sqlite3.DatabaseError as exc:
            raise QueryExecutionError(f"SQLite database error: {exc}") from exc
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def query_to_dataframe(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        """Validate and execute SQL, returning results directly as a pandas DataFrame."""
        return self.execute_query(sql, params=params).to_dataframe()

    def _open_read_only_connection(self) -> sqlite3.Connection:
        """Open SQLite in URI read-only mode, enforce query_only, and install authorizer."""
        db_uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, check_same_thread=False)
        try:
            # Internal trusted setup before installing restrictive authorizer.
            conn.execute("PRAGMA query_only = ON;")
            if hasattr(conn, "enable_load_extension"):
                conn.enable_load_extension(False)
            conn.set_authorizer(self._restrictive_authorizer)
            return conn
        except Exception:
            conn.close()
            raise

    @staticmethod
    def _restrictive_authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        trigger: str | None,
    ) -> int:
        """SQLite authorizer callback restricting execution to approved read-only access."""
        del db_name, trigger  # unused context arguments
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_READ:
            if arg1 and arg1.lower() in ALLOWED_TABLES:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            func_name = (arg2 or "").strip().lower()
            if func_name in BLOCKED_SQLITE_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY
