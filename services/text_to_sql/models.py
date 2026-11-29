"""Pydantic and dataclass models for the Text-to-SQL pipeline (Phase 7)."""

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field


class LLMGeneratedSQL(BaseModel):
    """Structured JSON schema expected from Gemini Text-to-SQL generation."""

    status: Literal["ok", "ambiguous", "unsupported"]
    sql: str | None = Field(default=None)
    reason: str | None = Field(default=None)


@dataclass(frozen=True)
class TextToSQLResult:
    """Structured end-to-end result returned by TextToSQLService."""

    question: str
    status: str
    generated_sql: str | None = None
    validated_sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    sql_execution_time_ms: float = 0.0
    gemini_generation_time_ms: float = 0.0
    total_processing_time_ms: float = 0.0
    applied_limit: int | None = None
    truncated: bool = False
    error_message: str | None = None
    correction_attempted: bool = False

    @property
    def is_success(self) -> bool:
        """Return True when SQL executed cleanly (with 0 or more rows)."""
        return self.status in ("success", "empty_result")

    def to_dataframe(self) -> pd.DataFrame:
        """Convert query result rows and columns into a pandas DataFrame."""
        return pd.DataFrame(self.rows, columns=self.columns)
