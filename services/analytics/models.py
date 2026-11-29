"""Structured result and KPI summary models for the analytics engine (Phase 8)."""

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class AnalyticsResult:
    """Consistent container returned by tabular/chart-ready analytics functions."""

    data: pd.DataFrame
    columns: list[str]
    row_count: int
    execution_time_ms: float
    applied_filters: dict[str, str | None]
    analysis_period: tuple[str | None, str | None]
    empty: bool
    truncated: bool
    validated_sql: str | None = None

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        execution_time_ms: float,
        applied_filters: dict[str, str | None],
        analysis_period: tuple[str | None, str | None],
        applied_limit: int | None = None,
        validated_sql: str | None = None,
    ) -> "AnalyticsResult":
        """Build an AnalyticsResult cleanly from a pandas DataFrame."""
        row_count = int(len(df))
        truncated = bool(applied_limit is not None and row_count >= applied_limit)
        return cls(
            data=df,
            columns=list(df.columns),
            row_count=row_count,
            execution_time_ms=execution_time_ms,
            applied_filters=applied_filters,
            analysis_period=analysis_period,
            empty=row_count == 0,
            truncated=truncated,
            validated_sql=validated_sql,
        )


@dataclass(frozen=True)
class KPISummary:
    """Verified core business KPIs for a selected filter scope."""

    total_revenue: float
    total_profit: float
    profit_margin_pct: float
    total_orders: int
    total_customers: int
    total_products_sold: int
    total_quantity: int
    average_order_value: float
    average_line_item_discount: float
    revenue_growth_pct: float | None
    profit_growth_pct: float | None
    comparison_note: str | None
    applied_filters: dict[str, str | None]
    analysis_period: tuple[str | None, str | None]
    execution_time_ms: float
    empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/UI-friendly dictionary representation of the KPI summary."""
        return asdict(self)
