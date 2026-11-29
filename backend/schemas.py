"""Pydantic request schemas for the SmartBI FastAPI service."""

from typing import Literal

from pydantic import BaseModel, Field


class CopilotAskRequest(BaseModel):
    """Natural-language question payload for BusinessAssistantService."""

    question: str = Field(..., min_length=2, max_length=600)
    session_id: str | None = Field(default=None, max_length=64)
    start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    category: str | None = Field(default=None, max_length=64)
    sub_category: str | None = Field(default=None, max_length=64)
    region: str | None = Field(default=None, max_length=64)
    segment: str | None = Field(default=None, max_length=64)
    forecast_horizon: int | None = Field(default=None, ge=1, le=24)
    forecast_model: str | None = Field(default=None, max_length=64)
    anomaly_model: str | None = Field(default=None, max_length=64)
    anomaly_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    use_gemini: bool = True


class InvestigationPayload(BaseModel):
    """Structured Root Cause Investigator request payload."""

    investigation_type: Literal[
        "revenue_change",
        "revenue_spike",
        "revenue_drop",
        "profitability_decline",
        "category_underperformance",
        "region_underperformance",
        "discount_impact",
        "anomaly_day",
        "loss_making_products",
        "high_sales_low_profit",
    ] = "revenue_change"
    metric: Literal[
        "sales",
        "profit",
        "profit_margin_pct",
        "avg_discount",
        "order_count",
        "loss_item_count",
    ] = "sales"
    start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    comparison_start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    comparison_end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    category: str | None = Field(default=None, max_length=64)
    sub_category: str | None = Field(default=None, max_length=64)
    region: str | None = Field(default=None, max_length=64)
    segment: str | None = Field(default=None, max_length=64)
    baseline_method: Literal[
        "previous_period",
        "same_period_last_year",
        "trailing_mean",
        "trailing_median",
        "overall_mean",
        "day_of_week_median",
        "model_estimate",
    ] = "previous_period"
    anomaly_model: str | None = Field(default=None, max_length=64)
    include_rag: bool = True
    top_n: int = Field(default=8, ge=1, le=20)


class SQLQueryRequest(BaseModel):
    """Read-only SQL execution request validated by SQLSafetyValidator."""

    sql: str = Field(..., min_length=6, max_length=4000)


class GeminiProbeRequest(BaseModel):
    """Optional minimal live Gemini connectivity verification request."""

    confirm: bool = True
