"""Structured request, plan, evidence, contributor, and result models (Phase 13)."""

from dataclasses import asdict, dataclass, field
from typing import Any

INVESTIGATION_TYPES: tuple[str, ...] = (
    "sales_spike",
    "sales_drop",
    "revenue_growth",
    "revenue_decline",
    "low_profit_margin",
    "loss_making_products",
    "regional_underperformance",
    "excessive_discounts",
    "category_underperformance",
    "historical_anomaly",
)

SUPPORTED_METRICS: tuple[str, ...] = (
    "sales",
    "profit",
    "quantity",
    "profit_margin_pct",
    "average_order_value",
    "avg_discount",
)

ADDITIVE_METRICS: frozenset[str] = frozenset({"sales", "profit", "quantity"})
RATIO_METRICS: frozenset[str] = frozenset({"profit_margin_pct", "average_order_value", "avg_discount"})

BASELINE_METHODS: tuple[str, ...] = (
    "previous_day",
    "previous_week",
    "previous_month",
    "previous_year_same_period",
    "trailing_28d_average",
    "same_weekday_historical_average",
    "explicit",
)


@dataclass(frozen=True)
class InvestigationRequest:
    """Validated user or system investigation input."""

    investigation_type: str
    target_metric: str = "sales"
    target_start_date: str | None = None
    target_end_date: str | None = None
    comparison_start_date: str | None = None
    comparison_end_date: str | None = None
    baseline_method: str | None = None
    category: str | None = None
    sub_category: str | None = None
    region: str | None = None
    segment: str | None = None
    anomaly_date: str | None = None
    anomaly_model: str | None = None
    max_factors: int = 5
    max_queries: int = 45
    max_seconds: float = 15.0


@dataclass(frozen=True)
class BaselinePeriodSummary:
    """Self-documenting statistical baseline metadata computed from historical SQLite data."""

    baseline_method: str
    baseline_start_date: str
    baseline_end_date: str
    target_days: int
    baseline_days: int
    observed_active_days: int
    zero_sales_days: int
    scale_factor: float
    actual_baseline_raw_totals: dict[str, float]
    scaled_baseline_totals: dict[str, float]
    suitability_note: str
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline metadata to plain dict."""
        return asdict(self)


@dataclass(frozen=True)
class InvestigationPlan:
    """Deterministic, auditable execution plan constructed before database queries run."""

    investigation_id: str
    investigation_type: str
    target_metric: str
    target_start_date: str
    target_end_date: str
    baseline_method: str
    comparison_start_date: str
    comparison_end_date: str
    dimensions: tuple[str, ...]
    required_evidence: tuple[str, ...]
    rag_queries: tuple[str, ...]
    rag_categories: tuple[str, ...]
    filters_applied: dict[str, str | None]
    limits: dict[str, int | float]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan cleanly."""
        return asdict(self)


@dataclass(frozen=True)
class EvidenceRecord:
    """Traceable numerical finding tied to an executed read-only SQL reference."""

    evidence_id: str
    metric: str
    target_period: str
    comparison_period: str
    dimension: str
    group_id: str
    actual_value: float
    baseline_value: float
    difference: float
    pct_change: float | None
    sql_reference: str
    data_source: str
    validation_status: str = "VALID"
    validation_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence record."""
        return asdict(self)


@dataclass(frozen=True)
class RankedContributor:
    """Ranked measurable contributor within a single business dimension."""

    rank: int
    dimension: str
    group_id: str
    group_label: str
    metric: str
    target_value: float
    baseline_value: float
    contribution_abs: float
    contribution_pct: float | None
    direction: str
    contributor_role: str
    evidence_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked contributor."""
        return asdict(self)


@dataclass(frozen=True)
class InvestigationResult:
    """Complete evidence-backed investigation report suitable for Phase 14 & Phase 15."""

    investigation_id: str
    status: str
    investigation_type: str
    target_metric: str
    target_period: str
    comparison_period: str
    actual_value: float
    baseline_value: float
    absolute_difference: float
    pct_difference: float | None
    baseline_metadata: dict[str, Any]
    decomposition: dict[str, Any]
    discount_analysis: dict[str, Any]
    anomaly_context: dict[str, Any]
    ranked_contributors: dict[str, list[dict[str, Any]]]
    evidence_records: list[dict[str, Any]]
    executed_sql_references: list[dict[str, Any]]
    retrieved_knowledge_sources: list[dict[str, Any]]
    data_limitations: list[str]
    duration_seconds: float
    evidence_validation_status: dict[str, Any]
    plan: dict[str, Any]
    chart_tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full investigation result to JSON-safe dict."""
        return asdict(self)
