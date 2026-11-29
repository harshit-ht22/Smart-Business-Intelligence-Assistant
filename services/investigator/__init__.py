"""Intelligent Root Cause Investigator backed by validated SQLite & RAG (Phase 13)."""

from services.investigator.baseline import (
    build_baseline_summary,
    count_calendar_days,
    count_same_weekday_calendar_days,
)
from services.investigator.contribution import (
    compare_ratio_metric_by_group,
    compute_additive_contributions,
    decompose_revenue_orders_aov,
    summarize_discount_profitability,
)
from services.investigator.drilldown import DrillDownService
from services.investigator.evaluation import (
    evaluate_investigator_benchmark,
    evaluate_scenario_hits,
)
from services.investigator.evidence import EvidenceValidator
from services.investigator.models import (
    ADDITIVE_METRICS,
    BASELINE_METHODS,
    INVESTIGATION_TYPES,
    RATIO_METRICS,
    SUPPORTED_METRICS,
    BaselinePeriodSummary,
    EvidenceRecord,
    InvestigationPlan,
    InvestigationRequest,
    InvestigationResult,
    RankedContributor,
)
from services.investigator.planner import (
    DEFAULT_DATASET_END,
    DEFAULT_DATASET_START,
    InvestigationPlanner,
)
from services.investigator.ranking import rank_dimension_contributors
from services.investigator.service import RootCauseInvestigatorService
from services.investigator.visualization import generate_investigation_charts

__all__ = [
    "ADDITIVE_METRICS",
    "BASELINE_METHODS",
    "BaselinePeriodSummary",
    "DEFAULT_DATASET_END",
    "DEFAULT_DATASET_START",
    "DrillDownService",
    "EvidenceRecord",
    "EvidenceValidator",
    "INVESTIGATION_TYPES",
    "InvestigationPlan",
    "InvestigationPlanner",
    "InvestigationRequest",
    "InvestigationResult",
    "RATIO_METRICS",
    "RankedContributor",
    "RootCauseInvestigatorService",
    "SUPPORTED_METRICS",
    "build_baseline_summary",
    "compare_ratio_metric_by_group",
    "compute_additive_contributions",
    "count_calendar_days",
    "count_same_weekday_calendar_days",
    "decompose_revenue_orders_aov",
    "evaluate_investigator_benchmark",
    "evaluate_scenario_hits",
    "generate_investigation_charts",
    "rank_dimension_contributors",
    "summarize_discount_profitability",
]
