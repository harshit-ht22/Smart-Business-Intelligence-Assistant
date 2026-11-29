"""Structured data models and Pydantic schemas for Phase 14 AI Insight Assistant."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

SUPPORTED_INTENTS: tuple[str, ...] = (
    "DATABASE_QUERY",
    "BUSINESS_ANALYTICS",
    "SALES_FORECAST",
    "ANOMALY_DETECTION",
    "ROOT_CAUSE_INVESTIGATION",
    "BUSINESS_KNOWLEDGE",
    "BUSINESS_RECOMMENDATION",
    "MULTI_STEP_ANALYSIS",
    "CLARIFICATION_REQUIRED",
    "UNSUPPORTED",
)

RESPONSE_STATUSES: tuple[str, ...] = (
    "SUCCESS",
    "FALLBACK_SUCCESS",
    "CLARIFICATION_REQUIRED",
    "REJECTED_OUT_OF_SCOPE",
    "REJECTED_SECURITY",
    "INSUFFICIENT_DATA",
    "VALIDATION_FAILED_FALLBACK",
    "ERROR",
)

ALLOWED_SERVICE_CALLS: frozenset[str] = frozenset(
    {
        "text_to_sql.ask",
        "analytics.get_overview_kpis",
        "analytics.get_sales_trends",
        "analytics.get_category_performance",
        "analytics.get_regional_performance",
        "analytics.get_profitability_analysis",
        "analytics.get_product_performance",
        "analytics.get_customer_performance",
        "forecasting.forecast_horizon",
        "forecasting.get_evaluation_metrics",
        "anomaly.detect_anomalies",
        "anomaly.get_anomaly_details",
        "anomaly.get_anomaly_summary",
        "anomaly.get_model_metrics",
        "investigator.investigate",
        "rag.search_knowledge",
        "recommendations.generate",
    }
)


@dataclass
class ConversationTurn:
    """Single bounded turn stored inside a session ConversationContext."""

    question: str
    intent: str
    response_status: str
    start_date: str | None = None
    end_date: str | None = None
    category: str | None = None
    sub_category: str | None = None
    region: str | None = None
    segment: str | None = None
    metric: str | None = None
    dimension: str | None = None


@dataclass
class ConversationContext:
    """Explicit, bounded per-session follow-up state (isolated across sessions)."""

    session_id: str
    max_turns: int = 5
    turns: list[ConversationTurn] = field(default_factory=list)

    @property
    def latest_turn(self) -> ConversationTurn | None:
        """Return most recent conversation turn if present."""
        return self.turns[-1] if self.turns else None

    def record_turn(self, turn: ConversationTurn) -> None:
        """Append turn while keeping total stored history strictly bounded."""
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def to_dict(self) -> dict[str, Any]:
        """Serialize bounded conversation metadata safely."""
        return {
            "session_id": self.session_id,
            "turn_count": len(self.turns),
            "max_turns": self.max_turns,
            "latest_parameters": asdict(self.turns[-1]) if self.turns else None,
        }


@dataclass(frozen=True)
class ExecutionLimits:
    """Configurable guardrails bounding orchestration work per request."""

    max_service_calls: int = 5
    max_gemini_calls: int = 4
    max_sql_queries: int = 45
    max_seconds: float = 25.0
    max_context_chars: int = 8500
    max_output_tokens: int = 2500
    max_investigation_depth: int = 5
    max_validation_retries: int = 1


@dataclass(frozen=True)
class AssistantRequest:
    """Structured user request entering BusinessAssistantService.ask()."""

    question: str
    start_date: str | None = None
    end_date: str | None = None
    comparison_start_date: str | None = None
    comparison_end_date: str | None = None
    category: str | None = None
    sub_category: str | None = None
    region: str | None = None
    segment: str | None = None
    forecast_horizon: int | None = None
    forecast_model: str | None = None
    anomaly_model: str | None = None
    anomaly_date: str | None = None
    conversation_context: ConversationContext | None = None
    session_id: str | None = None
    limits: ExecutionLimits = field(default_factory=ExecutionLimits)
    use_gemini_generation: bool = True


class IntentExtractionSchema(BaseModel):
    """Structured JSON schema expected from Gemini intent & parameter classification."""

    intent: Literal[
        "DATABASE_QUERY",
        "BUSINESS_ANALYTICS",
        "SALES_FORECAST",
        "ANOMALY_DETECTION",
        "ROOT_CAUSE_INVESTIGATION",
        "BUSINESS_KNOWLEDGE",
        "BUSINESS_RECOMMENDATION",
        "MULTI_STEP_ANALYSIS",
        "CLARIFICATION_REQUIRED",
        "UNSUPPORTED",
    ]
    reason: str = Field(default="")
    clarification_question: str | None = Field(default=None)
    start_date: str | None = Field(default=None)
    end_date: str | None = Field(default=None)
    comparison_start_date: str | None = Field(default=None)
    comparison_end_date: str | None = Field(default=None)
    category: str | None = Field(default=None)
    sub_category: str | None = Field(default=None)
    region: str | None = Field(default=None)
    segment: str | None = Field(default=None)
    metric: str | None = Field(default=None)
    dimension: str | None = Field(default=None)
    forecast_horizon: int | None = Field(default=None)
    forecast_model: str | None = Field(default=None)
    anomaly_model: str | None = Field(default=None)
    anomaly_date: str | None = Field(default=None)
    investigation_type: str | None = Field(default=None)
    analytics_focus: str | None = Field(default=None)
    requires_rag: bool = Field(default=False)


class InsightClaimSchema(BaseModel):
    """Explicit quantitative claim bound to a verified evidence ID."""

    statement: str
    value: float | None = Field(default=None)
    unit: str | None = Field(default=None)
    evidence_id: str
    period: str | None = Field(default=None)


class GeneratedInsightSchema(BaseModel):
    """Structured narrative schema generated by Gemini and checked by ResponseValidator."""

    executive_summary: str
    detailed_explanation: str
    claims: list[InsightClaimSchema] = Field(default_factory=list)
    knowledge_citations: list[str] = Field(default_factory=list)
    recommendation_rationales: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class IntentClassification:
    """Validated intent + extracted business parameters ready for routing."""

    intent: str
    reason: str
    start_date: str | None = None
    end_date: str | None = None
    comparison_start_date: str | None = None
    comparison_end_date: str | None = None
    category: str | None = None
    sub_category: str | None = None
    region: str | None = None
    segment: str | None = None
    metric: str | None = None
    dimension: str | None = None
    forecast_horizon: int | None = None
    forecast_model: str | None = None
    anomaly_model: str | None = None
    anomaly_date: str | None = None
    investigation_type: str | None = None
    analytics_focus: str | None = None
    requires_rag: bool = False
    clarification_question: str | None = None
    classifier_mode: str = "deterministic"
    inherited_from_context: bool = False
    latency_ms: float = 0.0
    gemini_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification output cleanly."""
        return asdict(self)


@dataclass(frozen=True)
class EvidenceItem:
    """Single atomic, auditable evidence unit with a stable citation ID."""

    evidence_id: str
    section: Literal[
        "DATABASE_EVIDENCE",
        "MODEL_ESTIMATES",
        "RETRIEVED_KNOWLEDGE",
        "INVESTIGATION_EVIDENCE",
    ]
    label: str
    metric: str
    value: float | int | str | None
    unit: str | None = None
    period: str | None = None
    dimension: str | None = None
    group_id: str | None = None
    source: str = "sqlite"
    sql_reference: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence item to plain dictionary."""
        return asdict(self)


@dataclass
class EvidencePackage:
    """Aggregated multi-source evidence bundle separated strictly by provenance."""

    database_evidence: list[dict[str, Any]] = field(default_factory=list)
    model_estimates: list[dict[str, Any]] = field(default_factory=list)
    retrieved_knowledge: list[dict[str, Any]] = field(default_factory=list)
    investigation_evidence: list[dict[str, Any]] = field(default_factory=list)
    chart_data: dict[str, Any] = field(default_factory=dict)
    sql_references: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    ranked_contributors: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    model_predictions: dict[str, Any] = field(default_factory=dict)
    numeric_values_index: list[float] = field(default_factory=list)
    allowed_dates: set[str] = field(default_factory=set)
    evidence_by_id: dict[str, EvidenceItem] = field(default_factory=dict)
    document_ids: set[str] = field(default_factory=set)

    @property
    def all_evidence_ids(self) -> list[str]:
        """Return ordered list of all verified evidence IDs in the package."""
        return list(self.evidence_by_id.keys())

    def to_prompt_payload(self, max_chars: int = 8500) -> dict[str, Any]:
        """Produce compact, PII-free evidence dictionary within Gemini context budget."""
        payload = {
            "DATABASE_EVIDENCE": self.database_evidence[:25],
            "MODEL_ESTIMATES": self.model_estimates[:18],
            "RETRIEVED_KNOWLEDGE": self.retrieved_knowledge[:6],
            "INVESTIGATION_EVIDENCE": self.investigation_evidence[:20],
            "LIMITATIONS": self.limitations[:8],
        }
        import json

        serialized = json.dumps(payload, default=str)
        if len(serialized) <= max_chars:
            return payload

        # Trim lowest-priority verbose lists deterministically while keeping core totals intact
        payload["DATABASE_EVIDENCE"] = self.database_evidence[:12]
        payload["INVESTIGATION_EVIDENCE"] = self.investigation_evidence[:10]
        payload["MODEL_ESTIMATES"] = self.model_estimates[:10]
        payload["RETRIEVED_KNOWLEDGE"] = [
            {k: (v[:240] + "..." if k == "snippet" and isinstance(v, str) and len(v) > 240 else v) for k, v in item.items()}
            for item in self.retrieved_knowledge[:4]
        ]
        return payload


@dataclass(frozen=True)
class RecommendationItem:
    """Evidence-backed qualitative business action item without fabricated savings."""

    category: str
    action: str
    supporting_evidence_ids: list[str]
    rationale: str
    priority: Literal["High", "Medium", "Advisory"]
    expected_qualitative_benefit: str
    additional_information_needed: list[str]
    limitations: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation cleanly."""
        return asdict(self)


@dataclass
class AssistantResponse:
    """Unified, JSON-serializable Phase 14 response contract for CLI & Phase 15 UI."""

    request_id: str
    original_question: str
    detected_intent: str
    response_status: str
    executive_summary: str
    detailed_explanation: str
    verified_numerical_findings: list[dict[str, Any]]
    supporting_evidence_ids: list[str]
    retrieved_knowledge_citations: list[dict[str, Any]]
    model_predictions: dict[str, Any]
    ranked_business_contributors: dict[str, list[dict[str, Any]]]
    recommendations: list[dict[str, Any]]
    limitations: list[str]
    chart_ready_data: dict[str, Any]
    sql_references: list[dict[str, Any]]
    service_execution_metadata: dict[str, Any]
    gemini_generation_latency_ms: float
    total_response_latency_ms: float
    evidence_validation_status: dict[str, Any]
    fallback_used: bool = False
    clarification_question: str | None = None
    session_state: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return plain JSON-safe dictionary representation."""
        return asdict(self)
