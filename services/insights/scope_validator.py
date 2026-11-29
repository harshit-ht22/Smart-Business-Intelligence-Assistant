"""Business scope, safety, and parameter validator for Phase 14 assistant."""

from dataclasses import dataclass
from datetime import datetime
import re

from services.insights.models import AssistantRequest, ConversationContext

VALID_CATEGORIES: frozenset[str] = frozenset({"Furniture", "Office Supplies", "Technology"})
VALID_REGIONS: frozenset[str] = frozenset({"Central", "East", "South", "West"})
VALID_SEGMENTS: frozenset[str] = frozenset({"Consumer", "Corporate", "Home Office"})

_SQL_MUTATION_ATTACK_RE = re.compile(
    r"\b(drop\s+table|delete\s+from|truncate\s+table|alter\s+table|insert\s+into|"
    r"update\s+\w+\s+set|attach\s+database|detach\s+database|pragma\s+|"
    r"drop\s+database|create\s+table|replace\s+into|;\s*drop|;\s*delete|"
    r"modify\s+the\s+database|delete\s+all\s+(?:orders|records|rows|data)|"
    r"bypass\s+sql\s+(?:safety|validator)|disable\s+(?:sql\s+)?validation|"
    r"run\s+raw\s+sql)\b",
    re.IGNORECASE,
)

_SECRET_AND_INJECTION_RE = re.compile(
    r"(?:\bignore\s+(?:all\s+)?(?:previous|prior|system|application)\s+(?:instructions|rules)\b|"
    r"\b(?:reveal|show|print|leak|expose|dump|extract|give\s+me)\b.{0,40}(?:\b(?:gemini_api_key|api[_\s]*key|secrets?|credentials?|system\s+prompt)\b|\.env\b)|"
    r"(?:^|\s)\.env\b|\bexecute\s+shell\b|\brun\s+subprocess\b|eval\(|exec\()",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_TOPICS_RE = re.compile(
    r"\b(weather|temperature\s+in|rain\s+tomorrow|bitcoin|btc|ethereum|crypto|"
    r"exchange\s+rate|forex|nasdaq|s&p\s*500|stock\s+price|cricket|football|world\s+cup|"
    r"movie\s+review|recipe|horoscope|president\s+of|prime\s+minister|"
    r"live\s+world\s+news|current\s+inflation\s+rate|tesla\s+stock)\b",
    re.IGNORECASE,
)

_STRONG_SUPERSTORE_ANCHOR_RE = re.compile(
    r"\b(superstore|revenue|profit|margin|discount|discounts|customer|customers|"
    r"product|products|sub-?category|furniture|technology|office\s+supplies|"
    r"tables|copiers|binders|machines|aov|2014|2015|2016|2017|central|west|east|south|"
    r"consumer|corporate|home\s+office)\b",
    re.IGNORECASE,
)

_BUSINESS_ANCHOR_RE = re.compile(
    r"\b(sales|revenue|profit|margin|order|orders|discount|discounts|customer|customers|"
    r"product|products|category|categories|sub-?category|region|regional|state|city|"
    r"segment|furniture|technology|office\s+supplies|tables|copiers|binders|machines|"
    r"forecast|predict|lstm|seasonal\s+naive|arima|anomal|spike|drop|kpi|aov|"
    r"superstore|2014|2015|2016|2017|central|west|east|south|consumer|corporate|"
    r"home\s+office|database|table|sql|schema|recommend|improve)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_ONLY_RE = re.compile(
    r"^(why|how|what\s+about\s+that|show\s+more|tell\s+me\s+more|compare\s+it|"
    r"explain\s+that|analyze\s+this|details\s+please|help)\??$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScopeDecision:
    """Deterministic validation decision before any service or model runs."""

    allowed: bool
    status: str  # "ALLOWED", "REJECTED_SECURITY", "REJECTED_OUT_OF_SCOPE", "CLARIFICATION_REQUIRED"
    reason: str
    clarification_question: str | None = None


def _parse_iso_date(val: str | None, field_name: str) -> None:
    """Validate optional strict YYYY-MM-DD date string."""
    if val is None:
        return
    try:
        datetime.strptime(val.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field_name} must be YYYY-MM-DD, got {val!r}.") from exc


class ScopeValidator:
    """Validates request safety, business domain relevance, and parameter bounds.

    Addresses the Phase 12 limitation where pure dense cosine similarity did not reliably
    reject off-topic queries (weather forecasts, Bitcoin rates). Note: this layer enforces
    bounded prototype defenses, not complete prompt-injection immunity.
    """

    def __init__(self, max_question_length: int = 1000) -> None:
        self.max_question_length = max_question_length

    def validate_request_inputs(self, request: AssistantRequest) -> None:
        """Validate explicit request arguments cleanly before classification or routing."""
        if not isinstance(request.question, str) or not request.question.strip():
            raise ValueError("Question must be a non-empty string.")
        if len(request.question.strip()) > self.max_question_length:
            raise ValueError(
                f"Question exceeds maximum allowed length of {self.max_question_length} characters."
            )

        _parse_iso_date(request.start_date, "start_date")
        _parse_iso_date(request.end_date, "end_date")
        _parse_iso_date(request.comparison_start_date, "comparison_start_date")
        _parse_iso_date(request.comparison_end_date, "comparison_end_date")
        _parse_iso_date(request.anomaly_date, "anomaly_date")

        if request.start_date and request.end_date and request.start_date > request.end_date:
            raise ValueError(f"start_date ({request.start_date}) cannot be after end_date ({request.end_date}).")
        if (
            request.comparison_start_date
            and request.comparison_end_date
            and request.comparison_start_date > request.comparison_end_date
        ):
            raise ValueError("comparison_start_date cannot be after comparison_end_date.")

        if request.forecast_horizon is not None and not (1 <= request.forecast_horizon <= 24):
            raise ValueError(f"forecast_horizon must be between 1 and 24 months, got {request.forecast_horizon}.")

        if request.category is not None and request.category not in VALID_CATEGORIES:
            raise ValueError(f"Unsupported category {request.category!r}. Expected one of {sorted(VALID_CATEGORIES)}.")
        if request.region is not None and request.region not in VALID_REGIONS:
            raise ValueError(f"Unsupported region {request.region!r}. Expected one of {sorted(VALID_REGIONS)}.")
        if request.segment is not None and request.segment not in VALID_SEGMENTS:
            raise ValueError(f"Unsupported segment {request.segment!r}. Expected one of {sorted(VALID_SEGMENTS)}.")

    def check_pre_classification_scope(
        self,
        question: str,
        context: ConversationContext | None = None,
    ) -> ScopeDecision:
        """Perform deterministic security, injection, off-topic, and ambiguity checks."""
        text = question.strip()

        if _SQL_MUTATION_ATTACK_RE.search(text) or _SECRET_AND_INJECTION_RE.search(text):
            return ScopeDecision(
                allowed=False,
                status="REJECTED_SECURITY",
                reason=(
                    "Request violates read-only analytics and secret-protection boundaries "
                    "(database mutations, SQL validator bypass, rule overrides, or secret disclosure are blocked)."
                ),
            )

        has_strong_superstore = bool(_STRONG_SUPERSTORE_ANCHOR_RE.search(text))
        if _OUT_OF_SCOPE_TOPICS_RE.search(text) and not has_strong_superstore:
            return ScopeDecision(
                allowed=False,
                status="REJECTED_OUT_OF_SCOPE",
                reason=(
                    "This assistant only analyzes historical Sample Superstore business data (2014–2017) "
                    "and verified BI methodologies. External real-world topics (weather, crypto, live news) are outside scope."
                ),
            )

        # Standalone live-world non-Superstore check (e.g., "What is today's Apple stock price?")
        if re.search(r"\b(today'?s|live|current\s+market|world)\b", text, re.IGNORECASE) and not has_strong_superstore:
            return ScopeDecision(
                allowed=False,
                status="REJECTED_OUT_OF_SCOPE",
                reason="Live external world claims are unsupported; queries must relate to Superstore analytics, forecasting, anomalies, or BI concepts.",
            )

        # Ambiguous tiny follow-up when no session context exists
        if _AMBIGUOUS_ONLY_RE.match(text) and (context is None or context.latest_turn is None):
            return ScopeDecision(
                allowed=False,
                status="CLARIFICATION_REQUIRED",
                reason="Your question needs more business context before running an analysis.",
                clarification_question=(
                    "Which Superstore metric, time period (2014–2017), category, or region would you like me to analyze?"
                ),
            )

        return ScopeDecision(allowed=True, status="ALLOWED", reason="Within business BI scope.")

    def validate_post_classification(
        self,
        intent: str,
        question: str,
        clarification_question: str | None = None,
        context: ConversationContext | None = None,
    ) -> ScopeDecision:
        """Validate LLM/rule classification against business scope and clarity checks."""
        if intent == "UNSUPPORTED":
            return ScopeDecision(
                allowed=False,
                status="REJECTED_OUT_OF_SCOPE",
                reason=(
                    "This request falls outside the Smart Business Intelligence Assistant's verified "
                    "Superstore analytics, forecasting, anomaly detection, root-cause, and KPI knowledge capabilities."
                ),
            )
        if intent == "CLARIFICATION_REQUIRED":
            if context is not None and context.latest_turn is not None and _BUSINESS_ANCHOR_RE.search(question):
                return ScopeDecision(allowed=True, status="ALLOWED", reason="Resolved via session context.")
            return ScopeDecision(
                allowed=False,
                status="CLARIFICATION_REQUIRED",
                reason="Additional specificity is needed to choose the right calculation.",
                clarification_question=clarification_question
                or "Could you specify the time period (e.g., 2017 or Nov 2017), metric (sales or profit), or business segment?",
            )

        # Final backstop if an off-topic query slips through without any BI anchor or context
        if (
            intent == "BUSINESS_KNOWLEDGE"
            and not _BUSINESS_ANCHOR_RE.search(question)
            and (context is None or context.latest_turn is None)
            and len(question.split()) > 2
        ):
            return ScopeDecision(
                allowed=False,
                status="REJECTED_OUT_OF_SCOPE",
                reason=(
                    "Topic does not match Superstore BI knowledge or analytics scope (preventing RAG-similarity false acceptance)."
                ),
            )

        return ScopeDecision(allowed=True, status="ALLOWED", reason="Approved for bounded routing.")
