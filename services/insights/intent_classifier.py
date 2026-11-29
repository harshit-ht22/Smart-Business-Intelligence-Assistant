"""Structured intent classifier with deterministic fallback & bounded follow-up resolution."""

import json
import re
import time
from typing import Any

from pydantic import ValidationError

from services.gemini_client import GeminiClient, GeminiClientError, sanitize_error_message
from services.insights.models import (
    AssistantRequest,
    ConversationContext,
    IntentClassification,
    IntentExtractionSchema,
)
from services.insights.prompts import INTENT_CLASSIFICATION_SYSTEM_INSTRUCTION, build_intent_prompt
from services.insights.scope_validator import VALID_CATEGORIES, VALID_REGIONS, VALID_SEGMENTS

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_YEAR_RE = re.compile(r"\b(2014|2015|2016|2017)\b")

_MONTH_MAP: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(_MONTH_MAP.keys()) + r")\s+(\d{1,2}),?\s+(20\d{2})\b|\b("
    + "|".join(_MONTH_MAP.keys()) + r")\s+(20\d{2})\b",
    re.IGNORECASE,
)

_FOLLOWUP_TRIGGER_RE = re.compile(
    r"\b(what\s+about|how\s+about|compare\s+it|compare\s+with|and\s+for|same\s+for|now\s+show)\b",
    re.IGNORECASE,
)


def _month_end_day(year: int, month: int) -> int:
    """Return calendar end day for a month cleanly."""
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    return 29 if is_leap else 28


def _extract_dates_deterministically(text: str) -> tuple[str | None, str | None, str | None]:
    """Extract ISO dates, Month DD YYYY, Month YYYY, or single/pair YYYY bounds cleanly."""
    iso_matches = _ISO_DATE_RE.findall(text)
    if iso_matches:
        if len(iso_matches) == 1:
            return iso_matches[0], iso_matches[0], iso_matches[0]
        return iso_matches[0], iso_matches[-1], iso_matches[0]

    for m in _MONTH_YEAR_RE.finditer(text):
        if m.group(1) and m.group(2) and m.group(3):
            mon = _MONTH_MAP[m.group(1).lower()]
            day = int(m.group(2))
            yr = int(m.group(3))
            d_str = f"{yr:04d}-{mon:02d}-{day:02d}"
            return d_str, d_str, d_str
        if m.group(4) and m.group(5):
            mon = _MONTH_MAP[m.group(4).lower()]
            yr = int(m.group(5))
            end_d = _month_end_day(yr, mon)
            return f"{yr:04d}-{mon:02d}-01", f"{yr:04d}-{mon:02d}-{end_d:02d}", None

    years = sorted(set(_YEAR_RE.findall(text)), reverse=True)
    if years:
        y = years[0]
        end_d = "2017-12-30" if y == "2017" else f"{y}-12-31"
        return f"{y}-01-01", end_d, None

    return None, None, None


def _extract_filters_deterministically(text: str) -> dict[str, str | None]:
    """Extract canonical Category/Region/Segment only when a single value is specified."""
    lower = text.lower()
    cats = [c for c in VALID_CATEGORIES if c.lower() in lower]
    regs = [r for r in VALID_REGIONS if re.search(rf"\b{re.escape(r.lower())}\b", lower)]
    segs = [s for s in VALID_SEGMENTS if s.lower() in lower]
    return {
        "category": cats[0] if len(cats) == 1 else None,
        "region": regs[0] if len(regs) == 1 else None,
        "segment": segs[0] if len(segs) == 1 else None,
    }


class IntentClassifier:
    """Classifies natural-language business questions using Gemini JSON or deterministic rules."""

    def __init__(self, gemini_client: GeminiClient | None = None) -> None:
        self.gemini_client = gemini_client

    def classify(
        self,
        request: AssistantRequest,
        allow_gemini: bool = True,
    ) -> IntentClassification:
        """Classify intent and extract vetted parameters without dynamic tool execution."""
        t0 = time.perf_counter()
        text = request.question.strip()
        context = request.conversation_context

        # Try deterministic fast-path first OR structured Gemini classification when enabled
        det = self._classify_deterministic(request)

        # Follow-up inheritance check before calling Gemini (or to enrich context)
        use_gemini = bool(
            allow_gemini
            and self.gemini_client is not None
            and request.use_gemini_generation
        )

        # For crisp unambiguous queries, still support Gemini classification when requested explicitly
        # via use_gemini_for_classification, or call Gemini when deterministic isn't high-certainty.
        # To respect Gemini RPM budgets during benchmarks & multi-step questions, we only call Gemini
        # on classification when deterministic marks uncertainty OR caller leaves allow_gemini=True and query is nuanced.
        gemini_calls = 0
        if use_gemini and det.classifier_mode == "deterministic_fallback_needed":
            try:
                parsed, calls = self._classify_with_gemini(text, context)
                gemini_calls += calls
                merged = self._merge_with_request_and_context(parsed, request, mode="gemini")
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return IntentClassification(
                    **{**merged.to_dict(), "latency_ms": latency_ms, "gemini_calls": gemini_calls}
                )
            except Exception:
                # Fall back deterministically when Gemini fails, times out, or returns invalid JSON
                pass

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return IntentClassification(
            **{**det.to_dict(), "latency_ms": latency_ms, "gemini_calls": gemini_calls}
        )

    def _classify_with_gemini(
        self,
        question: str,
        context: ConversationContext | None,
    ) -> tuple[IntentClassification, int]:
        """Request structured IntentExtractionSchema JSON from GeminiClient."""
        assert self.gemini_client is not None
        prompt = build_intent_prompt(question, context)
        raw_text = self.gemini_client.generate_text(
            prompt=prompt,
            system_instruction=INTENT_CLASSIFICATION_SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=IntentExtractionSchema,
        )
        cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
        try:
            payload = json.loads(cleaned)
            parsed = IntentExtractionSchema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid intent JSON from Gemini: {sanitize_error_message(str(exc))}") from exc

        return (
            IntentClassification(
                intent=parsed.intent,
                reason=parsed.reason or "Classified by Gemini structured intent schema.",
                start_date=parsed.start_date,
                end_date=parsed.end_date,
                comparison_start_date=parsed.comparison_start_date,
                comparison_end_date=parsed.comparison_end_date,
                category=parsed.category if parsed.category in VALID_CATEGORIES else None,
                sub_category=parsed.sub_category,
                region=parsed.region if parsed.region in VALID_REGIONS else None,
                segment=parsed.segment if parsed.segment in VALID_SEGMENTS else None,
                metric=parsed.metric,
                dimension=parsed.dimension,
                forecast_horizon=parsed.forecast_horizon,
                forecast_model=parsed.forecast_model,
                anomaly_model=parsed.anomaly_model,
                anomaly_date=parsed.anomaly_date,
                investigation_type=parsed.investigation_type,
                analytics_focus=parsed.analytics_focus,
                requires_rag=parsed.requires_rag,
                clarification_question=parsed.clarification_question,
                classifier_mode="gemini",
            ),
            1,
        )

    def _classify_deterministic(self, request: AssistantRequest) -> IntentClassification:
        """Deterministic rule-based intent classifier + parameter extractor."""
        text = request.question.strip()
        lower = text.lower()
        context = request.conversation_context

        s_date, e_date, single_day = _extract_dates_deterministically(text)
        ext_filters = _extract_filters_deterministically(text)

        horizon = request.forecast_horizon
        m_horizon = re.search(r"\b(next\s+)?(\d+|one|two|three|six|twelve)\s+months?\b", lower)
        word_to_num = {"one": 1, "two": 2, "three": 3, "six": 6, "twelve": 12}
        if horizon is None and m_horizon:
            token = m_horizon.group(2).lower()
            horizon = int(token) if token.isdigit() else word_to_num.get(token, 3)

        f_model = request.forecast_model
        if f_model is None:
            if "lstm" in lower and ("seasonal" in lower or "vs" in lower or "compare" in lower):
                f_model = "compare"
            elif "lstm" in lower:
                f_model = "lstm"
            elif "seasonal" in lower:
                f_model = "seasonal_naive"

        a_model = request.anomaly_model
        if a_model is None:
            if "cnn" in lower and ("z-score" in lower or "zscore" in lower or "compare" in lower or "baseline" in lower):
                a_model = "compare"
            elif "cnn" in lower:
                a_model = "cnn_autoencoder"
            elif "robust" in lower:
                a_model = "robust_rolling_zscore"

        metric = "profit" if ("profit" in lower or "margin" in lower) else "sales"
        if "discount" in lower and "margin" not in lower and "profit" not in lower:
            metric = "avg_discount"

        is_multi = (
            ("and" in lower or "," in lower or "with recommendations" in lower)
            and sum(
                [
                    any(k in lower for k in ("forecast", "predict", "next three", "next 3", "next month")),
                    any(k in lower for k in ("anomal", "unusual")) or ("spike" in lower and not lower.startswith("why ")),
                    any(k in lower for k in ("why ", "root cause", "investigate")),
                    any(k in lower for k in ("recommend", "improve", "action")),
                    any(k in lower for k in ("revenue performance", "kpi", "regional profitability", "category performance")),
                ]
            )
            >= 2
        )

        # Follow-up inheritance if user references previous context cleanly
        if context is not None and context.latest_turn is not None and (
            _FOLLOWUP_TRIGGER_RE.search(lower)
            or (len(text.split()) <= 7 and not any(w in lower for w in ("what is", "forecast", "anomal")))
        ):
            prev = context.latest_turn
            if "profit" in lower or "margin" in lower:
                metric = "profit"
            elif "sales" in lower or "revenue" in lower:
                metric = "sales"
            elif prev.metric:
                metric = prev.metric

            comp_start, comp_end = request.comparison_start_date, request.comparison_end_date
            target_start = request.start_date or s_date or prev.start_date
            target_end = request.end_date or e_date or prev.end_date
            if "compare" in lower and s_date and e_date and prev.start_date and prev.end_date:
                # e.g., prev: 2017 sales; user: "Compare it with 2016"
                comp_start, comp_end = s_date, e_date
                target_start, target_end = prev.start_date, prev.end_date
                intent = "ROOT_CAUSE_INVESTIGATION"
                inv_type = "revenue_growth" if metric == "sales" else "low_profit_margin"
            else:
                intent = prev.intent if prev.intent in ("BUSINESS_ANALYTICS", "DATABASE_QUERY", "ROOT_CAUSE_INVESTIGATION") else "BUSINESS_ANALYTICS"
                inv_type = None

            return IntentClassification(
                intent=intent,
                reason="Resolved follow-up query from bounded session conversation context.",
                start_date=target_start,
                end_date=target_end,
                comparison_start_date=comp_start,
                comparison_end_date=comp_end,
                category=request.category or ext_filters["category"] or prev.category,
                sub_category=request.sub_category or prev.sub_category,
                region=request.region or ext_filters["region"] or prev.region,
                segment=request.segment or ext_filters["segment"] or prev.segment,
                metric=metric,
                dimension=prev.dimension,
                investigation_type=inv_type,
                classifier_mode="deterministic_followup",
                inherited_from_context=True,
            )

        # Route priority order (most specific analytical intent first)
        if is_multi:
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="MULTI_STEP_ANALYSIS",
                    reason="Multi-step query spanning multiple BI services.",
                    start_date=s_date,
                    end_date=e_date,
                    metric=metric,
                    forecast_horizon=horizon or 3,
                    forecast_model=f_model,
                    anomaly_model=a_model,
                    anomaly_date=single_day,
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if any(k in lower for k in ("recommend", "how can", "how should", "improve", "suggestions", "action plan", "reduce loss")):
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="BUSINESS_RECOMMENDATION",
                    reason="User requests evidence-backed business recommendations.",
                    start_date=s_date,
                    end_date=e_date,
                    metric=metric,
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if (
            any(k in lower for k in ("why ", "why did", "root cause", "driver", "contributors", "contributed", "underperform", "decline", "growth explanation"))
            or ("loss-making" in lower and "rankings" not in lower)
            or ("loss making" in lower and "rankings" not in lower)
        ):
            inv_type = "revenue_growth"
            if single_day or "anomaly" in lower or "spike" in lower:
                inv_type = "historical_anomaly" if single_day else "sales_spike"
            elif "discount" in lower:
                inv_type = "excessive_discounts"
            elif "loss" in lower and "product" in lower:
                inv_type = "loss_making_products"
            elif ext_filters["category"] or "category" in lower or "sub-category" in lower or "subcategory" in lower:
                inv_type = "category_underperformance"
            elif ext_filters["region"] or "region" in lower:
                inv_type = "regional_underperformance"
            elif "margin" in lower or ("profit" in lower and ("low" in lower or "drop" in lower or "decline" in lower)):
                inv_type = "low_profit_margin"
            elif "drop" in lower or "decline" in lower:
                inv_type = "revenue_decline"

            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="ROOT_CAUSE_INVESTIGATION",
                    reason=f"Root cause / driver inquiry mapped to workflow {inv_type!r}.",
                    start_date=s_date,
                    end_date=e_date,
                    anomaly_date=request.anomaly_date or single_day,
                    metric=metric,
                    investigation_type=inv_type,
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if any(k in lower for k in ("forecast", "predict", "future sales", "next month", "next three months", "next 3 months", "lstm", "seasonal naive")):
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="SALES_FORECAST",
                    reason="Forecasting or model-comparison request.",
                    forecast_horizon=horizon or 3,
                    forecast_model=f_model,
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if any(k in lower for k in ("anomal", "unusual", "outlier", "cnn autoencoder", "z-score", "zscore")):
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="ANOMALY_DETECTION",
                    reason="Anomaly detection / historical irregularity inspection request.",
                    start_date=s_date,
                    end_date=e_date,
                    anomaly_date=request.anomaly_date or single_day,
                    anomaly_model=a_model,
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if re.match(r"^(what\s+is|define|explain\s+(?:the\s+)?(?:meaning|formula|concept)|how\s+is\s+.+\s+calculated)", lower) and not any(
            k in lower for k in ("our total", "our overall", "total profit", "total revenue", "in 2014", "in 2015", "in 2016", "in 2017", "top ", "highest", "lowest", "2017", "2016")
        ):
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="BUSINESS_KNOWLEDGE",
                    reason="KPI definition or analytical methodology knowledge question.",
                    requires_rag=True,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if any(
            k in lower
            for k in (
                "compare", "profitability", "profitable", "most profitable", "least profitable",
                "performance", "kpi", "kpis", "overview", "summarize", "summary", "regional",
                "discount band", "discount tier", "loss-making", "highest-performing", "highest performing",
                "trend", "monthly trend", "yearly trend", "breakdown", "by region", "by category",
            )
        ):
            focus = "overview"
            if "region" in lower:
                focus = "regional"
            elif "category" in lower or "sub-category" in lower or "subcategory" in lower:
                focus = "category"
            elif "discount" in lower:
                focus = "discount_profitability"
            elif "product" in lower:
                focus = "product"
            elif "customer" in lower or "segment" in lower:
                focus = "customer"
            elif "trend" in lower:
                focus = "trends"
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="BUSINESS_ANALYTICS",
                    reason=f"Structured BI comparison mapped to focus={focus!r}.",
                    start_date=s_date,
                    end_date=e_date,
                    metric=metric,
                    analytics_focus=focus,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        if any(
            k in lower
            for k in ("total revenue", "total sales", "total profit", "profit margin", "how many", "count of", "top ", "average order value", "which state", "which product", "show sales")
        ):
            return self._merge_with_request_and_context(
                IntentClassification(
                    intent="DATABASE_QUERY",
                    reason="Direct factual Superstore SQL query.",
                    start_date=s_date,
                    end_date=e_date,
                    metric=metric,
                    classifier_mode="deterministic",
                ),
                request,
                mode="deterministic",
            )

        # Fallback: mark ambiguous/nuanced so Gemini structured classifier can resolve when live
        return self._merge_with_request_and_context(
            IntentClassification(
                intent="BUSINESS_KNOWLEDGE" if "how" in lower or "what" in lower else "CLARIFICATION_REQUIRED",
                reason="Nuanced query benefited from structured Gemini intent classification.",
                start_date=s_date,
                end_date=e_date,
                classifier_mode="deterministic_fallback_needed",
            ),
            request,
            mode="deterministic_fallback_needed",
        )

    @staticmethod
    def _merge_with_request_and_context(
        cls_out: IntentClassification,
        request: AssistantRequest,
        mode: str,
    ) -> IntentClassification:
        """Overlay explicit API arguments safely on top of extracted intent parameters."""
        ext = _extract_filters_deterministically(request.question)
        data: dict[str, Any] = cls_out.to_dict()
        data["start_date"] = request.start_date or cls_out.start_date
        data["end_date"] = request.end_date or cls_out.end_date
        data["comparison_start_date"] = request.comparison_start_date or cls_out.comparison_start_date
        data["comparison_end_date"] = request.comparison_end_date or cls_out.comparison_end_date
        data["category"] = request.category or cls_out.category or ext["category"]
        data["sub_category"] = request.sub_category or cls_out.sub_category
        data["region"] = request.region or cls_out.region or ext["region"]
        data["segment"] = request.segment or cls_out.segment or ext["segment"]
        data["forecast_horizon"] = request.forecast_horizon or cls_out.forecast_horizon
        data["forecast_model"] = request.forecast_model or cls_out.forecast_model
        data["anomaly_model"] = request.anomaly_model or cls_out.anomaly_model
        data["anomaly_date"] = request.anomaly_date or cls_out.anomaly_date
        data["classifier_mode"] = mode
        return IntentClassification(**data)
