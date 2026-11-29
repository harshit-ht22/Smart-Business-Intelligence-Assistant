"""Explicitly allowlisted, argument-validated service router for Phase 14."""

from dataclasses import dataclass, field
import time
from typing import Any

from rag import RAGService
from services.analytics.filters import AnalyticsFilters
from services.analytics.service import AnalyticsService
from services.anomaly_detection import AnomalyDetectionService
from services.forecasting import ForecastingService
from services.insights.models import (
    ALLOWED_SERVICE_CALLS,
    AssistantRequest,
    ExecutionLimits,
    IntentClassification,
)
from services.investigator import InvestigationRequest, RootCauseInvestigatorService
from services.text_to_sql.service import TextToSQLService


@dataclass
class RoutedServiceOutputs:
    """Structured container holding raw typed outputs from vetted services."""

    text_to_sql_result: Any | None = None
    analytics_outputs: dict[str, Any] = field(default_factory=dict)
    forecast_outputs: dict[str, Any] = field(default_factory=dict)
    anomaly_outputs: dict[str, Any] = field(default_factory=dict)
    investigation_result: Any | None = None
    rag_responses: list[dict[str, Any]] = field(default_factory=list)
    executed_calls: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    service_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    gemini_calls_used: int = 0
    sql_query_count: int = 0


class ServiceRouter:
    """Dispatches classified requests across existing BI services using a strict allowlist."""

    def __init__(
        self,
        text_to_sql: TextToSQLService | None = None,
        analytics: AnalyticsService | None = None,
        forecasting: ForecastingService | None = None,
        anomaly_detection: AnomalyDetectionService | None = None,
        investigator: RootCauseInvestigatorService | None = None,
        rag: RAGService | None = None,
    ) -> None:
        self.analytics = analytics or AnalyticsService()
        self.text_to_sql = text_to_sql
        self.forecasting = forecasting or ForecastingService(db=self.analytics.db_service)
        self.anomaly_detection = anomaly_detection or AnomalyDetectionService(
            db=self.analytics.db_service
        )
        self.investigator = investigator or RootCauseInvestigatorService(
            db_service=self.analytics.db_service,
            analytics_service=self.analytics,
            anomaly_service=self.anomaly_detection,
            rag_service=rag,
        )
        self.rag = rag

    def _record_call(
        self,
        call_name: str,
        executed_calls: list[str],
        limits: ExecutionLimits,
    ) -> None:
        """Enforce explicit callable allowlist and bounded service-call budget."""
        if call_name not in ALLOWED_SERVICE_CALLS:
            raise PermissionError(f"Service call {call_name!r} is not on the explicit allowlist.")
        if len(executed_calls) >= limits.max_service_calls:
            raise RuntimeError(
                f"Service execution budget exceeded (max_service_calls={limits.max_service_calls})."
            )
        executed_calls.append(call_name)

    @staticmethod
    def _build_filters(cls_out: IntentClassification) -> AnalyticsFilters:
        """Build validated AnalyticsFilters cleanly from IntentClassification."""
        return AnalyticsFilters(
            start_date=cls_out.start_date,
            end_date=cls_out.end_date,
            category=cls_out.category,
            sub_category=cls_out.sub_category,
            region=cls_out.region,
            segment=cls_out.segment,
        )

    def _ensure_rag_service(self) -> RAGService | None:
        """Lazily initialize & cache RAGService if not supplied."""
        if self.rag is None:
            try:
                self.rag = RAGService()
            except Exception:
                return None
        return self.rag

    def route_and_execute(
        self,
        request: AssistantRequest,
        cls_out: IntentClassification,
    ) -> RoutedServiceOutputs:
        """Execute bounded, vetted services matching the classified intent."""
        t0 = time.perf_counter()
        out = RoutedServiceOutputs()
        limits = request.limits
        intent = cls_out.intent
        filters = self._build_filters(cls_out)
        lower_q = request.question.lower()

        if intent == "DATABASE_QUERY":
            self._handle_database_query(request, cls_out, filters, limits, out)
        elif intent == "BUSINESS_ANALYTICS":
            self._handle_analytics(cls_out, filters, lower_q, limits, out)
        elif intent == "SALES_FORECAST":
            self._handle_forecast(cls_out, lower_q, limits, out)
        elif intent == "ANOMALY_DETECTION":
            self._handle_anomaly(cls_out, lower_q, limits, out)
        elif intent == "ROOT_CAUSE_INVESTIGATION":
            self._handle_investigation(request, cls_out, lower_q, limits, out)
        elif intent == "BUSINESS_KNOWLEDGE":
            self._handle_rag(request.question, category=None, out=out)
        elif intent == "BUSINESS_RECOMMENDATION":
            self._handle_recommendation_evidence(request, cls_out, filters, lower_q, limits, out)
        elif intent == "MULTI_STEP_ANALYSIS":
            self._handle_multistep(request, cls_out, filters, lower_q, limits, out)

        out.service_latency_ms = round(
            max(0.0, (time.perf_counter() - t0) * 1000.0 - out.retrieval_latency_ms),
            3,
        )
        return out

    def _handle_database_query(
        self,
        request: AssistantRequest,
        cls_out: IntentClassification,
        filters: AnalyticsFilters,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Run TextToSQLService with safe fallback to AnalyticsService KPIs when offline."""
        if (
            request.use_gemini_generation
            and self.text_to_sql is not None
            and out.gemini_calls_used < limits.max_gemini_calls
        ):
            self._record_call("text_to_sql.ask", out.executed_calls, limits)
            try:
                sql_res = self.text_to_sql.ask(request.question)
                out.text_to_sql_result = sql_res
                if sql_res.gemini_generation_time_ms > 0:
                    out.gemini_calls_used += 1
                if sql_res.is_success:
                    out.sql_query_count += 1
                    return
                out.errors.append(
                    f"Text-to-SQL returned {sql_res.status}; supplemented with deterministic analytics."
                )
            except Exception as exc:
                out.errors.append(f"Text-to-SQL fallback triggered: {exc}")

        # Deterministic verified SQL fallback when Gemini / TextToSQL is disabled or unavailable
        self._record_call("analytics.get_overview_kpis", out.executed_calls, limits)
        out.analytics_outputs["overview_kpis"] = self.analytics.get_overview_kpis(filters=filters)
        out.sql_query_count += 2
        if "category" in request.question.lower():
            self._record_call("analytics.get_category_performance", out.executed_calls, limits)
            out.analytics_outputs["category_performance"] = self.analytics.get_category_performance(filters=filters)
            out.sql_query_count += 4
        elif "region" in request.question.lower() or "state" in request.question.lower():
            self._record_call("analytics.get_regional_performance", out.executed_calls, limits)
            out.analytics_outputs["regional_performance"] = self.analytics.get_regional_performance(filters=filters)
            out.sql_query_count += 5

    def _handle_analytics(
        self,
        cls_out: IntentClassification,
        filters: AnalyticsFilters,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Run AnalyticsService overview + focused dimension breakdown."""
        self._record_call("analytics.get_overview_kpis", out.executed_calls, limits)
        out.analytics_outputs["overview_kpis"] = self.analytics.get_overview_kpis(filters=filters)
        out.sql_query_count += 2

        focus = cls_out.analytics_focus or "overview"
        if focus == "regional" or "region" in lower_q:
            self._record_call("analytics.get_regional_performance", out.executed_calls, limits)
            out.analytics_outputs["regional_performance"] = self.analytics.get_regional_performance(filters=filters)
            out.sql_query_count += 5
        elif focus == "category" or "category" in lower_q:
            self._record_call("analytics.get_category_performance", out.executed_calls, limits)
            out.analytics_outputs["category_performance"] = self.analytics.get_category_performance(filters=filters)
            out.sql_query_count += 4
        elif focus == "discount_profitability" or "discount" in lower_q:
            self._record_call("analytics.get_profitability_analysis", out.executed_calls, limits)
            out.analytics_outputs["profitability_analysis"] = self.analytics.get_profitability_analysis(filters=filters)
            out.sql_query_count += 3
        elif focus == "product" or "product" in lower_q:
            self._record_call("analytics.get_product_performance", out.executed_calls, limits)
            out.analytics_outputs["product_performance"] = self.analytics.get_product_performance(limit=10, filters=filters)
            out.sql_query_count += 6
        elif focus == "customer" or "customer" in lower_q or "segment" in lower_q:
            self._record_call("analytics.get_customer_performance", out.executed_calls, limits)
            out.analytics_outputs["customer_performance"] = self.analytics.get_customer_performance(limit=10, filters=filters)
            out.sql_query_count += 4
        elif focus == "trends" or "trend" in lower_q:
            self._record_call("analytics.get_sales_trends", out.executed_calls, limits)
            out.analytics_outputs["sales_trends"] = self.analytics.get_sales_trends(filters=filters)
            out.sql_query_count += 3
        else:
            self._record_call("analytics.get_category_performance", out.executed_calls, limits)
            out.analytics_outputs["category_performance"] = self.analytics.get_category_performance(filters=filters)
            self._record_call("analytics.get_regional_performance", out.executed_calls, limits)
            out.analytics_outputs["regional_performance"] = self.analytics.get_regional_performance(filters=filters)
            out.sql_query_count += 9

    def _handle_forecast(
        self,
        cls_out: IntentClassification,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Run ForecastingService predictions + historical 2017 comparison metrics."""
        horizon = max(1, min(int(cls_out.forecast_horizon or 3), 24))
        model_choice = cls_out.forecast_model

        self._record_call("forecasting.get_evaluation_metrics", out.executed_calls, limits)
        try:
            eval_metrics = self.forecasting.get_evaluation_metrics()
            rec_model, rationale = self.forecasting.get_recommended_model()
            out.forecast_outputs["evaluation_metrics"] = eval_metrics
            out.forecast_outputs["recommended_model"] = rec_model
            out.forecast_outputs["recommendation_rationale"] = rationale
        except Exception as exc:
            out.errors.append(f"Forecast evaluation metrics unavailable: {exc}")

        models_to_run = ["seasonal_naive", "lstm"] if model_choice == "compare" else [model_choice]
        forecasts: dict[str, Any] = {}
        for m in models_to_run:
            if len(out.executed_calls) >= limits.max_service_calls:
                break
            self._record_call("forecasting.forecast_horizon", out.executed_calls, limits)
            try:
                fc = self.forecasting.forecast_horizon(horizon=horizon, model_name=m)
                forecasts[fc.model_name] = fc
            except FileNotFoundError as exc:
                out.errors.append(f"Forecasting artifact missing ({m}): {exc}")
            except Exception as exc:
                out.errors.append(f"Forecast failed for model={m}: {exc}")

        out.forecast_outputs["forecasts"] = forecasts
        if cls_out.requires_rag or "why" in lower_q or "explain" in lower_q:
            self._handle_rag(
                "How do LSTM and Seasonal Naive compare on forecasting MAE and limitations?",
                category="forecasting",
                out=out,
            )

    def _handle_anomaly(
        self,
        cls_out: IntentClassification,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Run AnomalyDetectionService + comparative metrics safely."""
        model_choice = None if cls_out.anomaly_model == "compare" else cls_out.anomaly_model
        s_date, e_date = cls_out.start_date, cls_out.end_date
        if cls_out.anomaly_date:
            s_date = e_date = cls_out.anomaly_date

        self._record_call("anomaly.get_model_metrics", out.executed_calls, limits)
        try:
            out.anomaly_outputs["model_metrics"] = self.anomaly_detection.get_model_metrics()
            rec_anom, anom_rat = self.anomaly_detection.get_recommended_model()
            out.anomaly_outputs["recommended_model"] = rec_anom
            out.anomaly_outputs["recommendation_rationale"] = anom_rat
        except Exception as exc:
            out.errors.append(f"Anomaly model metrics unavailable: {exc}")

        self._record_call("anomaly.get_anomaly_summary", out.executed_calls, limits)
        try:
            out.anomaly_outputs["summary"] = self.anomaly_detection.get_anomaly_summary(
                model_name=model_choice, start_date=s_date, end_date=e_date
            )
            self._record_call("anomaly.get_anomaly_details", out.executed_calls, limits)
            out.anomaly_outputs["candidates"] = self.anomaly_detection.get_anomaly_details(
                model_name=model_choice, start_date=s_date, end_date=e_date, top_n=10
            )
            if cls_out.anomaly_model == "compare" and len(out.executed_calls) < limits.max_service_calls:
                self._record_call("anomaly.get_anomaly_summary", out.executed_calls, limits)
                out.anomaly_outputs["baseline_comparison_summary"] = (
                    self.anomaly_detection.get_anomaly_summary(
                        model_name="robust_rolling_zscore", start_date=s_date, end_date=e_date
                    )
                )
        except FileNotFoundError as exc:
            out.errors.append(f"Anomaly detection artifact missing: {exc}")
        except Exception as exc:
            out.errors.append(f"Anomaly detection failed: {exc}")

        if cls_out.requires_rag or "explain" in lower_q:
            self._handle_rag(
                "How should 1D-CNN autoencoder anomaly candidates and drop detection limits be interpreted?",
                category="anomaly_detection",
                out=out,
            )

    def _handle_investigation(
        self,
        request: AssistantRequest,
        cls_out: IntentClassification,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Invoke Phase 13 RootCauseInvestigatorService with validated parameters."""
        inv_type = cls_out.investigation_type or "revenue_growth"
        target_metric = cls_out.metric if cls_out.metric in ("sales", "profit", "quantity") else "sales"
        if inv_type in ("low_profit_margin", "loss_making_products", "excessive_discounts", "category_underperformance", "regional_underperformance") and "revenue" not in lower_q and "sales" not in lower_q:
            target_metric = "profit"

        baseline_method = None
        if cls_out.comparison_start_date and cls_out.comparison_end_date:
            baseline_method = "explicit"

        inv_req = InvestigationRequest(
            investigation_type=inv_type,
            target_metric=target_metric,
            target_start_date=cls_out.start_date,
            target_end_date=cls_out.end_date,
            comparison_start_date=cls_out.comparison_start_date,
            comparison_end_date=cls_out.comparison_end_date,
            baseline_method=baseline_method,
            category=cls_out.category,
            sub_category=cls_out.sub_category,
            region=cls_out.region,
            segment=cls_out.segment,
            anomaly_date=cls_out.anomaly_date,
            anomaly_model=cls_out.anomaly_model,
            max_factors=limits.max_investigation_depth,
            max_queries=limits.max_sql_queries,
            max_seconds=min(limits.max_seconds, 15.0),
        )
        self._record_call("investigator.investigate", out.executed_calls, limits)
        try:
            inv_res = self.investigator.investigate(inv_req)
            out.investigation_result = inv_res
            out.sql_query_count += len(inv_res.executed_sql_references)
        except Exception as exc:
            out.errors.append(f"Root-cause investigation failed: {exc}")

    def _handle_rag(
        self,
        query: str,
        category: str | None,
        out: RoutedServiceOutputs,
    ) -> None:
        """Retrieve relevant knowledge chunks from ChromaDB within bounds."""
        rag_svc = self._ensure_rag_service()
        if rag_svc is None:
            out.errors.append("RAG knowledge index is unavailable; proceeding with quantitative evidence only.")
            return
        t0 = time.perf_counter()
        try:
            health = rag_svc.check_index_health()
            if not health.get("healthy"):
                out.errors.append("RAG vector store is empty or missing; run scripts/build_knowledge_base.py.")
                return
            resp = rag_svc.search_knowledge(
                query=query,
                top_k=4,
                category=category,
                deduplicate_by_document=True,
            )
            out.executed_calls.append("rag.search_knowledge")
            if resp.has_sufficient_context:
                for hit in resp.results:
                    out.rag_responses.append(hit.to_dict())
            else:
                out.errors.append("No relevant documents passed RAG similarity threshold.")
        except Exception as exc:
            out.errors.append(f"RAG retrieval failed: {exc}")
        finally:
            out.retrieval_latency_ms += round((time.perf_counter() - t0) * 1000.0, 3)

    def _handle_recommendation_evidence(
        self,
        request: AssistantRequest,
        cls_out: IntentClassification,
        filters: AnalyticsFilters,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Gather verified diagnostics + RAG guidance before recommendation synthesis."""
        inv_type = "category_underperformance" if cls_out.category else (
            "regional_underperformance" if cls_out.region else (
                "excessive_discounts" if "discount" in lower_q else "low_profit_margin"
            )
        )
        cls_copy = IntentClassification(
            **{
                **cls_out.to_dict(),
                "investigation_type": inv_type,
                "metric": "profit" if cls_out.metric != "sales" else "profit",
            }
        )
        self._handle_investigation(request, cls_copy, lower_q, limits, out)
        if len(out.executed_calls) < limits.max_service_calls:
            self._record_call("analytics.get_profitability_analysis", out.executed_calls, limits)
            out.analytics_outputs["profitability_analysis"] = (
                self.analytics.get_profitability_analysis(filters=filters)
            )
            out.sql_query_count += 3
        self._handle_rag(request.question, category=None, out=out)

    def _handle_multistep(
        self,
        request: AssistantRequest,
        cls_out: IntentClassification,
        filters: AnalyticsFilters,
        lower_q: str,
        limits: ExecutionLimits,
        out: RoutedServiceOutputs,
    ) -> None:
        """Execute bounded multi-service analysis respecting max_service_calls."""
        self._record_call("analytics.get_overview_kpis", out.executed_calls, limits)
        out.analytics_outputs["overview_kpis"] = self.analytics.get_overview_kpis(filters=filters)
        out.sql_query_count += 2

        if ("forecast" in lower_q or "predict" in lower_q) and len(out.executed_calls) + 2 <= limits.max_service_calls:
            self._handle_forecast(cls_out, lower_q, limits, out)
        if ("anomal" in lower_q or "unusual" in lower_q or "spike" in lower_q) and len(out.executed_calls) + 2 <= limits.max_service_calls:
            self._handle_anomaly(cls_out, lower_q, limits, out)
        if ("why" in lower_q or "profit" in lower_q or "discount" in lower_q or "recommend" in lower_q) and len(out.executed_calls) < limits.max_service_calls:
            self._handle_investigation(request, cls_out, lower_q, limits, out)
        self._handle_rag(request.question, category=None, out=out)
