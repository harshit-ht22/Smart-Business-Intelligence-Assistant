"""Unified BusinessAssistantService facade for CLI, scripts, & Streamlit UI (Phase 14)."""

from typing import Any
import uuid

from config.settings import load_settings
from database.db_service import DatabaseService
from rag import RAGService
from services.analytics.service import AnalyticsService
from services.anomaly_detection import AnomalyDetectionService
from services.forecasting import ForecastingService
from services.gemini_client import GeminiClient, GeminiClientError
from services.insights.evidence_builder import EvidenceBuilder
from services.insights.fallback import DeterministicFallbackBuilder
from services.insights.generator import InsightGenerator
from services.insights.intent_classifier import IntentClassifier
from services.insights.models import (
    SUPPORTED_INTENTS,
    AssistantRequest,
    AssistantResponse,
    ConversationContext,
    ExecutionLimits,
    IntentClassification,
)
from services.insights.orchestrator import BusinessAssistantOrchestrator
from services.insights.recommendations import RecommendationEngine
from services.insights.response_validator import ResponseValidator
from services.insights.router import ServiceRouter
from services.insights.scope_validator import VALID_CATEGORIES, VALID_REGIONS, VALID_SEGMENTS, ScopeValidator
from services.investigator import RootCauseInvestigatorService
from services.text_to_sql.service import TextToSQLService


class BusinessAssistantService:
    """Single entry point combining Text-to-SQL, Analytics, Forecasting, Anomaly, Investigator, RAG, & Gemini."""

    def __init__(
        self,
        gemini_client: GeminiClient | None = None,
        db_service: DatabaseService | None = None,
        analytics_service: AnalyticsService | None = None,
        forecasting_service: ForecastingService | None = None,
        anomaly_service: AnomalyDetectionService | None = None,
        investigator_service: RootCauseInvestigatorService | None = None,
        rag_service: RAGService | None = None,
        text_to_sql_service: TextToSQLService | None = None,
        auto_init_gemini: bool = True,
    ) -> None:
        """Initialize and reuse underlying model/DB/vector-store singletons cleanly."""
        self.db_service = db_service or DatabaseService()
        self.analytics = analytics_service or AnalyticsService(self.db_service)
        self.forecasting = forecasting_service or ForecastingService(db=self.db_service)
        self.anomaly_detection = anomaly_service or AnomalyDetectionService(db=self.db_service)

        if rag_service is not None:
            self.rag: RAGService | None = rag_service
        else:
            try:
                self.rag = RAGService()
            except Exception:
                self.rag = None

        self.investigator = investigator_service or RootCauseInvestigatorService(
            db_service=self.db_service,
            analytics_service=self.analytics,
            anomaly_service=self.anomaly_detection,
            rag_service=self.rag,
        )

        self.gemini_client: GeminiClient | None = gemini_client
        if self.gemini_client is None and auto_init_gemini:
            try:
                cfg = load_settings()
                if cfg.has_gemini_api_key():
                    self.gemini_client = GeminiClient(app_settings=cfg)
            except GeminiClientError:
                self.gemini_client = None

        self.text_to_sql: TextToSQLService | None = text_to_sql_service
        if self.text_to_sql is None and self.gemini_client is not None:
            self.text_to_sql = TextToSQLService(
                gemini_client=self.gemini_client,
                db_service=self.db_service,
            )

        self.scope_validator = ScopeValidator()
        self.intent_classifier = IntentClassifier(gemini_client=self.gemini_client)
        self.router = ServiceRouter(
            text_to_sql=self.text_to_sql,
            analytics=self.analytics,
            forecasting=self.forecasting,
            anomaly_detection=self.anomaly_detection,
            investigator=self.investigator,
            rag=self.rag,
        )
        self.evidence_builder = EvidenceBuilder()
        self.recommendation_engine = RecommendationEngine()
        self.insight_generator = InsightGenerator(gemini_client=self.gemini_client)
        self.response_validator = ResponseValidator()
        self.fallback_builder = DeterministicFallbackBuilder()

        self.orchestrator = BusinessAssistantOrchestrator(
            scope_validator=self.scope_validator,
            intent_classifier=self.intent_classifier,
            router=self.router,
            evidence_builder=self.evidence_builder,
            recommendation_engine=self.recommendation_engine,
            insight_generator=self.insight_generator,
            response_validator=self.response_validator,
            fallback_builder=self.fallback_builder,
        )
        self._sessions: dict[str, ConversationContext] = {}

    def create_session(self, session_id: str | None = None, max_turns: int = 5) -> ConversationContext:
        """Create and register an isolated bounded session context."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        ctx = ConversationContext(session_id=sid, max_turns=max_turns)
        self._sessions[sid] = ctx
        return ctx

    def get_session(self, session_id: str) -> ConversationContext | None:
        """Look up an existing session context without cross-session leakage."""
        return self._sessions.get(session_id)

    def ask(
        self,
        question: str,
        context: ConversationContext | None = None,
        session_id: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        comparison_start_date: str | None = None,
        comparison_end_date: str | None = None,
        category: str | None = None,
        sub_category: str | None = None,
        region: str | None = None,
        segment: str | None = None,
        forecast_horizon: int | None = None,
        forecast_model: str | None = None,
        anomaly_model: str | None = None,
        anomaly_date: str | None = None,
        use_gemini: bool = True,
        limits: ExecutionLimits | None = None,
    ) -> AssistantResponse:
        """Answer a natural-language business question end-to-end with evidence validation."""
        resolved_ctx = context
        if resolved_ctx is None and session_id is not None:
            resolved_ctx = self._sessions.get(session_id) or self.create_session(session_id)

        req = AssistantRequest(
            question=question,
            start_date=start_date,
            end_date=end_date,
            comparison_start_date=comparison_start_date,
            comparison_end_date=comparison_end_date,
            category=category,
            sub_category=sub_category,
            region=region,
            segment=segment,
            forecast_horizon=forecast_horizon,
            forecast_model=forecast_model,
            anomaly_model=anomaly_model,
            anomaly_date=anomaly_date,
            conversation_context=resolved_ctx,
            session_id=session_id,
            limits=limits or ExecutionLimits(),
            use_gemini_generation=use_gemini,
        )
        return self.orchestrator.handle(req)

    def classify_intent(
        self,
        question: str,
        context: ConversationContext | None = None,
        use_gemini: bool = False,
    ) -> IntentClassification:
        """Inspect classified intent and extracted parameters without running downstream services."""
        req = AssistantRequest(
            question=question,
            conversation_context=context,
            use_gemini_generation=use_gemini,
        )
        return self.intent_classifier.classify(req, allow_gemini=use_gemini)

    def get_supported_capabilities(self) -> dict[str, Any]:
        """Return structured metadata describing supported intents, filters, and models."""
        return {
            "dataset": "Sample Superstore Sales (2014-01-03 to 2017-12-30)",
            "supported_intents": list(SUPPORTED_INTENTS),
            "filters": {
                "categories": sorted(VALID_CATEGORIES),
                "regions": sorted(VALID_REGIONS),
                "segments": sorted(VALID_SEGMENTS),
            },
            "forecasting_models": self.forecasting.get_available_models(),
            "anomaly_models": self.anomaly_detection.get_available_models(),
            "investigation_workflows": self.investigator.get_supported_investigation_types(),
            "gemini_configured": self.gemini_client is not None,
            "gemini_model": self.gemini_client.model if self.gemini_client else None,
        }

    def get_service_health(self) -> dict[str, Any]:
        """Inspect readiness of database, forecasting, anomaly, RAG, investigator, & Gemini."""
        rag_health = self.rag.check_index_health() if self.rag is not None else {"healthy": False}
        db_ok = self.db_service.db_path.is_file()
        return {
            "database_ready": db_ok,
            "analytics_ready": db_ok,
            "forecasting_lstm_ready": self.forecasting.lstm_model_path.is_file(),
            "anomaly_cnn_ready": self.anomaly_detection.cnn_model_path.is_file(),
            "rag_ready": bool(rag_health.get("healthy")),
            "rag_chunks": int(rag_health.get("chunk_count", 0)) if rag_health.get("healthy") else 0,
            "investigator_ready": db_ok,
            "gemini_ready": self.gemini_client is not None,
            "gemini_model": self.gemini_client.model if self.gemini_client else None,
        }

    def generate_business_summary(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        category: str | None = None,
        region: str | None = None,
        use_gemini: bool = True,
    ) -> AssistantResponse:
        """Convenience facade to generate an executive business overview summary."""
        return self.ask(
            question="Provide an executive overview of business revenue, profit, margins, category, and regional performance.",
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            use_gemini=use_gemini,
        )

    def explain_forecast(
        self,
        horizon: int = 3,
        model_name: str | None = None,
        use_gemini: bool = True,
    ) -> AssistantResponse:
        """Convenience facade to generate and explain monthly sales forecasts."""
        return self.ask(
            question=f"Predict sales for the next {horizon} months and compare LSTM vs Seasonal Naive performance.",
            forecast_horizon=horizon,
            forecast_model=model_name or "compare",
            use_gemini=use_gemini,
        )

    def explain_anomaly(
        self,
        anomaly_date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        model_name: str | None = None,
        use_gemini: bool = True,
    ) -> AssistantResponse:
        """Convenience facade to summarize historical anomaly candidates or a target date."""
        q = (
            f"Detect and summarize the sales anomaly on {anomaly_date}."
            if anomaly_date
            else "Find unusual sales spikes and historical anomaly candidates in Superstore data."
        )
        return self.ask(
            question=q,
            anomaly_date=anomaly_date,
            start_date=start_date,
            end_date=end_date,
            anomaly_model=model_name,
            use_gemini=use_gemini,
        )

    def explain_investigation(
        self,
        question: str,
        start_date: str | None = None,
        end_date: str | None = None,
        category: str | None = None,
        region: str | None = None,
        anomaly_date: str | None = None,
        use_gemini: bool = True,
    ) -> AssistantResponse:
        """Convenience facade wrapping root-cause investigation + grounded narrative."""
        return self.ask(
            question=question,
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            anomaly_date=anomaly_date,
            use_gemini=use_gemini,
        )

    def generate_recommendations(
        self,
        question: str = "How can Furniture profitability and discount margins improve?",
        category: str | None = None,
        region: str | None = None,
        use_gemini: bool = True,
    ) -> AssistantResponse:
        """Convenience facade generating evidence-backed qualitative recommendations."""
        return self.ask(
            question=question,
            category=category,
            region=region,
            use_gemini=use_gemini,
        )
