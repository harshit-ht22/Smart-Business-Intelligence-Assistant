"""Thread-safe lazy singleton service registry wrapping existing SmartBI services."""

from functools import lru_cache
import json
from pathlib import Path
from threading import Lock
import time
from typing import Any

from config.settings import PROJECT_ROOT, load_settings
from database.service import DatabaseService
from rag.service import RAGService
from services.analytics.service import AnalyticsService
from services.anomaly_detection.service import AnomalyDetectionService
from services.forecasting.service import ForecastingService
from services.insights.service import BusinessAssistantService
from services.investigator.service import RootCauseInvestigatorService

_SERVICE_LOCK = Lock()

EVAL_ARTIFACT_FILES: dict[str, Path] = {
    "system_eval": PROJECT_ROOT / "data" / "processed" / "system_evaluation_summary.json",
    "e2e_eval": PROJECT_ROOT / "data" / "processed" / "end_to_end_evaluation.json",
    "performance_bench": PROJECT_ROOT / "data" / "processed" / "performance_benchmark.json",
    "security_audit": PROJECT_ROOT / "data" / "processed" / "security_audit_results.json",
    "reproducibility": PROJECT_ROOT / "data" / "processed" / "reproducibility_report.json",
    "insights_eval": PROJECT_ROOT / "data" / "processed" / "insights_evaluation_results.json",
    "insights_live": PROJECT_ROOT / "data" / "processed" / "insights_live_evaluation_results.json",
    "investigator_eval": PROJECT_ROOT / "data" / "processed" / "investigation_evaluation_results.json",
    "rag_eval": PROJECT_ROOT / "data" / "processed" / "rag_evaluation_results.json",
    "text_to_sql_eval": PROJECT_ROOT / "data" / "processed" / "text_to_sql_eval_results.json",
}


class ServiceContainer:
    """Holds singleton instances of all SmartBI backend services without modifying them."""

    def __init__(self) -> None:
        self._db: DatabaseService | None = None
        self._analytics: AnalyticsService | None = None
        self._forecasting: ForecastingService | None = None
        self._anomaly: AnomalyDetectionService | None = None
        self._rag: RAGService | None = None
        self._investigator: RootCauseInvestigatorService | None = None
        self._assistant: BusinessAssistantService | None = None

    @property
    def db(self) -> DatabaseService:
        if self._db is None:
            with _SERVICE_LOCK:
                if self._db is None:
                    self._db = DatabaseService()
        return self._db

    @property
    def analytics(self) -> AnalyticsService:
        if self._analytics is None:
            with _SERVICE_LOCK:
                if self._analytics is None:
                    self._analytics = AnalyticsService(db_service=self.db)
        return self._analytics

    @property
    def forecasting(self) -> ForecastingService:
        if self._forecasting is None:
            with _SERVICE_LOCK:
                if self._forecasting is None:
                    self._forecasting = ForecastingService(db_service=self.db)
        return self._forecasting

    @property
    def anomaly(self) -> AnomalyDetectionService:
        if self._anomaly is None:
            with _SERVICE_LOCK:
                if self._anomaly is None:
                    self._anomaly = AnomalyDetectionService(db_service=self.db)
        return self._anomaly

    @property
    def rag(self) -> RAGService:
        if self._rag is None:
            with _SERVICE_LOCK:
                if self._rag is None:
                    self._rag = RAGService()
        return self._rag

    @property
    def investigator(self) -> RootCauseInvestigatorService:
        if self._investigator is None:
            with _SERVICE_LOCK:
                if self._investigator is None:
                    self._investigator = RootCauseInvestigatorService(
                        db_service=self.db,
                        analytics_service=self.analytics,
                        anomaly_service=self.anomaly,
                        rag_service=self.rag,
                    )
        return self._investigator

    @property
    def assistant(self) -> BusinessAssistantService:
        if self._assistant is None:
            with _SERVICE_LOCK:
                if self._assistant is None:
                    self._assistant = BusinessAssistantService(
                        db_service=self.db,
                        analytics_service=self.analytics,
                        forecasting_service=self.forecasting,
                        anomaly_service=self.anomaly,
                        investigator_service=self.investigator,
                        rag_service=self.rag,
                    )
        return self._assistant

    def get_startup_health(self) -> dict[str, Any]:
        """Return safe dependency readiness status without leaking secrets."""
        cfg = load_settings()
        rag_health = self.rag.check_index_health()
        return {
            "status": "ok",
            "database_ready": self.db.db_path.is_file(),
            "lstm_ready": self.forecasting.lstm_model_path.is_file(),
            "cnn_ready": self.anomaly.cnn_model_path.is_file(),
            "rag_ready": bool(rag_health.get("healthy")),
            "rag_chunks": int(rag_health.get("chunk_count", 0) or 0),
            "gemini_configured": cfg.has_gemini_api_key(),
            "gemini_model": cfg.gemini_model,
            "sql_max_rows": int(cfg.sql_max_rows),
            "sql_timeout_seconds": float(cfg.sql_query_timeout_seconds),
        }

    def run_live_gemini_probe(self) -> dict[str, Any]:
        """Perform a minimal explicit Gemini connectivity ping on user action only."""
        cfg = load_settings()
        if not cfg.has_gemini_api_key():
            return {"status": "UNCONFIGURED", "error": "GEMINI_API_KEY is not configured."}
        t0 = time.perf_counter()
        try:
            from google import genai

            client = genai.Client(api_key=cfg.gemini_api_key)
            resp = client.models.generate_content(
                model=cfg.gemini_model,
                contents="Reply with OK only.",
            )
            text = (getattr(resp, "text", None) or "").strip()
            return {
                "status": "CONNECTED",
                "model": cfg.gemini_model,
                "reply": text[:30],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except Exception as exc:
            return {
                "status": "ERROR",
                "model": cfg.gemini_model,
                "error": str(exc)[:240],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }


services = ServiceContainer()


@lru_cache(maxsize=1)
def load_evaluation_artifacts() -> dict[str, Any]:
    """Load frozen Phase 7-16 evaluation JSON artifacts for read-only display."""
    loaded: dict[str, Any] = {}
    for key, path in EVAL_ARTIFACT_FILES.items():
        if path.is_file():
            try:
                loaded[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                loaded[key] = None
        else:
            loaded[key] = None
    return loaded
