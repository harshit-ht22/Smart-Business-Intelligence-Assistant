"""Cached backend service registry and deterministic data loaders for SmartBI."""

import json
from pathlib import Path
import time
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import load_settings, settings
from database.db_service import DatabaseService
from rag import RAGService
from services.analytics.filters import AnalyticsFilters
from services.analytics.service import AnalyticsService
from services.anomaly_detection import AnomalyDetectionService
from services.forecasting import ForecastingService
from services.gemini_client import GeminiClient
from services.insights import BusinessAssistantService
from services.investigator import RootCauseInvestigatorService


@st.cache_resource
def get_database_service() -> DatabaseService:
    """Return cached read-only DatabaseService instance."""
    return DatabaseService()


@st.cache_resource
def get_analytics_service() -> AnalyticsService:
    """Return cached AnalyticsService sharing read-only DatabaseService."""
    return AnalyticsService(db_service=get_database_service())


@st.cache_resource
def get_forecasting_service() -> ForecastingService:
    """Return cached ForecastingService (reuses saved Keras LSTM & scaler)."""
    return ForecastingService(db=get_database_service())


@st.cache_resource
def get_anomaly_service() -> AnomalyDetectionService:
    """Return cached AnomalyDetectionService (reuses saved Keras CNN & scaler)."""
    return AnomalyDetectionService(db=get_database_service())


@st.cache_resource
def get_rag_service() -> RAGService | None:
    """Return cached RAGService (reuses CPU SentenceTransformer & ChromaDB client)."""
    try:
        return RAGService()
    except Exception:
        return None


@st.cache_resource
def get_investigator_service() -> RootCauseInvestigatorService:
    """Return cached RootCauseInvestigatorService reusing existing services."""
    return RootCauseInvestigatorService(
        db_service=get_database_service(),
        analytics_service=get_analytics_service(),
        anomaly_service=get_anomaly_service(),
        rag_service=get_rag_service(),
    )


@st.cache_resource
def get_assistant_service() -> BusinessAssistantService:
    """Return cached BusinessAssistantService sharing all loaded backend singletons."""
    return BusinessAssistantService(
        db_service=get_database_service(),
        analytics_service=get_analytics_service(),
        forecasting_service=get_forecasting_service(),
        anomaly_service=get_anomaly_service(),
        investigator_service=get_investigator_service(),
        rag_service=get_rag_service(),
        auto_init_gemini=True,
    )


def get_system_startup_health() -> dict[str, Any]:
    """Assemble lightweight readiness indicators without invoking live Gemini calls."""
    t0 = time.perf_counter()
    db_svc = get_database_service()
    fc_svc = get_forecasting_service()
    anom_svc = get_anomaly_service()
    rag_svc = get_rag_service()
    cfg = load_settings()

    db_ok = db_svc.db_path.is_file()
    rag_health = rag_svc.check_index_health() if rag_svc is not None else {"healthy": False, "chunk_count": 0}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "database_ok": db_ok,
        "gemini_configured": cfg.has_gemini_api_key(),
        "gemini_model": cfg.gemini_model,
        "lstm_artifact_ok": fc_svc.lstm_model_path.is_file(),
        "cnn_artifact_ok": anom_svc.cnn_model_path.is_file(),
        "rag_ok": bool(rag_health.get("healthy")),
        "rag_chunks": int(rag_health.get("chunk_count", 0)) if rag_health.get("healthy") else 0,
        "startup_check_ms": elapsed_ms,
    }


@st.cache_data(ttl=300)
def get_cached_filter_options() -> dict[str, Any]:
    """Load dropdown filter metadata cleanly from AnalyticsService."""
    try:
        return get_analytics_service().get_filter_options()
    except Exception as exc:
        return {
            "categories": [],
            "sub_categories": [],
            "regions": [],
            "states": [],
            "segments": [],
            "years": [],
            "min_date": "2014-01-03",
            "max_date": "2017-12-30",
            "error": str(exc),
        }


def build_analytics_filters(
    start_date: str | None,
    end_date: str | None,
    category: str | None,
    sub_category: str | None,
    region: str | None,
    state: str | None,
    segment: str | None,
) -> AnalyticsFilters:
    """Convert UI `'All'` selections into validated AnalyticsFilters."""
    def _clean(v: str | None) -> str | None:
        return None if v in (None, "", "All") else str(v)

    return AnalyticsFilters(
        start_date=start_date,
        end_date=end_date,
        category=_clean(category),
        sub_category=_clean(sub_category),
        region=_clean(region),
        state=_clean(state),
        segment=_clean(segment),
    )


@st.cache_data(ttl=300)
def get_cached_overview_bundle(
    start_date: str | None,
    end_date: str | None,
    category: str | None,
    sub_category: str | None,
    region: str | None,
    state: str | None,
    segment: str | None,
) -> dict[str, Any]:
    """Compute filtered Overview KPIs, trends, categories, regions, and top/loss slices."""
    analytics = get_analytics_service()
    filters = build_analytics_filters(
        start_date, end_date, category, sub_category, region, state, segment
    )
    kpis = analytics.get_overview_kpis(filters=filters)
    trends = analytics.get_sales_trends(filters=filters)
    cats = analytics.get_category_performance(filters=filters)
    regs = analytics.get_regional_performance(limit=10, filters=filters)
    prods = analytics.get_product_performance(limit=8, filters=filters)
    return {
        "kpis": kpis.to_dict(),
        "monthly_df": trends["monthly"].data,
        "yearly_df": trends["yearly"].data,
        "quarterly_df": trends["quarterly"].data,
        "extremes": trends["extremes"],
        "categories_df": cats["categories"].data,
        "sub_categories_df": cats["sub_categories"].data,
        "loss_sub_categories_df": cats["loss_making_sub_categories"].data,
        "regions_df": regs["regions"].data,
        "states_df": regs["states"].data,
        "cities_df": regs["cities"].data,
        "top_products_df": prods["top_by_revenue"].data,
        "top_profit_products_df": prods["top_by_profit"].data,
        "loss_products_df": prods["loss_making"].data,
    }


@st.cache_data(ttl=300)
def load_json_artifact(path_str: str) -> dict[str, Any] | list[Any] | None:
    """Safely load frozen evaluation or model artifact JSON returning None when missing."""
    path = Path(path_str)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_all_evaluation_artifacts() -> dict[str, Any]:
    """Load frozen Phase 7–16 evaluation reports without fabricating missing files."""
    proc = settings.processed_data_dir
    return {
        "text_to_sql": load_json_artifact(str(proc / "text_to_sql_eval_results.json")),
        "forecasting_metrics": load_json_artifact(str(settings.forecasting_models_dir / "forecasting_metrics.json")),
        "forecasting_meta": load_json_artifact(str(settings.forecasting_models_dir / "model_metadata.json")),
        "anomaly_metrics": load_json_artifact(str(settings.anomaly_models_dir / "anomaly_metrics.json")),
        "anomaly_meta": load_json_artifact(str(settings.anomaly_models_dir / "model_metadata.json")),
        "rag_eval": load_json_artifact(str(proc / "rag_evaluation_results.json")),
        "rag_index_meta": load_json_artifact(str(proc / "rag_index_metadata.json")),
        "investigator_eval": load_json_artifact(str(proc / "investigation_evaluation_results.json")),
        "insights_offline_eval": load_json_artifact(str(proc / "insights_evaluation_results.json")),
        "insights_live_eval": load_json_artifact(str(proc / "insights_live_evaluation_results.json")),
        "system_eval": load_json_artifact(str(proc / "system_evaluation_summary.json")),
        "e2e_eval": load_json_artifact(str(proc / "end_to_end_evaluation.json")),
        "performance_bench": load_json_artifact(str(proc / "performance_benchmark.json")),
        "security_audit": load_json_artifact(str(proc / "security_audit_results.json")),
        "reproducibility_report": load_json_artifact(str(proc / "reproducibility_report.json")),
        "browser_verification": load_json_artifact(str(proc / "browser_verification_results.json")),
    }


def run_explicit_live_gemini_probe() -> dict[str, Any]:
    """Explicitly test live Gemini API connectivity ONLY upon user button click."""
    t0 = time.perf_counter()
    try:
        client = GeminiClient()
        reply = client.generate_text(
            "Reply strictly with GEMINI_LIVE_OK.",
            max_output_tokens=24,
            temperature=0.0,
        )
        return {
            "status": "CONNECTED",
            "model": client.model,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "reply": reply,
        }
    except Exception as exc:
        return {
            "status": "FAILED",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": str(exc),
        }
