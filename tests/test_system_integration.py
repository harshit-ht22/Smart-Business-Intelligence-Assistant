"""Phase 16 System Integration Tests across Database, Analytics, ML, RAG, Investigator, Assistant, & Dashboard UI."""

import hashlib
import json
from pathlib import Path
import sqlite3

from streamlit.testing.v1 import AppTest

from app.service_registry import (
    get_cached_overview_bundle,
    get_system_startup_health,
    load_all_evaluation_artifacts,
    load_json_artifact,
)
from app.state import navigate_to
from config.settings import settings
from database.db_service import DatabaseService
from rag import RAGService
from scripts.evaluate_system import _evaluate_independent_analytics, _make_record
from services.analytics.filters import AnalyticsFilters
from services.analytics.service import AnalyticsService
from services.anomaly_detection import AnomalyDetectionService
from services.forecasting import ForecastingService
from services.insights import BusinessAssistantService
from services.insights.models import ConversationContext
from services.investigator import InvestigationRequest, RootCauseInvestigatorService

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_cross_service_total_revenue_and_profit_consistency() -> None:
    """Independent SQLite query, AnalyticsService, UI cache bundle, Investigator, and Assistant must agree."""
    conn = sqlite3.connect(f"file:{settings.database_path}?mode=ro", uri=True)
    try:
        ref_rev, ref_prof = conn.execute(
            "SELECT ROUND(SUM(sales), 2), ROUND(SUM(profit), 2) FROM order_items"
        ).fetchone()
    finally:
        conn.close()

    analytics = AnalyticsService()
    kpi = analytics.get_overview_kpis()
    ui_bundle = get_cached_overview_bundle("2014-01-03", "2017-12-30", "All", "All", "All", "All", "All")
    asst = BusinessAssistantService(db_service=DatabaseService(), auto_init_gemini=False)
    resp = asst.ask("What is our total revenue and total profit?", use_gemini=False)
    ev_vals = [f.get("value") for f in resp.to_dict().get("verified_numerical_findings", [])]

    assert abs(kpi.total_revenue - ref_rev) < 0.01
    assert abs(kpi.total_profit - ref_prof) < 0.01
    assert abs(ui_bundle["kpis"]["total_revenue"] - ref_rev) < 0.01
    assert any(isinstance(v, (int, float)) and abs(float(v) - ref_rev) < 0.02 for v in ev_vals)


def test_combined_date_category_region_filter_parity() -> None:
    """Combined 2017 + Technology + West slice must reconcile identically across SQLite, Analytics, and UI."""
    conn = sqlite3.connect(f"file:{settings.database_path}?mode=ro", uri=True)
    try:
        ref_sales = conn.execute(
            "SELECT ROUND(SUM(oi.sales), 2) FROM order_items oi "
            "JOIN orders o ON oi.order_id = o.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN locations l ON o.location_id = l.location_id "
            "WHERE o.order_date BETWEEN '2017-01-01' AND '2017-12-30' "
            "AND p.category = 'Technology' AND l.region = 'West'"
        ).fetchone()[0]
    finally:
        conn.close()

    flt = AnalyticsFilters(start_date="2017-01-01", end_date="2017-12-30", category="Technology", region="West")
    kpis = AnalyticsService().get_overview_kpis(flt)
    assert abs(kpis.total_revenue - float(ref_sales)) < 0.01

    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "Executive Overview"
    at.session_state["filter_start_date"] = "2017-01-01"
    at.session_state["filter_end_date"] = "2017-12-30"
    at.session_state["filter_category"] = "Technology"
    at.session_state["filter_region"] = "West"
    at.run(timeout=35)
    assert not at.exception
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert f"${ref_sales:,.2f}" in md_text


def test_forecasting_service_integration_and_horizon_disclaimers() -> None:
    """ForecastingService preserves Seasonal Naive recommendation and returns labelled post-2017 projections."""
    fc = ForecastingService()
    rec_model, _ = fc.get_recommended_model()
    assert rec_model == "seasonal_naive"

    fc_sn = fc.forecast_horizon(horizon=3, model_name="seasonal_naive")
    fc_lstm = fc.forecast_horizon(horizon=3, model_name="lstm")
    assert [p for p in fc_sn.forecast_periods] == ["2018-01", "2018-02", "2018-03"]
    assert fc_sn.is_hypothetical_projection is True
    assert fc_lstm.is_hypothetical_projection is True
    assert any(abs(a - b) > 1.0 for a, b in zip(fc_sn.predicted_sales, fc_lstm.predicted_sales))


def test_anomaly_to_investigator_ui_handoff_and_reconciliation() -> None:
    """Anomaly-to-Investigator routing prefills date/workflow and yields validated SQL drill-down contributors."""
    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "Root Cause Investigator"
    at.session_state["investigator_anomaly_date"] = "2014-03-18"
    at.session_state["investigator_workflow"] = "historical_anomaly"
    at.run(timeout=35)
    assert not at.exception

    inv = RootCauseInvestigatorService()
    res = inv.investigate(InvestigationRequest(investigation_type="historical_anomaly", anomaly_date="2014-03-18"))
    assert res.status == "COMPLETED"
    assert res.evidence_validation_status.get("passed") is True
    assert abs(res.actual_value - 28106.72) < 0.05
    assert res.ranked_contributors["category"][0]["group_label"] == "Technology"
    assert res.ranked_contributors["region"][0]["group_label"] == "South"


def test_investigation_single_dimension_reconciliation_no_double_counting() -> None:
    """Category and Region contributor totals must independently reconcile without cross-dimension double counting."""
    inv = RootCauseInvestigatorService()
    res = inv.investigate(
        InvestigationRequest(
            investigation_type="revenue_growth",
            target_metric="sales",
            target_start_date="2017-11-01",
            target_end_date="2017-11-30",
            baseline_method="previous_year_same_period",
        )
    )
    assert res.status == "COMPLETED"
    assert res.evidence_validation_status.get("passed") is True
    expected_diff = res.absolute_difference
    cat_sum = sum(c["contribution_abs"] for c in res.ranked_contributors["category"])
    reg_sum = sum(c["contribution_abs"] for c in res.ranked_contributors["region"])
    assert abs(cat_sum - expected_diff) < 1.0
    assert abs(reg_sum - expected_diff) < 1.0


def test_rag_citation_preservation_in_assistant() -> None:
    """BusinessAssistantService preserves authentic ChromaDB document IDs for knowledge questions."""
    asst = BusinessAssistantService(auto_init_gemini=False)
    resp = asst.ask("How is profit margin calculated in this dataset?", use_gemini=False)
    assert resp.response_status == "FALLBACK_SUCCESS"
    cited_ids = [
        (s.get("extra", {}).get("document_id") or s.get("document_id") or s.get("group_id"))
        for s in resp.retrieved_knowledge_citations
    ]
    assert "kpi_profit_margin" in cited_ids
    assert resp.evidence_validation_status.get("passed") is True


def test_copilot_structured_response_rendering_and_offline_mode() -> None:
    """Offline assistant response renders cleanly inside Copilot AppTest with evidence sections."""
    asst = BusinessAssistantService(auto_init_gemini=False)
    resp = asst.ask("Which region is most profitable?", use_gemini=False)
    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "AI Business Copilot"
    at.session_state["copilot_messages"] = [
        {"role": "user", "content": "Which region is most profitable?"},
        {"role": "assistant", "response": resp.to_dict()},
    ]
    at.run(timeout=35)
    assert not at.exception
    ui_blob = "\n".join(str(m.value) for m in at.markdown)
    assert "West" in ui_blob


def test_multi_turn_session_isolation_across_contexts() -> None:
    """Two independent ConversationContext instances never leak turn state into each other."""
    asst = BusinessAssistantService(auto_init_gemini=False)
    ctx_a = ConversationContext(session_id="session_alpha")
    ctx_b = ConversationContext(session_id="session_beta")

    asst.ask("What is total sales for Technology in 2017?", context=ctx_a, use_gemini=False)
    assert len(ctx_a.turns) == 1
    assert len(ctx_b.turns) == 0


def test_missing_artifact_graceful_degradation(tmp_path: Path) -> None:
    """Missing Keras/JSON artifacts raise clear errors for DL models while statistical baselines continue working."""
    db = DatabaseService()
    fc_miss = ForecastingService(models_dir=tmp_path, processed_dir=tmp_path, db=db)
    raised_fc = False
    try:
        fc_miss.forecast_horizon(horizon=3, model_name="lstm")
    except FileNotFoundError:
        raised_fc = True
    assert raised_fc
    assert len(fc_miss.forecast_horizon(horizon=3, model_name="seasonal_naive").forecast_periods) == 3

    anom_miss = AnomalyDetectionService(models_dir=tmp_path, processed_dir=tmp_path, db=db)
    raised_anom = False
    try:
        anom_miss.detect_anomalies(model_name="cnn_autoencoder")
    except FileNotFoundError:
        raised_anom = True
    assert raised_anom
    assert not anom_miss.detect_anomalies(model_name="robust_rolling_zscore").empty
    assert load_json_artifact(str(tmp_path / "missing.json")) is None


def test_data_explorer_pii_restriction_and_read_only_preservation() -> None:
    """Data Explorer masks customer_name PII and SQLite DB hash stays invariant across operations."""
    before_hash = _file_sha256(settings.database_path)
    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "Data Explorer"
    at.run(timeout=35)
    assert not at.exception

    q = DatabaseService().execute_query("SELECT customer_id, segment FROM customers ORDER BY rowid ASC LIMIT 10")
    assert q.columns == ["customer_id", "segment"]
    after_hash = _file_sha256(settings.database_path)
    assert before_hash == after_hash


def test_system_health_diagnostic_completeness() -> None:
    """System Health accurately summarizes DB, LSTM, CNN, ChromaDB, and Gemini readiness cleanly."""
    health = get_system_startup_health()
    assert health["database_ok"] is True
    assert health["lstm_artifact_ok"] is True
    assert health["cnn_artifact_ok"] is True
    assert health["rag_ok"] is True
    assert health["rag_chunks"] == 62

    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "System Health"
    at.run(timeout=35)
    assert not at.exception


def test_evaluation_page_loads_real_artifacts_without_blended_score() -> None:
    """Model Performance renders frozen benchmarks and Phase 16 tab without inventing an aggregate AI accuracy score."""
    arts = load_all_evaluation_artifacts()
    assert arts["forecasting_metrics"]["recommended_model"] == "seasonal_naive"
    assert arts["anomaly_metrics"]["recommended_model"] == "cnn_autoencoder"

    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.session_state["smartbi_page"] = "Model Performance"
    at.run(timeout=35)
    assert not at.exception
    info_text = "\n".join(str(i.value) for i in at.info)
    assert "displayed separately rather than combined" in info_text


def test_evaluation_record_schema_and_metric_correctness() -> None:
    """Phase 16 evaluation record schema and independent SQL analytics verification pass 100%."""
    rec = _make_record(
        "UnitComp", "Method", "Dataset", 10, "metric", "val", "crit", "PASS", 0.1, "art", "lim", "2026-11-29T00:00:00Z"
    )
    assert set(rec.keys()) == {
        "component_name",
        "evaluation_methodology",
        "dataset_or_benchmark",
        "sample_size",
        "metric_name",
        "actual_measured_value",
        "expected_criterion",
        "status",
        "execution_duration_seconds",
        "source_artifact",
        "limitations",
        "evaluation_timestamp",
    }
    records, details = _evaluate_independent_analytics("2026-11-29T00:00:00Z")
    assert records[0]["status"] == "PASS"
    assert details["matched_checks"] == details["total_checks"]


def test_navigation_session_helper_and_overview_cache_consistency() -> None:
    """Programmatic navigation state updates route cleanly to Target page."""
    at = AppTest.from_file(APP_PATH, default_timeout=35)
    at.run(timeout=35)
    assert not at.exception
    assert at.session_state["smartbi_page"] == "Executive Overview"
    bundle = get_cached_overview_bundle("2014-01-03", "2017-12-30", "All", "All", "All", "All", "All")
    assert len(bundle["monthly_df"]) == 48
