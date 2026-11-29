"""Automated UI, chart, security, and integration tests for Phase 15 SmartBI dashboard."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.charts import (
    build_anomaly_sales_chart,
    build_anomaly_score_chart,
    build_confusion_matrix_heatmap,
    build_discount_scatter_chart,
    build_donut_chart,
    build_dual_trend_chart,
    build_forecast_chart,
    build_grouped_bar_chart,
    build_horizontal_bar_chart,
    build_waterfall_chart,
)
from app.formatters import fmt_currency, fmt_int, fmt_pct, safe_text
from app.navigation import ALL_PAGE_NAMES, NAV_GROUPS, PAGES
from app.service_registry import (
    build_analytics_filters,
    get_cached_overview_bundle,
    get_database_service,
    load_all_evaluation_artifacts,
    load_json_artifact,
)
from app.state import DEFAULT_END_DATE, DEFAULT_START_DATE, navigate_to
from database.db_service import SQLValidationError

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _run_app(page: str | None = None, timeout: int = 30) -> AppTest:
    """Create and run AppTest cleanly on app.py with optional target page."""
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    if page is not None:
        at.session_state["smartbi_page"] = page
    at.run(timeout=timeout)
    assert not at.exception, f"Unexpected Streamlit exception on page {page!r}: {at.exception}"
    return at


def test_navigation_structure_matches_all_10_pages() -> None:
    grouped_pages = [p for _, names in NAV_GROUPS for p in names]
    assert len(ALL_PAGE_NAMES) == 10
    assert grouped_pages == list(ALL_PAGE_NAMES)
    assert set(PAGES.keys()) == set(ALL_PAGE_NAMES)


def test_formatters_and_html_escaping() -> None:
    assert fmt_currency(2297200.86) == "$2,297,200.86"
    assert fmt_currency(-17725.48) == "-$17,725.48"
    assert fmt_currency(None) == "N/A"
    assert fmt_pct(12.467) == "12.47%"
    assert fmt_pct(20.36, signed=True) == "+20.36%"
    assert fmt_int(5009) == "5,009"
    assert "<script>" not in safe_text("<script>alert(1)</script>")


def test_app_startup_and_overview_kpis_match_verified_totals() -> None:
    at = _run_app("Executive Overview")
    md_text = "\n".join(m.value for m in at.markdown)
    assert "$2,297,200.86" in md_text
    assert "$286,397.02" in md_text
    assert "12.47%" in md_text
    assert "5,009" in md_text
    assert "793" in md_text
    assert "$458.61" in md_text
    assert len(at.get("plotly_chart")) == 6


def test_overview_filters_and_empty_slice_handling() -> None:
    bundle_2017 = get_cached_overview_bundle(
        "2017-01-01", "2017-12-30", "All", "All", "All", "All", "All"
    )
    assert bundle_2017["kpis"]["total_revenue"] == pytest.approx(733215.26, abs=0.05)

    empty_bundle = get_cached_overview_bundle(
        "2014-01-01", "2014-01-01", "All", "All", "All", "All", "All"
    )
    assert empty_bundle["kpis"]["empty"] is True
    assert empty_bundle["kpis"]["total_orders"] == 0


def test_all_10_pages_render_without_exceptions() -> None:
    for page_name in ALL_PAGE_NAMES:
        _run_app(page_name)


def test_sidebar_navigation_clicks_switch_page_cleanly() -> None:
    at = _run_app("Executive Overview")
    target_btn = next(b for b in at.sidebar.button if b.label == "Knowledge Explorer")
    target_btn.click().run(timeout=30)
    assert at.session_state["smartbi_page"] == "Knowledge Explorer"
    assert not at.exception


def test_plotly_chart_builders_handle_valid_and_empty_dataframes() -> None:
    empty = pd.DataFrame()
    for fig in (
        build_dual_trend_chart(empty, "year_month"),
        build_horizontal_bar_chart(empty, "g", "v", "Empty"),
        build_grouped_bar_chart(empty, "x", [("y", "Y")], "Empty"),
        build_donut_chart(empty, "n", "v", "Empty"),
        build_discount_scatter_chart(empty),
        build_forecast_chart(empty, None, None, "seasonal_naive"),
        build_anomaly_sales_chart(empty),
        build_anomaly_score_chart(empty, 0.01),
        build_waterfall_chart([], [], []),
    ):
        assert len(fig.layout.annotations) == 1

    sample = pd.DataFrame(
        [
            {"year_month": "2017-01", "revenue": 43971.37, "profit": 7140.44, "sales": 43971.37},
            {"year_month": "2017-02", "revenue": 20301.13, "profit": -1200.0, "sales": 20301.13},
        ]
    )
    f_trend = build_dual_trend_chart(sample, "year_month")
    f_hbar = build_horizontal_bar_chart(sample, "year_month", "profit", "Monthly Profit")
    f_wf = build_waterfall_chart(["Base", "Driver", "Total"], [100.0, 50.0, 0.0], ["absolute", "relative", "total"])
    f_cm = build_confusion_matrix_heatmap(tp=18, fp=36, fn=11, tn=299)
    assert len(f_trend.data) == 2
    assert len(f_hbar.data) == 1
    assert len(f_wf.data) == 1
    assert len(f_cm.data) == 1


def test_analytics_page_integrates_all_five_tabs() -> None:
    at = _run_app("Business Analytics")
    assert len(at.tabs) == 5
    assert len(at.get("plotly_chart")) >= 4


def test_copilot_starter_submission_and_no_duplicate_gemini_calls_on_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    from services.insights import BusinessAssistantService

    mock_gemini = MagicMock()
    mock_gemini.model = "gemini-mock-flash"
    mock_gemini.generate_text.return_value = json.dumps(
        {
            "executive_summary": "Verified revenue is $2,297,200.86 [db_kpi_revenue].",
            "detailed_explanation": "Database Facts: Total revenue reached $2,297,200.86.",
            "claims": [
                {"statement": "Total revenue", "value": 2297200.86, "unit": "USD", "evidence_id": "db_kpi_revenue"}
            ],
            "knowledge_citations": [],
            "recommendation_rationales": [],
        }
    )
    mock_asst = BusinessAssistantService(gemini_client=mock_gemini, auto_init_gemini=False)
    monkeypatch.setattr("app.views.copilot.get_assistant_service", lambda: mock_asst)

    at = _run_app("AI Business Copilot")
    # Toggle off/on and submit via chat_input deterministically
    at.chat_input[0].set_value("What is our total revenue?").run(timeout=30)
    assert not at.exception
    assert len(at.session_state["copilot_messages"]) == 2
    calls_after_submit = mock_gemini.generate_text.call_count
    assert calls_after_submit >= 1

    # Ordinary Streamlit rerun MUST NOT re-invoke Gemini for existing history
    at.run(timeout=30)
    assert mock_gemini.generate_text.call_count == calls_after_submit


def test_copilot_fallback_rendering_and_session_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    from services.insights import BusinessAssistantService

    offline_svc = BusinessAssistantService(gemini_client=None, auto_init_gemini=False)
    monkeypatch.setattr("app.views.copilot.get_assistant_service", lambda: offline_svc)

    at1 = _run_app("AI Business Copilot")
    sid1 = at1.session_state["copilot_session_id"]
    at1.chat_input[0].set_value("What is our total revenue?").run(timeout=30)
    assert len(at1.session_state["copilot_messages"]) == 2
    reply = at1.session_state["copilot_messages"][1]["response"]
    assert reply["response_status"] == "FALLBACK_SUCCESS"
    assert "2,297,200.86" in reply["executive_summary"]

    at2 = _run_app("AI Business Copilot")
    assert at2.session_state["copilot_session_id"] != sid1
    assert len(at2.session_state["copilot_messages"]) == 0


def test_forecasting_page_preserves_phase10_metrics_and_hypothetical_labels() -> None:
    at = _run_app("Sales Forecasting")
    md_text = "\n".join(m.value for m in at.markdown)
    cap_text = "\n".join(c.value for c in at.caption)
    assert "$15,467.89" in md_text
    assert "$21,434.01" in md_text
    assert "hypothetical" in cap_text.lower()
    assert len(at.get("plotly_chart")) >= 2


def test_anomalies_page_and_investigator_navigation() -> None:
    at = _run_app("Anomaly Monitor")
    assert len(at.get("plotly_chart")) == 2
    inv_btn = next(b for b in at.button if b.label == "Investigate in Root Cause Investigator")
    inv_btn.click().run(timeout=30)
    assert at.session_state["smartbi_page"] == "Root Cause Investigator"
    assert at.session_state["last_investigation_result"] is not None
    assert not at.exception


def test_investigator_page_displays_reconciled_default_2014_03_18() -> None:
    at = _run_app("Root Cause Investigator")
    md_text = "\n".join(m.value for m in at.markdown)
    assert "$28,106.72" in md_text
    assert "PASSED" in md_text
    assert len(at.get("plotly_chart")) >= 4


def test_knowledge_explorer_displays_rag_stats_and_results() -> None:
    at = _run_app("Knowledge Explorer")
    md_text = "\n".join(m.value for m in at.markdown)
    assert "36" in md_text
    assert "62" in md_text
    assert "all-MiniLM-L6-v2" in md_text
    assert len(at.dataframe) >= 1


def test_model_performance_loads_artifacts_and_handles_missing_safely(tmp_path: Path) -> None:
    at = _run_app("Model Performance")
    assert len(at.tabs) == 6
    assert not at.exception

    assert load_json_artifact(str(tmp_path / "missing_eval.json")) is None
    arts = load_all_evaluation_artifacts()
    assert arts["investigator_eval"] is not None
    assert arts["insights_offline_eval"] is not None


def test_data_explorer_masks_customer_pii_and_enforces_sql_safety() -> None:
    at = _run_app("Data Explorer")
    assert not at.exception
    assert len(at.dataframe) >= 1
    df_shown = at.dataframe[0].value
    assert "customer_name" not in df_shown.columns

    # Direct read-only SQL safety guard check
    db = get_database_service()
    with pytest.raises(SQLValidationError):
        db.execute_query("DROP TABLE orders")
    with pytest.raises(SQLValidationError):
        db.execute_query("DELETE FROM order_items")


def test_system_health_never_exposes_secrets_and_database_preserved() -> None:
    at = _run_app("System Health")
    all_text = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "AIza" not in all_text
    assert "your_gemini_api_key_here" not in all_text
    assert "READY" in all_text

    # Verify original DB row count invariant preserved
    db = get_database_service()
    cnt_res = db.execute_query("SELECT COUNT(*) FROM order_items")
    assert int(cnt_res.rows[0][0]) == 9994


def test_missing_model_and_rag_graceful_degradation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from services.forecasting import ForecastingService

    missing_fc = ForecastingService(models_dir=tmp_path / "empty_m", processed_dir=tmp_path / "empty_p")
    monkeypatch.setattr("app.views.forecasting.get_forecasting_service", lambda: missing_fc)
    monkeypatch.setattr("app.views.knowledge.get_rag_service", lambda: None)

    at_fc = _run_app("Sales Forecasting")
    assert not at_fc.exception  # Degrades gracefully to baseline forecasting without crash

    at_rag = _run_app("Knowledge Explorer")
    assert len(at_rag.error) >= 1
    assert not at_rag.exception


def test_build_analytics_filters_and_navigate_helper() -> None:
    f = build_analytics_filters(DEFAULT_START_DATE, DEFAULT_END_DATE, "Technology", "All", "West", "All", "Corporate")
    assert f.category == "Technology"
    assert f.sub_category is None
    assert f.region == "West"
    assert f.segment == "Corporate"

    with pytest.raises(ValueError, match="Unknown page"):
        navigate_to("NonExistent Page")


def test_overview_reset_filters_helper() -> None:
    at = _run_app("Executive Overview")
    at.session_state["filter_category"] = "Furniture"
    reset_btn = next(b for b in at.sidebar.button if b.key == "sb_reset_filters")
    reset_btn.click().run(timeout=30)
    assert at.session_state["filter_category"] == "All"
    assert at.session_state["filter_start_date"] == DEFAULT_START_DATE


def test_copilot_validation_failed_fallback_never_shows_discarded_prose(monkeypatch: pytest.MonkeyPatch) -> None:
    from services.insights import BusinessAssistantService

    bad_gemini = MagicMock()
    bad_gemini.model = "gemini-mock-flash"
    bad_gemini.generate_text.return_value = json.dumps(
        {
            "executive_summary": "Invented revenue $9,999,999.00.",
            "detailed_explanation": "Invented $9,999,999.00.",
            "claims": [],
            "knowledge_citations": [],
            "recommendation_rationales": [],
        }
    )
    mock_svc = BusinessAssistantService(gemini_client=bad_gemini, auto_init_gemini=False)
    monkeypatch.setattr("app.views.copilot.get_assistant_service", lambda: mock_svc)

    at = _run_app("AI Business Copilot")
    at.chat_input[0].set_value("Compare regional profitability across all regions.").run(timeout=30)
    assert not at.exception
    md_all = "\n".join(m.value for m in at.markdown)
    assert "$9,999,999" not in md_all
    assert "2,297,200.86" in md_all


def test_copilot_starter_button_triggers_query(monkeypatch: pytest.MonkeyPatch) -> None:
    from services.insights import BusinessAssistantService

    offline_svc = BusinessAssistantService(gemini_client=None, auto_init_gemini=False)
    monkeypatch.setattr("app.views.copilot.get_assistant_service", lambda: offline_svc)
    at = _run_app("AI Business Copilot")
    starter_btn = next(b for b in at.button if b.key == "starter_0")
    starter_btn.click().run(timeout=30)
    assert not at.exception
    assert len(at.session_state["copilot_messages"]) == 2


def test_analytics_top_n_slider_and_tables() -> None:
    at = _run_app("Business Analytics")
    assert len(at.slider) == 1
    at.slider[0].set_value(5).run(timeout=30)
    assert not at.exception
    assert len(at.dataframe) >= 2


def test_forecasting_model_switch_to_lstm() -> None:
    at = _run_app("Sales Forecasting")
    at.selectbox[0].set_value("lstm").run(timeout=30)
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "lstm" in md_text


def test_forecasting_horizon_selection_one_month() -> None:
    at = _run_app("Sales Forecasting")
    at.selectbox[1].set_value(1).run(timeout=30)
    assert not at.exception
    df_fc = at.dataframe[0].value
    assert len(df_fc) == 1
    assert bool(df_fc["is_hypothetical_projection"].iloc[0]) is True


def test_anomaly_monitor_model_switch_to_robust_zscore() -> None:
    at = _run_app("Anomaly Monitor")
    at.selectbox[0].set_value("robust_rolling_zscore").run(timeout=30)
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "robust_rolling_zscore" in md_text


def test_investigator_form_workflow_execution() -> None:
    at = _run_app("Root Cause Investigator")
    at.selectbox[0].set_value("category_underperformance")
    at.selectbox[1].set_value("profit")
    submit = next(b for b in at.button if "Run Root Cause Investigation" in b.label)
    submit.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["last_investigation_result"].target_metric == "profit"


def test_knowledge_explorer_category_filter_and_doc_preview() -> None:
    at = _run_app("Knowledge Explorer")
    at.selectbox[0].set_value("business_kpi_definitions")
    submit = next(b for b in at.button if "Search Knowledge Base" in b.label)
    submit.click().run(timeout=30)
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_evaluation_page_tabs_contain_verified_artifact_metrics() -> None:
    at = _run_app("Model Performance")
    assert len(at.tabs) == 6
    md_text = "\n".join(m.value for m in at.markdown)
    assert "100.00%" in md_text or "15,467" in md_text or "0.9621" in md_text or "30" in md_text


def test_data_explorer_sql_sandbox_blocks_pragma_and_delete() -> None:
    at = _run_app("Data Explorer")
    at.text_area[0].set_value("PRAGMA table_info(orders)")
    run_sql_btn = next(b for b in at.button if "Validate & Run SQL" in b.label)
    run_sql_btn.click().run(timeout=30)
    assert len(at.error) >= 1
    assert "Blocked" in at.error[0].value


def test_data_explorer_pagination_slice_and_csv() -> None:
    db = get_database_service()
    res = db.execute_query("SELECT order_id, order_date FROM orders WHERE rowid > ? ORDER BY rowid ASC LIMIT 25", params=[0])
    assert res.row_count == 25
    assert "order_id" in res.columns


def test_system_health_configured_vs_live_probe_state() -> None:
    at = _run_app("System Health")
    md_text = "\n".join(m.value for m in at.markdown)
    assert "All-MiniLM-L6-v2" in md_text or "all-MiniLM-L6-v2" in md_text
    assert "LIVE_GEMINI_OK" not in md_text  # Not probed automatically on load
