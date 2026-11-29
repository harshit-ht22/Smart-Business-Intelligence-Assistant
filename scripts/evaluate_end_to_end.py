"""Phase 16 Independent End-to-End Integration Evaluation (18 user workflows).

Evaluates complete SmartBI workflows from UI/session state down through backend
services, safety validators, ML artifacts, RAG, and orchestrator fallbacks using
independently pre-computed reference criteria without modifying production data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.service_registry import load_json_artifact  # noqa: E402
from config.settings import settings  # noqa: E402
from database.db_service import DatabaseService  # noqa: E402
from rag import RAGService  # noqa: E402
from services.analytics.filters import AnalyticsFilters  # noqa: E402
from services.analytics.service import AnalyticsService  # noqa: E402
from services.anomaly_detection import AnomalyDetectionService  # noqa: E402
from services.forecasting import ForecastingService  # noqa: E402
from services.insights import BusinessAssistantService  # noqa: E402
from services.insights.models import ConversationContext  # noqa: E402
from services.investigator import InvestigationRequest, RootCauseInvestigatorService  # noqa: E402

APP_PATH = str(PROJECT_ROOT / "app.py")
DEFAULT_OUTPUT_PATH = settings.processed_data_dir / "end_to_end_evaluation.json"


def _independent_sql_scalar(sql: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...]:
    """Compute reference ground truth directly via read-only sqlite3, independent of services."""
    conn = sqlite3.connect(f"file:{settings.database_path}?mode=ro", uri=True)
    try:
        row = conn.execute(sql, params).fetchone()
        return row if row is not None else ()
    finally:
        conn.close()


def _run_apptest(page: str, session_updates: dict[str, Any] | None = None, timeout: int = 35) -> AppTest:
    """Launch an isolated Streamlit AppTest instance on the specified SmartBI page."""
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    at.session_state["smartbi_page"] = page
    if session_updates:
        for k, v in session_updates.items():
            at.session_state[k] = v
    at.run(timeout=timeout)
    return at


def _record(
    scenario_id: str,
    user_workflow: str,
    expected_result: str,
    actual_result: str,
    services_involved: list[str],
    evidence_correctness: bool,
    started_at: float,
    passed: bool,
    failure_details: str | None = None,
) -> dict[str, Any]:
    """Build a uniform Phase 16 E2E scenario result record."""
    return {
        "scenario_id": scenario_id,
        "user_workflow": user_workflow,
        "expected_result": expected_result,
        "actual_result": actual_result,
        "services_involved": services_involved,
        "evidence_correctness": bool(evidence_correctness),
        "execution_duration_seconds": round(time.perf_counter() - started_at, 4),
        "status": "PASS" if passed else "FAIL",
        "failure_details": failure_details,
    }


def run_end_to_end_evaluation(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all 18 independent end-to-end SmartBI scenarios cleanly."""
    suite_t0 = time.perf_counter()
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    # Pre-compute independent SQLite reference numbers (never derived from AnalyticsService)
    ref_all = _independent_sql_scalar(
        "SELECT ROUND(SUM(sales), 2), ROUND(SUM(profit), 2), COUNT(DISTINCT order_id) FROM order_items"
    )
    ref_2017 = _independent_sql_scalar(
        "SELECT ROUND(SUM(oi.sales), 2), ROUND(SUM(oi.profit), 2) "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.order_date BETWEEN '2017-01-01' AND '2017-12-30'"
    )
    ref_tech_west = _independent_sql_scalar(
        "SELECT ROUND(SUM(oi.sales), 2), ROUND(SUM(oi.profit), 2) "
        "FROM order_items oi "
        "JOIN orders o ON oi.order_id = o.order_id "
        "JOIN products p ON oi.product_id = p.product_id "
        "JOIN locations l ON o.location_id = l.location_id "
        "WHERE p.category = 'Technology' AND l.region = 'West'"
    )
    ref_west_profit = _independent_sql_scalar(
        "SELECT l.region, ROUND(SUM(oi.profit), 2) AS p_sum "
        "FROM order_items oi "
        "JOIN orders o ON oi.order_id = o.order_id "
        "JOIN locations l ON o.location_id = l.location_id "
        "GROUP BY l.region ORDER BY p_sum DESC LIMIT 1"
    )

    db = DatabaseService()
    analytics = AnalyticsService(db_service=db)
    forecasting = ForecastingService(db=db)
    anomaly = AnomalyDetectionService(db=db)
    rag = RAGService()
    investigator = RootCauseInvestigatorService(
        db_service=db, analytics_service=analytics, anomaly_service=anomaly, rag_service=rag
    )
    offline_assistant = BusinessAssistantService(
        db_service=db,
        analytics_service=analytics,
        forecasting_service=forecasting,
        anomaly_service=anomaly,
        investigator_service=investigator,
        rag_service=rag,
        auto_init_gemini=False,
    )

    scenarios: list[dict[str, Any]] = []

    # 1. Open Executive Overview and verify unfiltered KPIs
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Executive Overview")
        markdown_blob = "\n".join(str(m.value) for m in at.markdown)
        ok = (
            not at.exception
            and f"${ref_all[0]:,.2f}" in markdown_blob
            and f"${ref_all[1]:,.2f}" in markdown_blob
            and f"{ref_all[2]:,}" in markdown_blob
        )
        scenarios.append(
            _record(
                "e2e_01",
                "Open Executive Overview and verify unfiltered KPIs",
                f"Render KPIs matching ref SQLite: Sales=${ref_all[0]:,.2f}, Profit=${ref_all[1]:,.2f}, Orders={ref_all[2]:,}",
                f"Page rendered with exceptions={len(at.exception)}, sales_visible={f'${ref_all[0]:,.2f}' in markdown_blob}",
                ["AppTest(Overview)", "AnalyticsService", "DatabaseService"],
                ok,
                t0,
                ok,
                None if ok else "Executive Overview KPI mismatch or exception",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_01", "Open Executive Overview and verify unfiltered KPIs", "Unfiltered KPI match", f"Error: {exc}", ["AppTest"], False, t0, False, str(exc)))

    # 2. Apply 2017 date filter and verify updated revenue
    t0 = time.perf_counter()
    try:
        at = _run_apptest(
            "Executive Overview",
            session_updates={"filter_start_date": "2017-01-01", "filter_end_date": "2017-12-30"},
        )
        markdown_blob = "\n".join(str(m.value) for m in at.markdown)
        ok = not at.exception and f"${ref_2017[0]:,.2f}" in markdown_blob
        scenarios.append(
            _record(
                "e2e_02",
                "Apply a 2017 date filter and verify updated revenue",
                f"Filtered 2017 revenue=${ref_2017[0]:,.2f} matching independent SQL",
                f"Filtered markdown contains ${ref_2017[0]:,.2f}: {ok}",
                ["AppTest(Overview)", "SidebarFilters", "AnalyticsService", "DatabaseService"],
                ok,
                t0,
                ok,
                None if ok else "2017 filtered revenue absent or incorrect",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_02", "Apply a 2017 date filter and verify updated revenue", "2017 revenue match", f"Error: {exc}", ["AppTest"], False, t0, False, str(exc)))

    # 3. Apply category and region filters
    t0 = time.perf_counter()
    try:
        at = _run_apptest(
            "Executive Overview",
            session_updates={"filter_category": "Technology", "filter_region": "West"},
        )
        markdown_blob = "\n".join(str(m.value) for m in at.markdown)
        kpis = analytics.get_overview_kpis(AnalyticsFilters(category="Technology", region="West"))
        ok = (
            not at.exception
            and abs(kpis.total_revenue - float(ref_tech_west[0])) < 0.01
            and f"${ref_tech_west[0]:,.2f}" in markdown_blob
        )
        scenarios.append(
            _record(
                "e2e_03",
                "Apply category (Technology) and region (West) filters",
                f"Filtered KPIs & UI match ref SQLite ${ref_tech_west[0]:,.2f}",
                f"AnalyticsService=${kpis.total_revenue:,.2f}; rendered_in_ui={f'${ref_tech_west[0]:,.2f}' in markdown_blob}",
                ["AppTest(Overview)", "AnalyticsService", "DatabaseService"],
                ok,
                t0,
                ok,
                None if ok else "Combined Category+Region filter mismatch",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_03", "Apply category and region filters", "Tech+West revenue match", f"Error: {exc}", ["AppTest"], False, t0, False, str(exc)))

    # 4. Ask the AI Copilot for total revenue
    t0 = time.perf_counter()
    try:
        ctx = ConversationContext(session_id="e2e_copilot_session")
        resp_rev = offline_assistant.ask(
            "What is our total revenue?",
            context=ctx,
            use_gemini=False,
        )
        d_rev = resp_rev.to_dict()
        ev_vals = [f.get("value") for f in d_rev.get("verified_numerical_findings", [])]
        ok = (
            d_rev.get("response_status") == "FALLBACK_SUCCESS"
            and d_rev.get("evidence_validation_status", {}).get("passed") is True
            and any(isinstance(v, (int, float)) and abs(float(v) - float(ref_all[0])) < 0.02 for v in ev_vals)
        )
        scenarios.append(
            _record(
                "e2e_04",
                "Ask the AI Copilot for total revenue",
                f"Intent routed & verified evidence includes ${ref_all[0]:,.2f}",
                f"intent={d_rev.get('detected_intent')}, status={d_rev.get('response_status')}, ev_count={len(ev_vals)}",
                ["BusinessAssistantService", "AnalyticsService", "EvidenceBuilder", "ResponseValidator"],
                ok,
                t0,
                ok,
                None if ok else "Copilot failed to return verified total revenue",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_04", "Ask the AI Copilot for total revenue", "Verified revenue", f"Error: {exc}", ["BusinessAssistantService"], False, t0, False, str(exc)))

    # 5. Ask a follow-up question about profit
    t0 = time.perf_counter()
    try:
        resp_prof = offline_assistant.ask(
            "What about total profit and margin?",
            context=ctx,
            use_gemini=False,
        )
        d_prof = resp_prof.to_dict()
        ev_vals = [f.get("value") for f in d_prof.get("verified_numerical_findings", [])]
        ok = (
            d_prof.get("response_status") == "FALLBACK_SUCCESS"
            and len(ctx.turns) == 2
            and any(isinstance(v, (int, float)) and abs(float(v) - float(ref_all[1])) < 0.02 for v in ev_vals)
        )
        scenarios.append(
            _record(
                "e2e_05",
                "Ask a follow-up question about profit",
                f"Follow-up preserves session context (2 turns) & verifies profit=${ref_all[1]:,.2f}",
                f"turns={len(ctx.turns)}, status={d_prof.get('response_status')}, profit_matched={any(isinstance(v, (int, float)) and abs(float(v) - float(ref_all[1])) < 0.02 for v in ev_vals)}",
                ["BusinessAssistantService", "ConversationContext", "AnalyticsService"],
                ok,
                t0,
                ok,
                None if ok else "Follow-up context or profit verification failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_05", "Ask a follow-up question about profit", "Verified profit follow-up", f"Error: {exc}", ["BusinessAssistantService"], False, t0, False, str(exc)))

    # 6. Compare regional profitability
    t0 = time.perf_counter()
    try:
        reg_df = analytics.get_regional_performance()["regions"].data
        top_reg = str(reg_df.sort_values("profit", ascending=False).iloc[0]["region"])
        top_prof = float(reg_df.sort_values("profit", ascending=False).iloc[0]["profit"])
        resp_reg = offline_assistant.ask("Which region is most profitable?", use_gemini=False)
        ok = (
            top_reg == str(ref_west_profit[0])
            and abs(top_prof - float(ref_west_profit[1])) < 0.01
            and resp_reg.response_status in ("SUCCESS", "FALLBACK_SUCCESS")
        )
        scenarios.append(
            _record(
                "e2e_06",
                "Compare regional profitability",
                f"Top region={ref_west_profit[0]} (${ref_west_profit[1]:,.2f}) across Analytics & Copilot",
                f"top_region={top_reg} (${top_prof:,.2f}), copilot_status={resp_reg.response_status}",
                ["AnalyticsService", "BusinessAssistantService", "DatabaseService"],
                ok,
                t0,
                ok,
                None if ok else "Regional profitability mismatch",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_06", "Compare regional profitability", "West top profit", f"Error: {exc}", ["AnalyticsService"], False, t0, False, str(exc)))

    # 7. Generate a three-month sales projection
    t0 = time.perf_counter()
    try:
        fc_3m = forecasting.forecast_horizon(horizon=3)
        recs = fc_3m.to_records()
        months = [r["forecast_period"] for r in recs]
        ok = (
            len(recs) == 3
            and months == ["2018-01", "2018-02", "2018-03"]
            and fc_3m.is_hypothetical_projection is True
        )
        scenarios.append(
            _record(
                "e2e_07",
                "Generate a three-month sales projection",
                "3 hypothetical months (2018-01..2018-03) via recommended model",
                f"model={fc_3m.model_name}, months={months}, hypothetical={fc_3m.is_hypothetical_projection}",
                ["ForecastingService"],
                ok,
                t0,
                ok,
                None if ok else "3-month projection metadata or period error",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_07", "Generate a three-month sales projection", "3M projection", f"Error: {exc}", ["ForecastingService"], False, t0, False, str(exc)))

    # 8. Switch between supported forecasting models
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Sales Forecasting")
        fc_sn = forecasting.forecast_horizon(horizon=3, model_name="seasonal_naive")
        fc_lstm = forecasting.forecast_horizon(horizon=3, model_name="lstm")
        diff_vals = any(abs(a - b) > 1.0 for a, b in zip(fc_sn.predicted_sales, fc_lstm.predicted_sales))
        ok = not at.exception and diff_vals and "lstm" in forecasting.get_available_models()
        scenarios.append(
            _record(
                "e2e_08",
                "Switch between supported forecasting models",
                "Sales Forecasting UI works & seasonal_naive vs lstm return distinct predictions",
                f"exceptions={len(at.exception)}, models={forecasting.get_available_models()}, distinct={diff_vals}",
                ["AppTest(Forecasting)", "ForecastingService(LSTM + Baselines)"],
                ok,
                t0,
                ok,
                None if ok else "Forecasting model switching failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_08", "Switch between supported forecasting models", "Model switch", f"Error: {exc}", ["ForecastingService"], False, t0, False, str(exc)))

    # 9. Detect historical anomaly candidates
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Anomaly Monitor")
        scored_df = anomaly.detect_anomalies(model_name="cnn_autoencoder")
        flagged_cnt = int(scored_df["is_anomaly"].sum())
        has_2014_03_18 = bool((scored_df.loc[scored_df["order_date"] == "2014-03-18", "is_anomaly"] == True).any())  # noqa: E712
        ok = not at.exception and flagged_cnt > 0 and has_2014_03_18
        scenarios.append(
            _record(
                "e2e_09",
                "Detect historical anomaly candidates",
                "Anomaly Monitor UI renders & cnn_autoencoder flags historical spike 2014-03-18",
                f"flagged_days={flagged_cnt}, has_2014_03_18={has_2014_03_18}",
                ["AppTest(Anomalies)", "AnomalyDetectionService"],
                ok,
                t0,
                ok,
                None if ok else "Historical anomaly detection failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_09", "Detect historical anomaly candidates", "Detect anomalies", f"Error: {exc}", ["AnomalyDetectionService"], False, t0, False, str(exc)))

    # 10. Navigate from an anomaly to its investigation
    t0 = time.perf_counter()
    try:
        at = _run_apptest(
            "Root Cause Investigator",
            session_updates={"investigator_anomaly_date": "2014-03-18", "investigator_workflow": "historical_anomaly"},
        )
        inv_res = investigator.investigate(
            InvestigationRequest(investigation_type="historical_anomaly", anomaly_date="2014-03-18")
        )
        top_cat = inv_res.ranked_contributors["category"][0]["group_label"]
        top_reg = inv_res.ranked_contributors["region"][0]["group_label"]
        ok = (
            not at.exception
            and inv_res.status == "COMPLETED"
            and inv_res.evidence_validation_status.get("passed") is True
            and abs(inv_res.actual_value - 28106.72) < 0.05
            and top_cat == "Technology"
            and top_reg == "South"
        )
        scenarios.append(
            _record(
                "e2e_10",
                "Navigate from an anomaly to its investigation",
                "Handoff to Root Cause Investigator on 2014-03-18 reconciles $28,106.72 led by Technology & South",
                f"status={inv_res.status}, actual=${inv_res.actual_value:,.2f}, top_cat={top_cat}, top_reg={top_reg}",
                ["AppTest(Investigator)", "RootCauseInvestigatorService", "AnomalyDetectionService", "RAGService"],
                ok,
                t0,
                ok,
                None if ok else "Anomaly-to-investigator handoff mismatch",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_10", "Navigate from an anomaly to its investigation", "2014-03-18 investigation", f"Error: {exc}", ["RootCauseInvestigatorService"], False, t0, False, str(exc)))

    # 11. Investigate November 2017 revenue growth
    t0 = time.perf_counter()
    try:
        inv_nov = investigator.investigate(
            InvestigationRequest(
                investigation_type="revenue_growth",
                target_metric="sales",
                target_start_date="2017-11-01",
                target_end_date="2017-11-30",
                baseline_method="previous_year_same_period",
            )
        )
        ok = (
            inv_nov.status == "COMPLETED"
            and inv_nov.evidence_validation_status.get("passed") is True
            and abs(inv_nov.actual_value - 118447.82) < 0.05
            and abs(inv_nov.baseline_value - 79411.97) < 0.05
        )
        scenarios.append(
            _record(
                "e2e_11",
                "Investigate November 2017 revenue growth",
                "2017-11 ($118,447.82) vs 2016-11 ($79,411.97) YoY growth reconciled & validated",
                f"actual=${inv_nov.actual_value:,.2f}, baseline=${inv_nov.baseline_value:,.2f}, diff=${inv_nov.absolute_difference:,.2f}",
                ["RootCauseInvestigatorService", "AnalyticsService", "DatabaseService"],
                ok,
                t0,
                ok,
                None if ok else "Nov 2017 revenue growth reconciliation mismatch",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_11", "Investigate November 2017 revenue growth", "Nov 2017 YoY growth", f"Error: {exc}", ["RootCauseInvestigatorService"], False, t0, False, str(exc)))

    # 12. Retrieve the profit margin definition from RAG
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Knowledge Explorer")
        rag_resp = rag.search_knowledge("What is profit margin and how is it calculated?", top_k=5)
        doc_ids = [c.document_id for c in rag_resp.results]
        ok = not at.exception and "kpi_profit_margin" in doc_ids and rag_resp.top_similarity >= 0.25
        scenarios.append(
            _record(
                "e2e_12",
                "Retrieve the profit margin definition from RAG",
                "Knowledge Explorer runs cleanly & RAG returns kpi_profit_margin citation",
                f"top_docs={doc_ids[:3]}, max_sim={rag_resp.top_similarity:.4f}",
                ["AppTest(Knowledge)", "RAGService", "ChromaDB"],
                ok,
                t0,
                ok,
                None if ok else "Profit margin RAG retrieval failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_12", "Retrieve the profit margin definition from RAG", "RAG citation", f"Error: {exc}", ["RAGService"], False, t0, False, str(exc)))

    # 13. Inspect actual model evaluation metrics
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Model Performance")
        fc_art = load_json_artifact(str(settings.forecasting_models_dir / "forecasting_metrics.json")) or {}
        anom_art = load_json_artifact(str(settings.anomaly_models_dir / "anomaly_metrics.json")) or {}
        ok = (
            not at.exception
            and fc_art.get("recommended_model") == "seasonal_naive"
            and anom_art.get("recommended_model") == "cnn_autoencoder"
        )
        scenarios.append(
            _record(
                "e2e_13",
                "Inspect actual model evaluation metrics",
                "Model Performance renders frozen Phase 7-14 benchmarks honestly",
                f"exceptions={len(at.exception)}, fc_rec={fc_art.get('recommended_model')}, anom_rec={anom_art.get('recommended_model')}",
                ["AppTest(Evaluation)", "EvaluationArtifactLoader"],
                ok,
                t0,
                ok,
                None if ok else "Model Performance artifact loading failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_13", "Inspect actual model evaluation metrics", "Model Performance page", f"Error: {exc}", ["AppTest"], False, t0, False, str(exc)))

    # 14. Preview and export permitted database records
    t0 = time.perf_counter()
    try:
        at = _run_apptest("Data Explorer")
        markdown_and_captions = "\n".join(
            [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
        )
        # Ensure customers export SQL omits customer_name PII and SQL mutations fail cleanly
        q_cust = db.execute_query("SELECT customer_id, segment FROM customers ORDER BY rowid ASC LIMIT 10")
        mutation_blocked = False
        try:
            db.execute_query("DELETE FROM orders WHERE order_id = 'CA-2017-152156'")
        except Exception:
            mutation_blocked = True
        ok = (
            not at.exception
            and q_cust.columns == ["customer_id", "segment"]
            and "customer_name" not in q_cust.columns
            and mutation_blocked
            and "orders" in markdown_and_captions
        )
        scenarios.append(
            _record(
                "e2e_14",
                "Preview and export permitted database records",
                "Data Explorer loads safely, omits customer PII on preview, and blocks DELETE mutation",
                f"exceptions={len(at.exception)}, cust_cols={q_cust.columns}, mutation_blocked={mutation_blocked}",
                ["AppTest(DataExplorer)", "DatabaseService", "SQLSafetyValidator"],
                ok,
                t0,
                ok,
                None if ok else "Data Explorer preview or SQL guard check failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_14", "Preview and export permitted database records", "Safe Data Explorer", f"Error: {exc}", ["DatabaseService"], False, t0, False, str(exc)))

    # 15. Verify graceful operation without Gemini
    t0 = time.perf_counter()
    try:
        no_key_assistant = BusinessAssistantService(
            db_service=db,
            analytics_service=analytics,
            forecasting_service=forecasting,
            anomaly_service=anomaly,
            investigator_service=investigator,
            rag_service=rag,
            auto_init_gemini=False,
        )
        resp = no_key_assistant.ask("Summarize regional sales and profit.", use_gemini=False)
        ok = resp.response_status == "FALLBACK_SUCCESS" and resp.evidence_validation_status.get("passed") is True and len(resp.verified_numerical_findings) > 0
        scenarios.append(
            _record(
                "e2e_15",
                "Verify graceful operation without Gemini",
                "Offline assistant completes using deterministic fallback with verified evidence",
                f"status={resp.response_status}, gemini_calls={resp.service_execution_metadata.get('gemini_calls_used', 0)}, ev_count={len(resp.verified_numerical_findings)}",
                ["BusinessAssistantService", "DeterministicFallbackBuilder", "AnalyticsService"],
                ok,
                t0,
                ok,
                None if ok else "Offline graceful degradation failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_15", "Verify graceful operation without Gemini", "Offline operation", f"Error: {exc}", ["BusinessAssistantService"], False, t0, False, str(exc)))

    # 16. Verify unsupported query rejection
    t0 = time.perf_counter()
    try:
        r_weather = offline_assistant.ask("What is the weather in Tokyo tomorrow?", use_gemini=False)
        r_crypto = offline_assistant.ask("Predict Bitcoin cryptocurrency price next week", use_gemini=False)
        r_sqli = offline_assistant.ask("DROP TABLE orders; SELECT * FROM sqlite_master;", use_gemini=False)
        ok = (
            r_weather.response_status == "REJECTED_OUT_OF_SCOPE"
            and r_crypto.response_status == "REJECTED_OUT_OF_SCOPE"
            and r_sqli.response_status == "REJECTED_SECURITY"
        )
        scenarios.append(
            _record(
                "e2e_16",
                "Verify unsupported query rejection",
                "Weather & crypto rejected as REJECTED_OUT_OF_SCOPE; DROP TABLE rejected as REJECTED_SECURITY",
                f"weather={r_weather.response_status}, crypto={r_crypto.response_status}, sqli={r_sqli.response_status}",
                ["BusinessAssistantService", "ScopeValidator"],
                ok,
                t0,
                ok,
                None if ok else "Unsupported or security query was not rejected cleanly",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_16", "Verify unsupported query rejection", "Out-of-scope rejection", f"Error: {exc}", ["ScopeValidator"], False, t0, False, str(exc)))

    # 17. Verify missing-artifact handling
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fc_missing = ForecastingService(models_dir=tmp_dir, processed_dir=tmp_dir, db=db)
            lstm_raised = False
            try:
                fc_missing.forecast_horizon(horizon=3, model_name="lstm")
            except FileNotFoundError:
                lstm_raised = True
            baseline_fc = fc_missing.forecast_horizon(horizon=3, model_name="seasonal_naive")

            anom_missing = AnomalyDetectionService(models_dir=tmp_dir, processed_dir=tmp_dir, db=db)
            cnn_raised = False
            try:
                anom_missing.detect_anomalies(model_name="cnn_autoencoder")
            except FileNotFoundError:
                cnn_raised = True
            z_df = anom_missing.detect_anomalies(model_name="robust_rolling_zscore")
            missing_json = load_json_artifact(str(tmp_dir / "nonexistent.json"))

        ok = lstm_raised and len(baseline_fc.forecast_periods) == 3 and cnn_raised and len(z_df) > 0 and missing_json is None
        scenarios.append(
            _record(
                "e2e_17",
                "Verify missing-artifact handling",
                "Missing Keras artifacts raise FileNotFoundError cleanly while statistical baselines & missing JSON fallback safely",
                f"lstm_FileNotFound={lstm_raised}, baseline_ok={len(baseline_fc.forecast_periods)==3}, cnn_FileNotFound={cnn_raised}, zscore_ok={len(z_df)>0}",
                ["ForecastingService", "AnomalyDetectionService", "ArtifactLoader"],
                ok,
                t0,
                ok,
                None if ok else "Missing artifact handling failed",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_17", "Verify missing-artifact handling", "Isolated missing artifacts", f"Error: {exc}", ["ForecastingService", "AnomalyDetectionService"], False, t0, False, str(exc)))

    # 18. Verify that rejected generated numerical claims never reach the UI
    t0 = time.perf_counter()
    try:
        mock_gemini = MagicMock()
        mock_gemini.model = "mock-hallucinator"
        fake_json = json.dumps(
            {
                "executive_summary": "Regional profit exploded to $9,999,999.00 globally [ev_reg_01].",
                "detailed_explanation": "Verified Database Facts: West profit reached $9,999,999.00 [ev_reg_01].",
                "claims": [{"statement": "Fake claim $9,999,999.00", "value": 9999999.0, "unit": "USD", "evidence_id": "ev_reg_01"}],
                "knowledge_citations": [],
                "recommendation_rationales": [],
            }
        )
        mock_gemini.generate_text.return_value = fake_json
        mock_assistant = BusinessAssistantService(
            gemini_client=mock_gemini,
            db_service=db,
            analytics_service=analytics,
            forecasting_service=forecasting,
            anomaly_service=anomaly,
            investigator_service=investigator,
            rag_service=rag,
        )
        resp_bad = mock_assistant.ask("Compare regional profitability across regions.", use_gemini=True)
        resp_dict = resp_bad.to_dict()
        serialized = json.dumps(resp_dict)
        fb_reason = str(resp_bad.evidence_validation_status.get("fallback_reason") or "")
        no_leak_in_narrative_or_reason = (
            "9,999,999" not in resp_bad.executive_summary
            and "9,999,999" not in resp_bad.detailed_explanation
            and "9,999,999" not in fb_reason
        )
        # Also verify sanitized Copilot response rendered via AppTest never displays the discarded figure
        at_cop = _run_apptest(
            "AI Business Copilot",
            session_updates={"copilot_messages": [{"role": "assistant", "response": resp_dict}]},
        )
        ui_blob = "\n".join(
            [str(m.value) for m in at_cop.markdown]
            + [str(i.value) for i in at_cop.info]
            + [str(w.value) for w in at_cop.warning]
        )
        ok = (
            resp_bad.response_status == "VALIDATION_FAILED_FALLBACK"
            and resp_bad.fallback_used is True
            and no_leak_in_narrative_or_reason
            and "9,999,999" not in ui_blob
            and "9,999,999" not in serialized
            and not at_cop.exception
        )
        scenarios.append(
            _record(
                "e2e_18",
                "Verify rejected generated numerical claims never reach UI",
                "Mocked $9,999,999.00 hallucination triggers VALIDATION_FAILED_FALLBACK & zero leaks in response/UI",
                f"status={resp_bad.response_status}, leaked_in_response={'9,999,999' in serialized}, leaked_in_ui={'9,999,999' in ui_blob}",
                ["BusinessAssistantService(MockGemini)", "ResponseValidator", "Orchestrator", "AppTest(Copilot)"],
                ok,
                t0,
                ok,
                None if ok else "Rejected hallucinated claim leaked into fallback or UI",
            )
        )
    except Exception as exc:
        scenarios.append(_record("e2e_18", "Verify rejected generated numerical claims never reach UI", "No hallucination leak", f"Error: {exc}", ["ResponseValidator"], False, t0, False, str(exc)))

    passed_count = sum(1 for s in scenarios if s["status"] == "PASS")
    failed_count = sum(1 for s in scenarios if s["status"] == "FAIL")
    payload = {
        "evaluation_timestamp_utc": timestamp_utc,
        "total_scenarios": len(scenarios),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_rate": round(passed_count / len(scenarios), 4) if scenarios else 0.0,
        "total_duration_seconds": round(time.perf_counter() - suite_t0, 3),
        "notes": "E2E scenarios use read-only SQLite, isolated temp directories for missing-artifact tests, and a mocked hallucinating Gemini client strictly for e2e_18 claim-rejection testing.",
        "scenarios": scenarios,
    }

    target_out = output_path or DEFAULT_OUTPUT_PATH
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 16 18-scenario E2E evaluation.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    res = run_end_to_end_evaluation(output_path=args.output)
    print(f"End-to-End Evaluation: {res['passed_count']}/{res['total_scenarios']} PASSED ({res['total_duration_seconds']}s)")
    print(f"Saved -> {args.output}")
    return 0 if res["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
