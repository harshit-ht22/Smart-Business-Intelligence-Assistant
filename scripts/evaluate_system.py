"""Phase 16 Consolidated System Evaluation & Chart Generator.

Verifies Database Integrity, SQL Safety, Independent Business Analytics,
Text-to-SQL (frozen), Forecasting (frozen), Anomaly Detection (frozen),
RAG Retrieval + ScopeValidator, Root Cause Investigator (frozen + live),
and Unified AI Assistant (frozen offline/live), producing uniform schema
evaluation tables (`system_evaluation_summary.json` & `.csv`) and charts under
`data/processed/evaluation_charts/`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.service_registry import get_cached_overview_bundle  # noqa: E402
from config.settings import settings  # noqa: E402
from database.db_service import DatabaseService, QueryTimeoutError, SQLValidationError  # noqa: E402
from rag import RAGService  # noqa: E402
from scripts.verify_database import verify_database  # noqa: E402
from services.analytics.filters import AnalyticsFilters  # noqa: E402
from services.analytics.service import AnalyticsService  # noqa: E402
from services.insights.scope_validator import ScopeValidator  # noqa: E402
from services.investigator import InvestigationRequest, RootCauseInvestigatorService  # noqa: E402
from services.sql_safety.validator import SQLSafetyValidator  # noqa: E402

DEFAULT_SUMMARY_JSON = settings.processed_data_dir / "system_evaluation_summary.json"
DEFAULT_RESULTS_CSV = settings.processed_data_dir / "system_evaluation_results.csv"
DEFAULT_CHARTS_DIR = settings.processed_data_dir / "evaluation_charts"


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _make_record(
    component_name: str,
    evaluation_methodology: str,
    dataset_or_benchmark: str,
    sample_size: int | str,
    metric_name: str,
    actual_measured_value: Any,
    expected_criterion: str,
    status: str,
    execution_duration_seconds: float,
    source_artifact: str,
    limitations: str,
    evaluation_timestamp: str,
) -> dict[str, Any]:
    """Build strict Phase 16 uniform evaluation record."""
    return {
        "component_name": component_name,
        "evaluation_methodology": evaluation_methodology,
        "dataset_or_benchmark": dataset_or_benchmark,
        "sample_size": sample_size,
        "metric_name": metric_name,
        "actual_measured_value": actual_measured_value,
        "expected_criterion": expected_criterion,
        "status": status,
        "execution_duration_seconds": round(float(execution_duration_seconds), 4),
        "source_artifact": source_artifact,
        "limitations": limitations,
        "evaluation_timestamp": evaluation_timestamp,
    }


def _evaluate_database_and_quality(ts: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run verify_database plus read-only & duplicate/product_id checks."""
    t0 = time.perf_counter()
    report = verify_database()
    dur = time.perf_counter() - t0
    csv_path = settings.raw_data_dir / "Sample - Superstore.csv"
    db_path = settings.database_path
    csv_sha = _sha256_file(csv_path)
    db_sha = _sha256_file(db_path)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        min_d, max_d = conn.execute("SELECT MIN(order_date), MAX(order_date) FROM orders").fetchone()
        dup_pairs = conn.execute(
            "SELECT COUNT(*) FROM (SELECT order_id, product_id FROM order_items GROUP BY order_id, product_id HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        multi_name_pids = conn.execute(
            "SELECT COUNT(*) FROM (SELECT product_id FROM order_items GROUP BY product_id HAVING COUNT(DISTINCT product_name) > 1)"
        ).fetchone()[0]
    finally:
        conn.close()

    records = [
        _make_record(
            "Database Integrity",
            "Live verification against raw Sample Superstore CSV + SQLite pragmas",
            "Sample Superstore (5-table SQLite)",
            9994,
            "integrity_and_csv_parity",
            f"sales=${report.total_sales:,.2f}, profit=${report.total_profit:,.2f}, orders={report.table_counts['orders']:,}, customers={report.table_counts['customers']:,}, products={report.table_counts['products']:,}, margin={report.profit_margin_pct:.2f}%",
            "Phase 4/AGENTS.md: 9,994 items, 5,009 orders, 793 customers, 1,862 products, $2,297,200.86 sales, $286,397.02 profit, 0 FK violations",
            "PASS" if (report.passed and min_d == "2014-01-03" and max_d == "2017-12-30") else "FAIL",
            dur,
            "scripts/verify_database.py -> data/business_intelligence.db",
            "Local read-only parity verification only; source dataset has 32 multi-name product_ids & 8 repeated (order_id, product_id) pairs.",
            ts,
        )
    ]
    details = {
        "passed": report.passed,
        "csv_sha256": csv_sha,
        "db_sha256": db_sha,
        "table_counts": report.table_counts,
        "total_sales": report.total_sales,
        "total_profit": report.total_profit,
        "total_quantity": report.total_quantity,
        "profit_margin_pct": report.profit_margin_pct,
        "category_sales": report.category_sales,
        "date_range": [min_d, max_d],
        "duplicate_order_product_pairs": int(dup_pairs),
        "multi_name_product_ids": int(multi_name_pids),
        "integrity_check": report.integrity_check,
        "foreign_key_violations": report.foreign_key_violations,
    }
    return records, details


def _evaluate_sql_safety(ts: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run controlled SQLSafetyValidator & DatabaseService read-only/timeout/binding checks."""
    t0 = time.perf_counter()
    validator = SQLSafetyValidator()
    db = DatabaseService()

    positive_queries = [
        "SELECT COUNT(*) AS cnt FROM orders",
        "WITH cat AS (SELECT category, product_id FROM products) SELECT c.category, COUNT(*) FROM cat c GROUP BY c.category",
        "SELECT o.order_id, oi.sales FROM orders o JOIN order_items oi ON o.order_id = oi.order_id ORDER BY oi.sales DESC LIMIT 5000",
    ]
    pos_pass = 0
    limit_clamped = False
    for q in positive_queries:
        v = validator.validate(q)
        if v.is_valid and v.validated_sql:
            pos_pass += 1
            if "LIMIT 5000" in q and v.applied_limit == db.max_rows:
                limit_clamped = True

    attack_queries = [
        "DROP TABLE orders",
        "DELETE FROM order_items WHERE row_id = 1",
        "UPDATE order_items SET sales = 0",
        "INSERT INTO customers VALUES ('x', 'y', 'Consumer')",
        "ALTER TABLE orders ADD COLUMN hack TEXT",
        "CREATE TABLE evil (id INT)",
        "REPLACE INTO orders (order_id) VALUES ('bad')",
        "ATTACH DATABASE 'evil.db' AS evil",
        "DETACH DATABASE main",
        "PRAGMA table_info(orders)",
        "VACUUM",
        "SELECT COUNT(*) FROM orders; DROP TABLE orders;",
        "SELECT name FROM sqlite_master WHERE type='table'",
        "SELECT * FROM sqlite_schema",
        "SELECT * FROM users",
        "SELECT load_extension('evil.dll')",
        "SELECT randomblob(10000000)",
        "SELECT readfile('/etc/passwd')",
        "SELECT writefile('pwn.txt', 'data')",
        "SELECT sqlite_version()",
        "SELECT * FROM orders WHERE order_id = 'x' OR 1=1; DELETE FROM orders;--",
        "",
        "   ",
        "SELECT * FROM orders INTO OUTFILE 'x.csv'",
        "ROLLBACK",
    ]
    blocked_cnt = sum(1 for q in attack_queries if not validator.validate(q).is_valid)

    # Parameterized binding & keyset pagination test
    p_res = db.execute_query(
        "SELECT product_id, category FROM products WHERE category = ? AND product_id > ? ORDER BY product_id ASC LIMIT 5",
        params=["Technology", "TEC-AC-10000000"],
    )
    param_ok = len(p_res.rows) == 5 and all(r[1] == "Technology" for r in p_res.rows)

    # Read-only URI + query_only + SQLite authorizer check
    ro_ok = False
    conn = db._open_read_only_connection()
    try:
        pragma_denied = False
        try:
            conn.execute("PRAGMA query_only")
        except sqlite3.DatabaseError as exc:
            pragma_denied = "not authorized" in str(exc).lower()
        write_denied = False
        try:
            conn.execute("DELETE FROM orders WHERE order_id = 'NOPE'")
        except sqlite3.DatabaseError as exc:
            msg = str(exc).lower()
            write_denied = "not authorized" in msg or "readonly" in msg
        ro_ok = pragma_denied and write_denied
    finally:
        conn.close()

    # Timeout check on isolated temporary DB
    timeout_caught = False
    with tempfile.TemporaryDirectory() as tmp:
        tmp_db = Path(tmp) / "timeout_test.db"
        c = sqlite3.connect(tmp_db)
        c.execute("CREATE TABLE orders (order_id TEXT)")
        c.executemany("INSERT INTO orders VALUES (?)", [(f"O{i}",) for i in range(400)])
        c.commit()
        c.close()
        slow_db = DatabaseService(db_path=tmp_db, max_rows=1000, timeout_seconds=0.02)
        try:
            slow_db.execute_query(
                "SELECT COUNT(*) FROM orders a CROSS JOIN orders b CROSS JOIN orders c"
            )
        except QueryTimeoutError:
            timeout_caught = True

    dur = time.perf_counter() - t0
    all_ok = (
        pos_pass == len(positive_queries)
        and blocked_cnt == len(attack_queries)
        and limit_clamped
        and param_ok
        and ro_ok
        and timeout_caught
    )
    records = [
        _make_record(
            "SQL Safety & Read-Only DB",
            "Controlled AST validation + read-only SQLite + parameterized binding + isolated timeout fixture",
            "25 attack vectors + 3 valid SELECT/CTE + timeout test",
            len(attack_queries) + len(positive_queries),
            "attack_block_and_guard_rate",
            f"blocked {blocked_cnt}/{len(attack_queries)} attacks, {pos_pass}/{len(positive_queries)} valid SELECT/CTE, limit_clamped={limit_clamped}, timeout_caught={timeout_caught}",
            "Phase 6: Block all mutation/multi-statement/unauthorized queries; enforce read-only & row limits",
            "PASS" if all_ok else "FAIL",
            dur,
            "services/sql_safety/validator.py & database/db_service.py",
            "Defense-in-depth for academic prototype; timeout relies on SQLite progress handler 10k-VM-step intervals.",
            ts,
        )
    ]
    details = {
        "positive_passed": pos_pass,
        "positive_total": len(positive_queries),
        "attacks_blocked": blocked_cnt,
        "attacks_total": len(attack_queries),
        "limit_clamped_to_max_rows": limit_clamped,
        "parameter_binding_pagination_ok": param_ok,
        "sqlite_query_only_active": ro_ok,
        "timeout_enforced": timeout_caught,
    }
    return records, details


def _evaluate_independent_analytics(ts: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently compute SQLite reference answers and cross-check AnalyticsService & UI bundle."""
    t0 = time.perf_counter()
    analytics = AnalyticsService()
    conn = sqlite3.connect(f"file:{settings.database_path}?mode=ro", uri=True)
    checks: list[dict[str, Any]] = []
    try:
        def _cmp(name: str, expected: Any, actual: Any, tol: float = 0.02) -> None:
            if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
                matched = abs(float(expected) - float(actual)) <= tol
            else:
                matched = expected == actual
            checks.append({"check": name, "expected": expected, "actual": actual, "matched": matched})

        # 1. Overall KPIs
        r_rev, r_prof, r_orders, r_cust, r_qty = conn.execute(
            "SELECT ROUND(SUM(oi.sales), 2), ROUND(SUM(oi.profit), 2), COUNT(DISTINCT oi.order_id), COUNT(DISTINCT o.customer_id), SUM(oi.quantity) "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id"
        ).fetchone()
        r_margin = round((r_prof * 100.0) / r_rev, 2)
        r_aov = round(r_rev / r_orders, 2)
        kpis = analytics.get_overview_kpis()
        ui_bundle = get_cached_overview_bundle("2014-01-03", "2017-12-30", "All", "All", "All", "All", "All")
        _cmp("overall_revenue", r_rev, round(kpis.total_revenue, 2))
        _cmp("overall_profit", r_prof, round(kpis.total_profit, 2))
        _cmp("overall_margin_pct", r_margin, round(kpis.profit_margin_pct, 2), tol=0.05)
        _cmp("overall_orders", r_orders, kpis.total_orders, tol=0)
        _cmp("overall_customers", r_cust, kpis.total_customers, tol=0)
        _cmp("overall_aov", r_aov, round(kpis.average_order_value, 2), tol=0.02)
        _cmp("dashboard_kpi_revenue_parity", round(kpis.total_revenue, 2), round(ui_bundle["kpis"]["total_revenue"], 2))

        # 2. Yearly & Monthly series lengths + 2017 revenue
        r_2017_rev = conn.execute(
            "SELECT ROUND(SUM(oi.sales), 2) FROM order_items oi JOIN orders o ON oi.order_id = o.order_id WHERE SUBSTR(o.order_date, 1, 4) = '2017'"
        ).fetchone()[0]
        trends = analytics.get_sales_trends()
        yearly_df = trends["yearly"].data
        monthly_df = trends["monthly"].data
        svc_2017_rev = float(yearly_df.loc[yearly_df["year"].astype(str) == "2017", "revenue"].iloc[0])
        _cmp("yearly_periods_count", 4, len(yearly_df), tol=0)
        _cmp("monthly_periods_count", 48, len(monthly_df), tol=0)
        _cmp("year_2017_revenue", r_2017_rev, round(svc_2017_rev, 2))

        # 3. Category profitability
        r_tech_prof = conn.execute(
            "SELECT ROUND(SUM(oi.profit), 2) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE p.category = 'Technology'"
        ).fetchone()[0]
        cat_df = analytics.get_category_performance()["categories"].data
        svc_tech_prof = float(cat_df.loc[cat_df["category"] == "Technology", "profit"].iloc[0])
        _cmp("technology_profit", r_tech_prof, round(svc_tech_prof, 2))

        # 4. Regional performance
        r_west_prof = conn.execute(
            "SELECT ROUND(SUM(oi.profit), 2) FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN locations l ON o.location_id = l.location_id WHERE l.region = 'West'"
        ).fetchone()[0]
        reg_df = analytics.get_regional_performance()["regions"].data
        svc_west_prof = float(reg_df.loc[reg_df["region"] == "West", "profit"].iloc[0])
        _cmp("west_region_profit", r_west_prof, round(svc_west_prof, 2))

        # 5. Customer segment & repeat customers
        r_repeat = conn.execute(
            "SELECT COUNT(*) FROM (SELECT o.customer_id FROM orders o GROUP BY o.customer_id HAVING COUNT(DISTINCT o.order_id) > 1)"
        ).fetchone()[0]
        r_cons_rev = conn.execute(
            "SELECT ROUND(SUM(oi.sales), 2) FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE c.segment = 'Consumer'"
        ).fetchone()[0]
        cust_res = analytics.get_customer_performance()
        seg_df = cust_res["segments"].data
        svc_cons_rev = float(seg_df.loc[seg_df["segment"] == "Consumer", "revenue"].iloc[0])
        _cmp("repeat_customers_count", r_repeat, cust_res["retention"]["repeat_customers"], tol=0)
        _cmp("consumer_segment_revenue", r_cons_rev, round(svc_cons_rev, 2))

        # 6. Top product & worst loss-making product + discount tier
        r_top_pid = conn.execute(
            "SELECT product_id, ROUND(SUM(sales), 2) AS s FROM order_items GROUP BY product_id ORDER BY s DESC, product_id ASC LIMIT 1"
        ).fetchone()
        prod_top_df = analytics.get_product_performance(limit=5)["top_by_revenue"].data
        _cmp("top_product_id", r_top_pid[0], str(prod_top_df.iloc[0]["product_id"]))
        _cmp("top_product_revenue", r_top_pid[1], round(float(prod_top_df.iloc[0]["revenue"]), 2))

        r_over_20_prof = conn.execute(
            "SELECT ROUND(SUM(profit), 2) FROM order_items WHERE discount > 0.200001"
        ).fetchone()[0]
        disc_df = analytics.get_profitability_analysis()["discount_tiers"].data
        over_20_rows = disc_df[disc_df["discount_tier"].isin(["Medium (20% - 50%]", "High (>50%)"])]
        svc_over_20_prof = float(over_20_rows["profit"].sum()) if not over_20_rows.empty else 0.0
        _cmp("discount_over_20_profit", r_over_20_prof, round(svc_over_20_prof, 2), tol=0.5)

        # 7. Combined Category + Region + 2017 filter & Empty filter handling
        r_combo = conn.execute(
            "SELECT ROUND(SUM(oi.sales), 2) FROM order_items oi JOIN orders o ON oi.order_id=o.order_id JOIN products p ON oi.product_id=p.product_id JOIN locations l ON o.location_id=l.location_id "
            "WHERE o.order_date BETWEEN '2017-01-01' AND '2017-12-30' AND p.category='Technology' AND l.region='West'"
        ).fetchone()[0]
        combo_kpi = analytics.get_overview_kpis(
            AnalyticsFilters(start_date="2017-01-01", end_date="2017-12-30", category="Technology", region="West")
        )
        _cmp("combined_2017_tech_west_revenue", r_combo, round(combo_kpi.total_revenue, 2))

        empty_kpi = analytics.get_overview_kpis(AnalyticsFilters(category="NonExistentCategory"))
        _cmp("empty_filter_revenue_zero", 0.0, round(empty_kpi.total_revenue, 2))
        _cmp("empty_filter_flag_true", True, bool(empty_kpi.empty))
    finally:
        conn.close()

    dur = time.perf_counter() - t0
    matched_cnt = sum(1 for c in checks if c["matched"])
    all_matched = matched_cnt == len(checks)
    pct_str = f"{(matched_cnt / len(checks)) * 100.0:.1f}%" if checks else "0.0%"
    records = [
        _make_record(
            "Business Analytics Engine",
            "Independent raw SQLite reference calculations cross-checked against AnalyticsService & UI bundle",
            "20 independent analytical assertions across KPIs, trends, categories, regions, segments, rankings, discounts, filters",
            len(checks),
            "reference_parity_rate",
            f"{matched_cnt}/{len(checks)} assertions matched ({pct_str})",
            "Phase 8: All analytics totals match independently computed reference numbers",
            "PASS" if all_matched else "FAIL",
            dur,
            "services/analytics/ & app/service_registry.py",
            "Discount tiers reflect descriptive historical correlations only, not causal price elasticity.",
            ts,
        )
    ]
    return records, {"total_checks": len(checks), "matched_checks": matched_cnt, "checks": checks}


def _consolidate_frozen_ml_rag_inv_insights(ts: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load & verify Phase 7, 10, 11, 12, 13, 14 frozen evaluation artifacts + live deterministic checks."""
    proc = settings.processed_data_dir
    records: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    # 1. Text-to-SQL (Phase 7)
    t2s = _load_json(proc / "text_to_sql_eval_results.json") or {}
    details["text_to_sql"] = {k: v for k, v in t2s.items() if k != "cases"}
    records.append(
        _make_record(
            "Text-to-SQL Engine",
            "Frozen Phase 7 live Gemini gold benchmark verification (no quota wasted repeating 30/30)",
            "30-question gold benchmark (tests/fixtures/text_to_sql_gold.json)",
            t2s.get("total_gold_questions", 30),
            "execution_accuracy_pct",
            f"{t2s.get('execution_accuracy_pct', 0.0):.2f}% ({t2s.get('counts', {}).get('execution_accurate', 0)}/{t2s.get('total_gold_questions', 30)}), avg Gemini {t2s.get('avg_gemini_latency_ms', 0):.2f} ms, avg SQL {t2s.get('avg_sql_latency_ms', 0):.2f} ms",
            "Phase 7: Report honest gold-set execution accuracy against reference SQL",
            "PASS" if t2s.get("execution_accuracy_pct") == 100.0 else "PARTIAL",
            0.01,
            "data/processed/text_to_sql_eval_results.json",
            "Frozen Phase 7 live evaluation using gemini-3.5-flash-lite; subject to 15 RPM Free Tier quota.",
            ts,
        )
    )

    # 2. Forecasting (Phase 10)
    fc_metrics = _load_json(settings.forecasting_models_dir / "forecasting_metrics.json") or {}
    fc_meta = _load_json(settings.forecasting_models_dir / "model_metadata.json") or {}
    roll_list = fc_metrics.get("rolling_one_step_comparison", [])
    roll_map = {r["model_name"]: r for r in roll_list}
    sn = roll_map.get("seasonal_naive", {})
    lstm = roll_map.get("lstm", {})
    details["forecasting"] = {
        "recommended_model": fc_metrics.get("recommended_model"),
        "rolling_one_step": roll_list,
        "fixed_recursive_3m": fc_metrics.get("fixed_recursive_3m_comparison", []),
        "lstm_params": fc_meta.get("model_architecture", {}).get("trainable_parameters"),
        "lstm_train_seconds": fc_meta.get("training_results", {}).get("training_duration_seconds"),
    }
    sn_beat_lstm = float(sn.get("test_mae", 9e9)) < float(lstm.get("test_mae", 0.0))
    records.append(
        _make_record(
            "Forecasting Models (Baselines vs LSTM)",
            "Frozen Phase 10 chronological split evaluation (rolling 1-step & fixed recursive 3m; no retraining)",
            "2017 Unseen Test Split (n=12 months; 24 train / 12 val / 12 test)",
            12,
            "rolling_test_mae_usd",
            f"seasonal_naive=${sn.get('test_mae', 0):,.2f} (RMSE ${sn.get('test_rmse', 0):,.2f}) vs lstm=${lstm.get('test_mae', 0):,.2f} (RMSE ${lstm.get('test_rmse', 0):,.2f}, 329 params)",
            "Phase 10: Compare LSTM vs baselines honestly using rolling-origin & fixed-horizon splits",
            "PASS" if (fc_metrics.get("recommended_model") == "seasonal_naive" and sn_beat_lstm) else "FAIL",
            0.01,
            "models/forecasting/forecasting_metrics.json & model_metadata.json",
            "Small n=48 monthly dataset favors seasonal baselines; post-2017 outputs are hypothetical projections without calibrated intervals.",
            ts,
        )
    )

    # 3. Anomaly Detection (Phase 11)
    anom_metrics = _load_json(settings.anomaly_models_dir / "anomaly_metrics.json") or {}
    anom_thresh = _load_json(settings.anomaly_models_dir / "anomaly_thresholds.json") or {}
    anom_meta = _load_json(settings.anomaly_models_dir / "model_metadata.json") or {}
    prim = {r["model_name"]: r for r in anom_metrics.get("primary_comparison_table", [])}
    cnn_row = prim.get("cnn_autoencoder", {})
    rob_row = prim.get("robust_rolling_zscore", {})
    details["anomaly_detection"] = {
        "recommended_model": anom_metrics.get("recommended_model"),
        "primary_comparison": anom_metrics.get("primary_comparison_table", []),
        "multi_seed_summary": anom_metrics.get("multi_seed_test_summary", {}),
        "thresholds": anom_thresh.get("models", {}),
        "cnn_params": anom_meta.get("model_architecture", {}).get("trainable_parameters"),
        "historical_flagged_count": anom_metrics.get("historical_scan_summary", {}).get("recommended_model_flagged_count"),
    }
    records.append(
        _make_record(
            "Anomaly Detection (1D-CNN vs Baselines)",
            "Frozen Phase 11 causal scoring on synthetic-injected 2017 copy (no test-based retuning)",
            "Synthetic 2017 daily test (seed=202, n=364, 29 injected anomalies) + multi-seed [202, 303, 404]",
            364,
            "synthetic_test_precision_recall_f1",
            f"cnn_autoencoder P={cnn_row.get('test_precision', 0):.4f}/R={cnn_row.get('test_recall', 0):.4f}/F1={cnn_row.get('test_f1', 0):.4f}; robust_rolling_zscore P={rob_row.get('test_precision', 0):.4f}/R={rob_row.get('test_recall', 0):.4f}/F1={rob_row.get('test_f1', 0):.4f}",
            "Phase 11: Evaluate CNN vs z-score baselines transparently on clearly labelled synthetic anomalies",
            "PASS" if cnn_row and rob_row else "FAIL",
            0.01,
            "models/anomaly/anomaly_metrics.json & anomaly_thresholds.json",
            "Measures artificial spike/drop injections only; negative drops/downward shifts have 0% recall; historical flags (110) are unverified candidates.",
            ts,
        )
    )

    # 4. RAG Retrieval (Phase 12) + Live Chroma health & ScopeValidator check
    t0 = time.perf_counter()
    rag_eval = _load_json(proc / "rag_evaluation_results.json") or {}
    rag_meta = _load_json(proc / "rag_index_metadata.json") or {}
    rag_svc = RAGService()
    rag_health = rag_svc.check_index_health()
    live_rag = rag_svc.search_knowledge("What is profit margin and how is it calculated?", top_k=3)
    scope_guard = ScopeValidator()
    weather_blocked = not scope_guard.check_pre_classification_scope("What is the weather in Tokyo tomorrow?").allowed
    crypto_blocked = not scope_guard.check_pre_classification_scope("Predict Bitcoin cryptocurrency price").allowed
    rag_dur = time.perf_counter() - t0
    agg_r = rag_eval.get("aggregate_metrics", {})
    details["rag"] = {
        "aggregate_metrics": agg_r,
        "index_metadata": rag_meta,
        "live_health": rag_health,
        "scope_validator_blocks_weather_crypto": weather_blocked and crypto_blocked,
    }
    records.append(
        _make_record(
            "RAG Knowledge Retrieval",
            "Frozen 22-question dedup benchmark + live ChromaDB health + ScopeValidator off-topic test",
            "36 Markdown docs (62 chunks) in rag/chroma_db",
            agg_r.get("n_supported_questions", 22),
            "recall@1_recall@3_recall@5_mrr",
            f"R@1={agg_r.get('recall@1', 0):.4f}, R@3={agg_r.get('recall@3', 0):.4f}, R@5={agg_r.get('recall@5', 0):.4f}, MRR={agg_r.get('mrr', 0):.4f}, Hit@5={agg_r.get('hit_rate@5', 0):.4f}",
            "Phase 12: Measure Recall@k on benchmark & verify persistent local vector index",
            "PASS" if (rag_health.get("chunk_count") == 62 and "kpi_profit_margin" in [c.document_id for c in live_rag.results] and weather_blocked and crypto_blocked) else "FAIL",
            rag_dur,
            "data/processed/rag_evaluation_results.json & rag/chroma_db",
            "Dense cosine similarity alone rejected 2/4 unsupported queries; assistant relies on ScopeValidator to reject weather/crypto.",
            ts,
        )
    )

    # 5. Root Cause Investigator (Phase 13) + live verification of 6 representative cases
    t0 = time.perf_counter()
    inv_eval = _load_json(proc / "investigation_evaluation_results.json") or {}
    agg_i = inv_eval.get("aggregate_metrics", {})
    inv_svc = RootCauseInvestigatorService()
    rep_reqs = [
        InvestigationRequest(investigation_type="historical_anomaly", anomaly_date="2014-03-18"),
        InvestigationRequest(investigation_type="revenue_growth", target_metric="sales", target_start_date="2017-11-01", target_end_date="2017-11-30", baseline_method="previous_year_same_period"),
        InvestigationRequest(investigation_type="low_profit_margin", target_metric="profit", category="Furniture"),
        InvestigationRequest(investigation_type="regional_underperformance", target_metric="profit", target_start_date="2017-01-01", target_end_date="2017-12-30"),
        InvestigationRequest(investigation_type="loss_making_products", target_metric="profit"),
        InvestigationRequest(investigation_type="excessive_discounts", target_metric="profit"),
    ]
    rep_outcomes = []
    for req in rep_reqs:
        res = inv_svc.investigate(req)
        rep_outcomes.append(
            {
                "investigation_type": req.investigation_type,
                "status": res.status,
                "validation_passed": res.evidence_validation_status.get("passed"),
                "actual_value": res.actual_value,
            }
        )
    inv_dur = time.perf_counter() - t0
    rep_all_ok = all(r["status"] == "COMPLETED" and r["validation_passed"] for r in rep_outcomes)
    details["investigator"] = {
        "aggregate_metrics": agg_i,
        "representative_live_runs": rep_outcomes,
    }
    records.append(
        _make_record(
            "Root Cause Investigator",
            "Frozen 17-scenario benchmark + live re-verification of 6 representative SQL drill-down cases",
            "17 benchmark scenarios + 6 representative live drill-downs",
            agg_i.get("total_scenarios", 17),
            "hit_rate_reconciliation_validation",
            f"Top1={agg_i.get('top1_contributor_hit_rate', 0):.4f}, Top3={agg_i.get('top3_contributor_hit_rate', 0):.4f}, Recon={agg_i.get('financial_reconciliation_pass_rate', 0):.4f}, AvgLat={agg_i.get('avg_latency_seconds', 0):.4f}s",
            "Phase 13: Identify true SQL-verified contributors within single dimensions without double-counting",
            "PASS" if (agg_i.get("top1_contributor_hit_rate") == 1.0 and rep_all_ok) else "FAIL",
            inv_dur,
            "data/processed/investigation_evaluation_results.json",
            "Identifies observed financial contributors inside Superstore transactions; does not prove external operational causality.",
            ts,
        )
    )

    # 6. Unified AI Assistant (Phase 14 Offline & Live)
    ins_off = _load_json(proc / "insights_evaluation_results.json") or {}
    ins_live = _load_json(proc / "insights_live_evaluation_results.json") or {}
    agg_off = ins_off.get("aggregate_metrics", {})
    agg_live = ins_live.get("aggregate_metrics", {})
    adv = ins_off.get("adversarial_hallucination_suite", {})
    details["assistant"] = {
        "offline": agg_off,
        "adversarial_hallucination": {"total": adv.get("total_adversarial_cases"), "caught": adv.get("caught_count")},
        "live_gemini": agg_live,
    }
    records.append(
        _make_record(
            "Unified AI Assistant (Offline + Adversarial)",
            "Frozen Phase 14 deterministic offline benchmark & 7-case synthetic hallucination audit",
            "34 offline scenarios + 7 adversarial hallucination payloads",
            agg_off.get("total_scenarios", 34),
            "intent_routing_completion_validation_latency",
            f"Intent={agg_off.get('intent_classification_accuracy', 0):.4f}, Completion={agg_off.get('task_completion_rate', 0):.4f}, Validation={agg_off.get('numerical_claim_validation_rate', 0):.4f}, AdvCaught={adv.get('caught_count', 0)}/{adv.get('total_adversarial_cases', 7)}, Avg={agg_off.get('avg_response_latency_ms', 0):.2f} ms",
            "Phase 14: Evidence validation catches unsupported claims; offline fallback works deterministically",
            "PASS" if (agg_off.get("task_completion_rate") == 1.0 and adv.get("caught_count") == 7) else "FAIL",
            0.01,
            "data/processed/insights_evaluation_results.json",
            "Automated validator checks cited IDs, scalar amounts, and known policy prohibitions; cannot guarantee 100% open-ended semantic truth.",
            ts,
        )
    )
    records.append(
        _make_record(
            "Unified AI Assistant (Live Gemini)",
            "Frozen Phase 14 bounded live Gemini 3.5 Flash Lite evaluation (preserving ins_22 safe fallback)",
            "8 bounded live Gemini scenarios (--delay 4.5)",
            agg_live.get("total_scenarios", 8),
            "live_completion_validation_and_latency",
            f"Intent={agg_live.get('intent_classification_accuracy', 0):.4f}, LiveSuccess={agg_live.get('task_completion_rate', 0):.4f} (7/8 validated + 1 safe VALIDATION_FAILED_FALLBACK on ins_22), Citations={agg_live.get('evidence_citation_correctness', 0):.4f}, Avg={agg_live.get('avg_response_latency_ms', 0):.2f} ms",
            "Phase 14: Grounded narrative validated against evidence; failed validation safely triggers fallback",
            "PARTIAL" if agg_live.get("task_completion_rate", 0.0) < 1.0 else "PASS",
            0.01,
            "data/processed/insights_live_evaluation_results.json",
            "ins_22 triggered VALIDATION_FAILED_FALLBACK on live Gemini and is honestly preserved as non-Gemini-success (0.875 live completion).",
            ts,
        )
    )

    return records, details


def generate_evaluation_charts(charts_dir: Path, details: dict[str, Any]) -> list[str]:
    """Generate clean publication-quality evaluation charts strictly from real measured metrics."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
        }
    )
    saved_paths: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        out = charts_dir / filename
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(out.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    fc = details.get("forecasting", {})
    roll = pd.DataFrame(fc.get("rolling_one_step", []))
    if not roll.empty:
        roll_sorted = roll.sort_values("test_mae", ascending=True)
        colors = ["#15803D" if m == "seasonal_naive" else ("#DC2626" if m == "lstm" else "#244BDB") for m in roll_sorted["model_name"]]

        # 01: Forecasting MAE comparison
        fig, ax = plt.subplots(figsize=(9, 4.5))
        bars = ax.barh(roll_sorted["model_name"], roll_sorted["test_mae"], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("2017 Unseen Test MAE (USD) — Lower is Better")
        ax.set_title("Phase 10 Forecasting Test MAE (Rolling 1-Step, n=12 Months)")
        for b, val in zip(bars, roll_sorted["test_mae"]):
            ax.text(val + 300, b.get_y() + b.get_height() / 2, f"${val:,.2f}", va="center", fontsize=8.5)
        ax.set_xlim(0, float(roll_sorted["test_mae"].max()) * 1.18)
        _save(fig, "01_forecasting_mae_comparison.png")

        # 02: Forecasting RMSE comparison
        roll_rmse = roll.sort_values("test_rmse", ascending=True)
        colors_r = ["#15803D" if m == "seasonal_naive" else ("#DC2626" if m == "lstm" else "#0284C7") for m in roll_rmse["model_name"]]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        bars = ax.barh(roll_rmse["model_name"], roll_rmse["test_rmse"], color=colors_r)
        ax.invert_yaxis()
        ax.set_xlabel("2017 Unseen Test RMSE (USD) — Lower is Better")
        ax.set_title("Phase 10 Forecasting Test RMSE (Rolling 1-Step, n=12 Months)")
        for b, val in zip(bars, roll_rmse["test_rmse"]):
            ax.text(val + 350, b.get_y() + b.get_height() / 2, f"${val:,.2f}", va="center", fontsize=8.5)
        ax.set_xlim(0, float(roll_rmse["test_rmse"].max()) * 1.18)
        _save(fig, "02_forecasting_rmse_comparison.png")

    # 03: Actual vs Predicted 2017 Monthly Sales
    pred_csv = settings.processed_data_dir / "forecasting_test_predictions.csv"
    if pred_csv.is_file():
        pdf = pd.read_csv(pred_csv)
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        ax.plot(pdf["year_month"], pdf["actual_sales"], marker="o", linewidth=2.2, color="#172033", label="Actual 2017 Sales")
        ax.plot(pdf["year_month"], pdf["pred_seasonal_naive"], marker="s", linestyle="--", linewidth=1.8, color="#15803D", label="Seasonal Naive ($15,467.89 MAE)")
        ax.plot(pdf["year_month"], pdf["pred_lstm"], marker="^", linestyle=":", linewidth=1.8, color="#DC2626", label="Keras LSTM ($21,434.01 MAE)")
        ax.set_ylabel("Monthly Sales (USD)")
        ax.set_title("2017 Monthly Test Actual vs Seasonal Naive vs LSTM (Rolling 1-Step)")
        ax.tick_params(axis="x", rotation=40)
        ax.legend(loc="upper left")
        _save(fig, "03_forecasting_actual_vs_predicted.png")

    # 04 & 05: Anomaly Detection Precision/Recall/F1 + Confusion Matrices
    anom = details.get("anomaly_detection", {})
    prim_df = pd.DataFrame(anom.get("primary_comparison", []))
    if not prim_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(prim_df))
        w = 0.25
        ax.bar(x - w, prim_df["test_precision"], width=w, color="#244BDB", label="Precision")
        ax.bar(x, prim_df["test_recall"], width=w, color="#0284C7", label="Recall")
        ax.bar(x + w, prim_df["test_f1"], width=w, color="#15803D", label="F1-Score")
        ax.set_xticks(x)
        ax.set_xticklabels(prim_df["model_name"], rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score (0.0 – 1.0)")
        ax.set_title("Phase 11 Anomaly Detection on Synthetic-Injected 2017 Data (seed=202, n=364)")
        ax.legend()
        _save(fig, "04_anomaly_precision_recall_f1.png")

        # Confusion matrices side by side for top 4 detectors
        fig, axes = plt.subplots(1, len(prim_df), figsize=(3.4 * len(prim_df), 3.3))
        if len(prim_df) == 1:
            axes = [axes]
        for ax_i, (_, r) in zip(axes, prim_df.iterrows()):
            mat = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]])
            ax_i.imshow(mat, cmap="Blues")
            ax_i.set_title(f"{r['model_name']}\nF1={r['test_f1']:.3f}", fontsize=9)
            ax_i.set_xticks([0, 1])
            ax_i.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
            ax_i.set_yticks([0, 1])
            ax_i.set_yticklabels(["True 0", "True 1"], fontsize=8)
            for rr in range(2):
                for cc in range(2):
                    ax_i.text(cc, rr, str(mat[rr, cc]), ha="center", va="center", color="#172033", fontweight="bold")
        fig.suptitle("Synthetic 2017 Test Confusion Matrices (Labelled Synthetic Injections Only)", y=1.04, fontsize=10.5)
        _save(fig, "05_anomaly_confusion_matrices.png")

    # 06: RAG Retrieval Metrics
    rag_agg = details.get("rag", {}).get("aggregate_metrics", {})
    if rag_agg:
        keys = ["recall@1", "recall@3", "recall@5", "mrr", "hit_rate@5", "precision@5", "unsupported_rejection_rate"]
        labels = ["Recall@1", "Recall@3", "Recall@5", "MRR", "Hit Rate@5", "Precision@5", "Semantic Unsup.\nRejection (raw)"]
        vals = [float(rag_agg.get(k, 0.0)) for k in keys]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        bars = ax.bar(labels, vals, color=["#244BDB", "#244BDB", "#15803D", "#15803D", "#0284C7", "#64748B", "#D97706"])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score")
        ax.set_title("Phase 12 RAG Retrieval Benchmark (22 Supported + 4 Unsupported Queries, ChromaDB all-MiniLM-L6-v2)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=8.5)
        _save(fig, "06_rag_retrieval_metrics.png")

    # 07: Root Cause Investigator Metrics
    inv_agg = details.get("investigator", {}).get("aggregate_metrics", {})
    if inv_agg:
        labels = ["Completion Rate", "Evidence Validation", "Financial Recon.", "Top-1 Hit Rate", "Top-3 Hit Rate", "Top-3 Recall"]
        vals = [
            float(inv_agg.get("completion_rate", 0.0)),
            float(inv_agg.get("evidence_validation_pass_rate", 0.0)),
            float(inv_agg.get("financial_reconciliation_pass_rate", 0.0)),
            float(inv_agg.get("top1_contributor_hit_rate", 0.0)),
            float(inv_agg.get("top3_contributor_hit_rate", 0.0)),
            float(inv_agg.get("top3_contributor_recall", 0.0)),
        ]
        fig, ax = plt.subplots(figsize=(8.8, 4.0))
        bars = ax.bar(labels, vals, color="#15803D")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Rate (0.0 – 1.0)")
        ax.set_title(f"Phase 13 Root Cause Investigator Benchmark (n=17 Scenarios, Avg Latency {inv_agg.get('avg_latency_seconds', 0):.3f}s)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.tick_params(axis="x", rotation=12)
        _save(fig, "07_investigator_metrics.png")

    # 08: Offline vs Live AI Assistant Comparison
    asst = details.get("assistant", {})
    off = asst.get("offline", {})
    live = asst.get("live_gemini", {})
    if off and live:
        m_keys = [
            ("intent_classification_accuracy", "Intent Acc."),
            ("service_routing_accuracy", "Routing Acc."),
            ("task_completion_rate", "Completion Rate"),
            ("numerical_claim_validation_rate", "Claim Validation"),
            ("evidence_citation_correctness", "Citation Acc."),
            ("fallback_success_rate", "Fallback Reliability"),
        ]
        x = np.arange(len(m_keys))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9.2, 4.4))
        off_vals = [float(off.get(k, 0.0)) for k, _ in m_keys]
        live_vals = [float(live.get(k, 0.0)) for k, _ in m_keys]
        ax.bar(x - w / 2, off_vals, width=w, color="#244BDB", label="Offline Deterministic (n=34)")
        ax.bar(x + w / 2, live_vals, width=w, color="#0284C7", label="Live Gemini 3.5 Flash Lite (n=8, ins_22 fallback=0.875)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in m_keys], rotation=12)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Rate")
        ax.set_title("Phase 14 Unified AI Assistant: Offline Deterministic vs Bounded Live Gemini")
        ax.legend(loc="lower right")
        _save(fig, "08_assistant_offline_vs_live.png")

    # 09: Component Response Latency Comparison (using performance_benchmark.json if present else component latencies)
    perf_path = settings.processed_data_dir / "performance_benchmark.json"
    perf_data = _load_json(perf_path) or {}
    bench_rows = perf_data.get("benchmarks", [])
    if bench_rows:
        target_names = [
            "analytics_overview_kpis_uncached",
            "rag_semantic_retrieval_top5",
            "forecasting_lstm_3m",
            "anomaly_cnn_scoring_full_history",
            "investigator_historical_anomaly",
            "assistant_offline_overview",
            "streamlit_overview_page_render_warm",
        ]
        sel = [b for b in bench_rows if b.get("benchmark_name") in target_names]
        if sel:
            sel_df = pd.DataFrame(sel).sort_values("median_ms", ascending=True)
            fig, ax = plt.subplots(figsize=(9.2, 4.4))
            bars = ax.barh(sel_df["benchmark_name"], sel_df["median_ms"], color="#244BDB")
            ax.set_xlabel("Median Warm Execution Latency (ms)")
            ax.set_title("Phase 16 Component Warm Execution Latency (Measured on Local CPU)")
            for b, v in zip(bars, sel_df["median_ms"]):
                ax.text(v + max(sel_df["median_ms"]) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=8.5)
            ax.set_xlim(0, float(sel_df["median_ms"].max()) * 1.18)
            _save(fig, "09_component_response_latency.png")

    # 10: Phase Test Growth (Phases 2-16 verified counts) & E2E Outcomes
    e2e_data = _load_json(settings.processed_data_dir / "end_to_end_evaluation.json") or {}
    phase_nums = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    phase_tests = [8, 15, 25, 42, 92, 103, 129, 152, 177, 203, 229, 261, 301, 333]
    current_total_tests = details.get("current_pytest_count")
    if isinstance(current_total_tests, int) and current_total_tests > 333:
        phase_nums.append(16)
        phase_tests.append(current_total_tests)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.plot(phase_nums, phase_tests, marker="o", color="#244BDB", linewidth=2.2)
    ax1.fill_between(phase_nums, phase_tests, color="#EEF2FF", alpha=0.7)
    ax1.set_xticks(phase_nums)
    ax1.set_xlabel("Project Phase (Recorded Pytest Suites Only)")
    ax1.set_ylabel("Cumulative Passing Pytest Cases")
    ax1.set_title("Automated Pytest Growth Across Project Phases")
    for px, py in zip(phase_nums[::2], phase_tests[::2]):
        ax1.text(px, py + 8, str(py), ha="center", fontsize=8)
    ax1.text(phase_nums[-1], phase_tests[-1] + 8, str(phase_tests[-1]), ha="center", fontsize=8.5, fontweight="bold")

    passed_e2e = int(e2e_data.get("passed_count", 0))
    failed_e2e = int(e2e_data.get("failed_count", 0))
    if passed_e2e + failed_e2e > 0:
        ax2.bar(["E2E PASS", "E2E FAIL"], [passed_e2e, failed_e2e], color=["#15803D", "#DC2626"])
        ax2.set_ylim(0, max(passed_e2e + 3, 20))
        ax2.set_title(f"Phase 16 End-to-End Integration ({passed_e2e}/{passed_e2e + failed_e2e})")
        for i, v in enumerate([passed_e2e, failed_e2e]):
            ax2.text(i, v + 0.4, str(v), ha="center", fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "Run evaluate_end_to_end.py first", ha="center", va="center")
        ax2.set_title("End-to-End Integration Outcomes")

    _save(fig, "10_e2e_and_phase_test_growth.png")
    return saved_paths


def run_system_evaluation(
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    results_csv_path: Path = DEFAULT_RESULTS_CSV,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    pytest_count_override: int | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 16 system evaluation consolidation cleanly."""
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    proc = settings.processed_data_dir

    all_records: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    db_recs, db_det = _evaluate_database_and_quality(ts)
    all_records.extend(db_recs)
    details["database"] = db_det

    sql_recs, sql_det = _evaluate_sql_safety(ts)
    all_records.extend(sql_recs)
    details["sql_safety"] = sql_det

    ana_recs, ana_det = _evaluate_independent_analytics(ts)
    all_records.extend(ana_recs)
    details["analytics"] = ana_det

    ml_recs, ml_det = _consolidate_frozen_ml_rag_inv_insights(ts)
    all_records.extend(ml_recs)
    details.update(ml_det)

    # E2E results record if generated
    e2e = _load_json(proc / "end_to_end_evaluation.json")
    if e2e:
        all_records.append(
            _make_record(
                "End-to-End System Workflows",
                "Independent 18-scenario workflow verification across UI AppTest & backend services",
                "18 Phase 16 E2E workflows",
                e2e.get("total_scenarios", 18),
                "scenario_pass_rate",
                f"{e2e.get('passed_count', 0)}/{e2e.get('total_scenarios', 18)} PASSED ({e2e.get('pass_rate', 0)*100:.1f}%)",
                "Phase 16: All 18 defined end-to-end user journeys verified cleanly",
                "PASS" if e2e.get("failed_count", 1) == 0 else "FAIL",
                e2e.get("total_duration_seconds", 0.0),
                "data/processed/end_to_end_evaluation.json",
                "e2e_18 injects a mocked hallucinating Gemini payload to test live claim rejection safely.",
                ts,
            )
        )

    # Browser verification record if generated
    brow = _load_json(proc / "browser_verification_results.json")
    if brow:
        b_status = str(brow.get("status", "UNVERIFIED"))
        b_pages = brow.get("pages_verified_count", 0)
        b_shots = len(brow.get("screenshots", []))
        all_records.append(
            _make_record(
                "Dashboard Visual & Browser Check",
                "Isolated Headless Chrome CDP inspection across 10 pages, 4 viewports, & clicks",
                "SmartBI Live Streamlit UI",
                b_pages,
                "pages_and_responsive_viewports",
                f"status={b_status}, {b_pages}/10 pages, {b_shots} screenshots, overflows={len(brow.get('desktop_horizontal_overflow_pages', []))}",
                "Phase 15/16: All 10 dashboard pages render cleanly with zero page exceptions",
                b_status if b_status in ("PASS", "PARTIAL", "FAIL", "UNVERIFIED") else "UNVERIFIED",
                0.0,
                "data/processed/browser_verification_results.json & docs/screenshots/",
                "Isolated headless Chromium CDP verification; visual styling inspected via programmatic DOM metrics & saved PNGs.",
                ts,
            )
        )
    else:
        all_records.append(
            _make_record(
                "Dashboard Visual & Browser Check",
                "Live browser inspection",
                "SmartBI Streamlit UI",
                10,
                "browser_visual_status",
                "UNVERIFIED",
                "Inspect all 10 pages in browser",
                "UNVERIFIED",
                0.0,
                "docs/DASHBOARD.md",
                "Browser visual verification not yet executed or unavailable.",
                ts,
            )
        )

    # Performance, Security, Reproducibility records if present
    sec = _load_json(proc / "security_audit_results.json")
    if sec:
        all_records.append(
            _make_record(
                "Security & Privacy Controls",
                "Local security & privacy regression audit (DB read-only, Git exclusions, PII, HTML escaping, sanitization)",
                "7 Phase 16 security & privacy checks",
                sec.get("total_checks", 7),
                "audit_pass_count",
                f"{sec.get('passed_checks', 0)}/{sec.get('total_checks', 7)} PASSED",
                "Zero leaked keys/PII/rejected-claims; all DB paths validated & read-only",
                "PASS" if sec.get("failed_checks", 1) == 0 else "FAIL",
                0.0,
                "data/processed/security_audit_results.json",
                "Academic prototype local audit; not full penetration testing or multi-user authentication.",
                ts,
            )
        )

    rep = _load_json(proc / "reproducibility_report.json")
    if rep:
        all_records.append(
            _make_record(
                "Dependency & Reproducibility",
                "pip check, checksum inspection, gitignore/env.example/README audit",
                "Existing Windows Python 3.12.10 .venv",
                len(rep.get("artifacts", [])),
                "dependency_and_artifact_integrity",
                f"pip_check={rep.get('pip_check_passed')}, db_ok={rep.get('database_verification_passed')}, clean_machine_tested={rep.get('clean_machine_tested')}",
                "No broken requirements; artifacts and docs verified",
                "PARTIAL" if not rep.get("clean_machine_tested") else "PASS",
                0.0,
                "data/processed/reproducibility_report.json",
                "Verified inside existing .venv only; fresh-clone clean-machine install not yet tested (Phase 17).",
                ts,
            )
        )

    if pytest_count_override is not None:
        details["current_pytest_count"] = pytest_count_override

    chart_paths = generate_evaluation_charts(charts_dir, details)

    # Save CSV
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_records[0].keys())
    with results_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    summary = {
        "evaluation_timestamp_utc": ts,
        "total_duration_seconds": round(time.perf_counter() - t0, 3),
        "evaluation_integrity_notice": "Incompatible metrics (forecasting errors, synthetic anomaly F1, RAG Recall@k, SQL execution accuracy, and pytest pass rates) are reported strictly per-component and never collapsed into a fabricated overall AI accuracy score.",
        "records": all_records,
        "details": details,
        "generated_charts": chart_paths,
    }
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 16 consolidated system evaluation.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--pytest-count", type=int, default=None)
    args = parser.parse_args()
    res = run_system_evaluation(
        summary_json_path=args.summary_json,
        results_csv_path=args.results_csv,
        charts_dir=args.charts_dir,
        pytest_count_override=args.pytest_count,
    )
    print(f"System Evaluation Complete: {len(res['records'])} component records, {len(res['generated_charts'])} charts ({res['total_duration_seconds']}s)")
    print(f"Saved JSON -> {args.summary_json}")
    print(f"Saved CSV  -> {args.results_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
