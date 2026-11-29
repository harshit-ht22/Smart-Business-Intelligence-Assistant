"""Unit and integration tests for Phase 13 Root Cause Investigator."""

from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from database.db_service import DatabaseService
from services.analytics.filters import AnalyticsFilters
from services.investigator import (
    INVESTIGATION_TYPES,
    EvidenceRecord,
    EvidenceValidator,
    InvestigationPlan,
    InvestigationPlanner,
    InvestigationRequest,
    RootCauseInvestigatorService,
    build_baseline_summary,
    compare_ratio_metric_by_group,
    compute_additive_contributions,
    count_calendar_days,
    count_same_weekday_calendar_days,
    decompose_revenue_orders_aov,
    evaluate_investigator_benchmark,
    evaluate_scenario_hits,
    generate_investigation_charts,
    rank_dimension_contributors,
    summarize_discount_profitability,
)
from services.investigator.drilldown import DrillDownService


def _create_isolated_superstore_db(db_path: Path) -> None:
    """Create a minimal normalized SQLite Superstore schema for deterministic unit tests."""
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE customers (customer_id TEXT PRIMARY KEY, customer_name TEXT, segment TEXT);
        CREATE TABLE locations (location_id INTEGER PRIMARY KEY, country TEXT, city TEXT, state TEXT, postal_code TEXT, region TEXT);
        CREATE TABLE products (product_id TEXT PRIMARY KEY, category TEXT, sub_category TEXT, product_name TEXT);
        CREATE TABLE orders (order_id TEXT PRIMARY KEY, order_date TEXT, ship_date TEXT, ship_mode TEXT, customer_id TEXT, location_id INTEGER);
        CREATE TABLE order_items (
            row_id INTEGER PRIMARY KEY,
            order_id TEXT,
            product_id TEXT,
            product_name TEXT,
            sales REAL,
            quantity INTEGER,
            discount REAL,
            profit REAL
        );
        INSERT INTO customers VALUES ('C1', 'Hidden Customer PII', 'Corporate');
        INSERT INTO locations VALUES (1, 'United States', 'Austin', 'Texas', '78701', 'Central');
        INSERT INTO orders VALUES ('O_BASE', '2020-01-10', '2020-01-12', 'Standard Class', 'C1', 1);
        INSERT INTO orders VALUES ('O_TGT', '2020-02-10', '2020-02-12', 'Standard Class', 'C1', 1);
        """
    )
    # Insert 12 distinct products across 2 periods to exercise keyset pagination at small max_rows
    for i in range(1, 13):
        pid = f"P_{i:03d}"
        pname = f"Test Product {i:03d}"
        conn.execute(
            "INSERT INTO products VALUES (?, 'Technology', 'Machines', ?)",
            (pid, pname),
        )
        conn.execute(
            "INSERT INTO order_items VALUES (?, 'O_BASE', ?, ?, ?, 1, 0.0, ?)",
            (i, pid, pname, 100.0 + i, 10.0),
        )
        conn.execute(
            "INSERT INTO order_items VALUES (?, 'O_TGT', ?, ?, ?, 2, 0.1, ?)",
            (100 + i, pid, pname, 200.0 + i * 2, 20.0),
        )
    conn.commit()
    conn.close()


@pytest.fixture(scope="module")
def investigator() -> RootCauseInvestigatorService:
    """Shared offline investigator service reusing local SQLite, CNN metadata, and ChromaDB."""
    return RootCauseInvestigatorService()


def test_planner_supports_all_10_workflows() -> None:
    planner = InvestigationPlanner()
    assert len(INVESTIGATION_TYPES) == 10
    for inv_type in INVESTIGATION_TYPES:
        req = InvestigationRequest(
            investigation_type=inv_type,
            target_metric="sales" if "profit" not in inv_type else "profit",
            anomaly_date="2016-10-02" if inv_type in ("sales_spike", "sales_drop", "historical_anomaly") else None,
            target_start_date="2017-01-01" if inv_type not in ("sales_spike", "sales_drop", "historical_anomaly") else None,
            target_end_date="2017-12-30" if inv_type not in ("sales_spike", "sales_drop", "historical_anomaly") else None,
        )
        plan = planner.create_plan(req)
        assert plan.investigation_type == inv_type
        assert plan.comparison_start_date <= plan.comparison_end_date
        assert len(plan.rag_queries) >= 2


def test_planner_rejects_invalid_workflow_metric_dates_and_bounds() -> None:
    planner = InvestigationPlanner()
    with pytest.raises(ValueError, match="Unsupported investigation_type"):
        planner.create_plan(InvestigationRequest(investigation_type="hack_db"))
    with pytest.raises(ValueError, match="Unsupported target_metric"):
        planner.create_plan(InvestigationRequest(investigation_type="revenue_growth", target_metric="clicks"))
    with pytest.raises(ValueError, match="valid ISO YYYY-MM-DD"):
        planner.create_plan(InvestigationRequest(investigation_type="historical_anomaly", anomaly_date="18-03-2014"))
    with pytest.raises(ValueError, match="cannot be after end date"):
        planner.create_plan(
            InvestigationRequest(
                investigation_type="revenue_growth",
                target_start_date="2017-05-10",
                target_end_date="2017-05-01",
            )
        )
    with pytest.raises(ValueError, match="budget limits"):
        planner.create_plan(InvestigationRequest(investigation_type="revenue_growth", max_queries=0))


def test_planner_leap_year_shift_feb_29() -> None:
    planner = InvestigationPlanner()
    plan = planner.create_plan(
        InvestigationRequest(
            investigation_type="revenue_growth",
            target_start_date="2016-02-29",
            target_end_date="2016-02-29",
            baseline_method="previous_year_same_period",
        )
    )
    assert plan.comparison_start_date == "2015-02-28"
    assert plan.comparison_end_date == "2015-02-28"


def test_planner_prior_year_fallback_when_insufficient_history() -> None:
    planner = InvestigationPlanner()
    plan = planner.create_plan(
        InvestigationRequest(
            investigation_type="revenue_growth",
            target_start_date="2014-03-18",
            target_end_date="2014-03-18",
            baseline_method="previous_year_same_period",
        )
    )
    assert plan.baseline_method == "trailing_28d_average"
    assert plan.comparison_end_date == "2014-03-17"
    assert any("trailing average" in w for w in plan.warnings)


def test_planner_rejects_early_2014_zero_history_for_causal_baseline() -> None:
    planner = InvestigationPlanner()
    with pytest.raises(ValueError, match="Insufficient prior history"):
        planner.create_plan(
            InvestigationRequest(
                investigation_type="historical_anomaly",
                anomaly_date="2014-01-03",
                baseline_method="same_weekday_historical_average",
            )
        )


def test_calendar_days_and_same_weekday_counting() -> None:
    assert count_calendar_days("2014-03-18", "2014-03-18") == 1
    assert count_calendar_days("2014-01-03", "2014-03-17") == 74
    # Strictly before Tuesday 2014-03-18: Tuesdays between 2014-01-03 and 2014-03-17 = 10
    assert count_same_weekday_calendar_days("2014-01-03", "2014-03-17", "2014-03-18") == 10


def test_baseline_summary_preserves_zero_sales_days_and_scales_cleanly() -> None:
    plan = InvestigationPlan(
        investigation_id="inv_test",
        investigation_type="historical_anomaly",
        target_metric="sales",
        target_start_date="2014-03-18",
        target_end_date="2014-03-18",
        baseline_method="same_weekday_historical_average",
        comparison_start_date="2014-01-03",
        comparison_end_date="2014-03-17",
        dimensions=("category",),
        required_evidence=("category",),
        rag_queries=("sales spike",),
        rag_categories=("investigation_guidelines",),
        filters_applied={},
        limits={"max_queries": 45},
    )
    summary = build_baseline_summary(
        plan,
        baseline_raw_totals={"sales": 3682.628, "profit": 510.1445, "quantity": 106.0, "unique_orders": 16.0, "avg_discount": 0.14},
        observed_active_days=9,
    )
    assert summary.baseline_days == 10
    assert summary.zero_sales_days == 1
    assert summary.scale_factor == pytest.approx(0.1)
    assert summary.scaled_baseline_totals["sales"] == pytest.approx(368.2628, abs=1e-4)
    assert any("zero-transaction days" in lim for lim in summary.limitations)


def test_drilldown_executes_parameterized_read_only_sql(tmp_path: Path) -> None:
    db_file = tmp_path / "mini.db"
    _create_isolated_superstore_db(db_file)
    db = DatabaseService(db_path=db_file, max_rows=50)
    drill = DrillDownService(db)
    refs: list[dict] = []
    totals = drill.fetch_period_totals(
        AnalyticsFilters(start_date="2020-02-01", end_date="2020-02-28"),
        executed_refs=refs,
        tag="target_totals",
    )
    assert totals["line_items"] == 12.0
    assert totals["sales"] == pytest.approx(sum(200.0 + i * 2 for i in range(1, 13)))
    assert len(refs) == 1
    assert "SELECT" in refs[0]["validated_sql"].upper()


def test_drilldown_keyset_pagination_avoids_truncation_small_max_rows(tmp_path: Path) -> None:
    db_file = tmp_path / "mini.db"
    _create_isolated_superstore_db(db_file)
    # Force tiny SQL_MAX_ROWS=5 across 12 distinct products to prove lossless keyset pagination
    db = DatabaseService(db_path=db_file, max_rows=5)
    drill = DrillDownService(db)
    refs: list[dict] = []
    df, truncated = drill.fetch_dimension_breakdown(
        "product",
        AnalyticsFilters(start_date="2020-02-01", end_date="2020-02-28"),
        executed_refs=refs,
        tag="target_product",
    )
    assert truncated is False
    assert len(df) == 12
    assert len(refs) == 3  # 5 + 5 + 2 rows cleanly paginated
    assert df["sales"].sum() == pytest.approx(sum(200.0 + i * 2 for i in range(1, 13)))


def test_drilldown_product_keyset_covers_all_2017_skus_full_dataset() -> None:
    drill = DrillDownService()
    refs: list[dict] = []
    df, truncated = drill.fetch_dimension_breakdown(
        "product",
        AnalyticsFilters(start_date="2017-01-01", end_date="2017-12-30"),
        executed_refs=refs,
        tag="prod_2017",
    )
    assert truncated is False
    assert len(df) > 1000
    assert df["sales"].sum() == pytest.approx(733215.2552, abs=0.05)


def test_drilldown_budget_guard_stops_exceeding_max_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "mini.db"
    _create_isolated_superstore_db(db_file)
    db = DatabaseService(db_path=db_file, max_rows=5)
    drill = DrillDownService(db)
    refs: list[dict] = []
    with pytest.raises(RuntimeError, match="query budget exceeded"):
        drill.fetch_dimension_breakdown(
            "product",
            AnalyticsFilters(start_date="2020-02-01", end_date="2020-02-28"),
            executed_refs=refs,
            tag="target_product",
            max_queries=2,
        )


def test_additive_contribution_reconciles_single_period_and_offsetting_groups() -> None:
    target_df = pd.DataFrame(
        [
            {"group_id": "A", "group_label": "A", "sales": 150.0},
            {"group_id": "B", "group_label": "B", "sales": 40.0},
        ]
    )
    base_df = pd.DataFrame(
        [
            {"group_id": "B", "group_label": "B", "sales": 100.0},
            {"group_id": "C", "group_label": "C", "sales": 20.0},
        ]
    )
    contrib_df, summary = compute_additive_contributions(
        target_df=target_df,
        baseline_df=base_df,
        metric="sales",
        dimension="category",
        total_target=190.0,
        total_baseline=120.0,
        baseline_scale_factor=1.0,
    )
    assert summary["reconciled"] is True
    assert summary["has_offsetting_factors"] is True
    assert abs(summary["unreconciled_residual"]) < 1e-6
    assert set(contrib_df["group_id"]) == {"A", "B", "C"}


def test_order_aov_bennet_decomposition_exact_zero_residual() -> None:
    dec = decompose_revenue_orders_aov(
        target_orders=3,
        target_revenue=28106.72,
        baseline_orders=1.6,
        baseline_revenue=368.2628,
    )
    assert dec["reconciled"] is True
    assert abs(dec["residual"]) < 1e-3
    assert dec["order_volume_contribution"] + dec["aov_contribution"] == pytest.approx(
        28106.72 - 368.2628, abs=0.02
    )


def test_order_aov_decomposition_zero_baseline_orders_edge_case() -> None:
    dec = decompose_revenue_orders_aov(target_orders=5, target_revenue=1000.0, baseline_orders=0, baseline_revenue=0.0)
    assert dec["reconciled"] is True
    assert dec["order_volume_contribution"] == pytest.approx(1000.0)
    assert dec["aov_contribution"] == pytest.approx(0.0)


def test_ratio_metric_comparison_keeps_pct_none_and_computes_diff() -> None:
    t_df = pd.DataFrame([{"group_id": "East", "group_label": "East", "sales": 100.0, "profit": 25.0, "profit_margin_pct": 25.0}])
    b_df = pd.DataFrame([{"group_id": "East", "group_label": "East", "sales": 100.0, "profit": 15.0, "profit_margin_pct": 15.0}])
    out = compare_ratio_metric_by_group(t_df, b_df, "profit_margin_pct", "region")
    assert out.iloc[0]["contribution_abs"] == pytest.approx(10.0)
    assert pd.isna(out.iloc[0]["contribution_pct"])


def test_discount_profitability_band_summary_descriptive_only() -> None:
    t_df = pd.DataFrame(
        [
            {"group_id": "No Discount (0%)", "sales": 500.0, "profit": 150.0, "profit_margin_pct": 30.0, "line_items": 5, "loss_line_items": 0},
            {"group_id": "Deep (>40%)", "sales": 200.0, "profit": -100.0, "profit_margin_pct": -50.0, "line_items": 2, "loss_line_items": 2},
        ]
    )
    b_df = pd.DataFrame(
        [{"group_id": "No Discount (0%)", "sales": 400.0, "profit": 120.0, "profit_margin_pct": 30.0, "line_items": 4, "loss_line_items": 0}]
    )
    summary = summarize_discount_profitability(t_df, b_df, {"avg_discount": 0.2, "loss_line_items": 2, "line_items": 7}, {"avg_discount": 0.1})
    assert summary["target_loss_line_items"] == 2
    assert "descriptive" in summary["interpretation_note"].lower()


def test_ranking_strictly_single_dimension_never_sums_across_dimensions() -> None:
    contrib_df = pd.DataFrame(
        [
            {"dimension": "region", "group_id": "South", "group_label": "South", "target_value": 240.0, "baseline_value": 10.0, "contribution_abs": 230.0, "contribution_pct": 92.0, "direction": "positive_driver"},
            {"dimension": "region", "group_id": "West", "group_label": "West", "target_value": 45.0, "baseline_value": 25.0, "contribution_abs": 20.0, "contribution_pct": 8.0, "direction": "positive_driver"},
        ]
    )
    ranked, evs = rank_dimension_contributors(
        contrib_df, "region", "sales", "2014-03-18", "2014-01-03..2014-03-17", "target_region", overall_diff=250.0, max_factors=5
    )
    assert ranked[0].group_id == "South"
    assert ranked[0].contributor_role == "Primary observed contributor"
    assert evs[0].evidence_id == "ev_region_South"


def test_ranking_prioritizes_negative_loss_contributors() -> None:
    contrib_df = pd.DataFrame(
        [
            {"dimension": "sub_category", "group_id": "Copiers", "group_label": "Copiers", "target_value": 10000.0, "baseline_value": 5000.0, "contribution_abs": 5000.0, "contribution_pct": None, "direction": "positive_driver"},
            {"dimension": "sub_category", "group_id": "Tables", "group_label": "Tables", "target_value": -8140.69, "baseline_value": -2942.85, "contribution_abs": -5197.84, "contribution_pct": None, "direction": "negative_driver"},
        ]
    )
    ranked, _ = rank_dimension_contributors(
        contrib_df, "sub_category", "profit", "2017", "2016", "target_sub_category", overall_diff=1000.0, max_factors=2, prioritize_negative=True
    )
    assert ranked[0].group_id == "Tables"
    assert "loss" in ranked[0].contributor_role.lower()


def test_evidence_validator_catches_truncation_residual_and_orphan_sql() -> None:
    plan = InvestigationPlanner().create_plan(
        InvestigationRequest(investigation_type="revenue_growth", target_start_date="2017-01-01", target_end_date="2017-12-30")
    )
    validator = EvidenceValidator(analytics_service=None)
    orphan_ev = EvidenceRecord(
        evidence_id="ev_bad",
        metric="sales",
        target_period="2017",
        comparison_period="2016",
        dimension="category",
        group_id="Tech",
        actual_value=100.0,
        baseline_value=50.0,
        difference=50.0,
        pct_change=100.0,
        sql_reference="missing_sql_tag",
        data_source="sqlite",
    )
    res = validator.validate_and_record(
        plan=plan,
        actual_totals={"sales": 100.0, "profit": 10.0, "unique_orders": 2.0, "profit_margin_pct": 10.0, "average_order_value": 50.0},
        baseline_scaled_totals={"sales": 50.0},
        contribution_summaries=[{"dimension": "category", "metric": "sales", "reconciled": False, "unreconciled_residual": 12.5}],
        decomposition={"reconciled": False, "residual": 5.0},
        truncation_flags={"target_product": True},
        sql_refs=[{"query_tag": "target_totals"}],
        records=[orphan_ev],
    )
    assert res["passed"] is False
    assert len(res["failed_reasons"]) == 4


def test_investigator_runs_completely_offline_without_gemini_key(monkeypatch: pytest.MonkeyPatch, investigator: RootCauseInvestigatorService) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = investigator.investigate_anomaly("2014-03-18")
    assert res.status == "COMPLETED"
    assert res.evidence_validation_status["passed"] is True


def test_investigate_anomaly_2014_03_18_verified_drivers_and_cnn_meta(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_anomaly("2014-03-18")
    assert res.status == "COMPLETED"
    assert res.actual_value == pytest.approx(28106.72, abs=0.05)
    assert res.anomaly_context["applicable"] is True
    assert res.anomaly_context["detector_model"] == "cnn_autoencoder"
    assert res.anomaly_context["anomaly_score"] == pytest.approx(0.678313, abs=1e-4)
    assert res.ranked_contributors["category"][0]["group_id"] == "Technology"
    assert res.ranked_contributors["sub_category"][0]["group_id"] == "Machines"
    assert res.ranked_contributors["region"][0]["group_id"] == "South"
    assert res.ranked_contributors["product"][0]["group_id"] == "TEC-MA-10002412"
    assert res.decomposition["reconciled"] is True


def test_investigate_anomaly_2016_10_02_verified_copiers_central(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_anomaly("2016-10-02")
    assert res.status == "COMPLETED"
    assert res.actual_value == pytest.approx(18452.97, abs=0.05)
    assert res.ranked_contributors["sub_category"][0]["group_id"] == "Copiers"
    assert res.ranked_contributors["region"][0]["group_id"] == "Central"
    assert res.ranked_contributors["product"][0]["group_id"] == "TEC-CO-10004722"


def test_investigate_anomaly_2017_03_23_verified_copiers_west(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_anomaly("2017-03-23")
    assert res.status == "COMPLETED"
    assert res.actual_value == pytest.approx(14816.07, abs=0.05)
    assert res.ranked_contributors["sub_category"][0]["group_id"] == "Copiers"
    assert res.ranked_contributors["region"][0]["group_id"] == "West"


def test_investigate_revenue_growth_yoy_2017_vs_2016(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_revenue_change(
        "2017-01-01",
        "2017-12-30",
        comparison_start_date="2016-01-01",
        comparison_end_date="2016-12-31",
    )
    assert res.status == "COMPLETED"
    assert res.actual_value == pytest.approx(733215.26, abs=0.05)
    assert res.baseline_value == pytest.approx(605876.61, abs=0.05)
    assert res.ranked_contributors["category"][0]["group_id"] == "Office Supplies"
    assert res.ranked_contributors["region"][0]["group_id"] == "West"
    assert res.evidence_validation_status["passed"] is True


def test_investigate_category_furniture_profitability_tables_loss(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_category(category="Furniture", target_metric="profit")
    assert res.status == "COMPLETED"
    assert res.ranked_contributors["sub_category"][0]["group_id"] == "Tables"


def test_investigate_region_profitability_lowest_region_central(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_region(target_metric="profit")
    assert res.status == "COMPLETED"
    assert res.ranked_contributors["region"][0]["group_id"] == "Central"


def test_investigate_loss_making_products_2017_top_loss_sku(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate(
        InvestigationRequest(
            investigation_type="loss_making_products",
            target_metric="profit",
            target_start_date="2017-01-01",
            target_end_date="2017-12-30",
        )
    )
    assert res.status == "COMPLETED"
    assert res.ranked_contributors["product"][0]["group_id"] == "TEC-MA-10004125"


def test_investigate_discounts_2017_audit(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_discounts(target_start_date="2017-01-01", target_end_date="2017-12-30")
    assert res.status == "COMPLETED"
    assert len(res.discount_analysis.get("bands", [])) >= 3
    assert res.ranked_contributors["sub_category"][0]["group_id"] == "Tables"


def test_investigate_future_slice_returns_insufficient_data(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate(
        InvestigationRequest(
            investigation_type="revenue_growth",
            target_metric="sales",
            target_start_date="2025-01-01",
            target_end_date="2025-01-31",
            comparison_start_date="2017-01-01",
            comparison_end_date="2017-01-31",
        )
    )
    assert res.status == "INSUFFICIENT_DATA"


def test_investigate_zero_baseline_date_returns_insufficient_data(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate(
        InvestigationRequest(
            investigation_type="sales_spike",
            target_metric="sales",
            anomaly_date="2014-01-08",
            comparison_start_date="2014-01-01",
            comparison_end_date="2014-01-01",
            baseline_method="explicit",
        )
    )
    assert res.status == "INSUFFICIENT_DATA"


def test_investigator_rag_attribution_and_no_customer_pii_in_export(investigator: RootCauseInvestigatorService) -> None:
    res = investigator.investigate_anomaly("2014-03-18")
    assert len(res.retrieved_knowledge_sources) >= 2
    assert all(src["source_path"].startswith("rag/knowledge_base/") for src in res.retrieved_knowledge_sources)
    serialized = str(res.to_dict())
    assert "customer_name" not in serialized


def test_benchmark_evaluation_subset_and_chart_generation(tmp_path: Path, investigator: RootCauseInvestigatorService) -> None:
    sample_scenarios = [
        {
            "scenario_id": "t1",
            "description": "2014-03-18 check",
            "expected_status": "COMPLETED",
            "expected_dimension": "category",
            "expected_top_groups": ["Technology"],
            "request": {"investigation_type": "historical_anomaly", "anomaly_date": "2014-03-18"},
        },
        {
            "scenario_id": "t2",
            "description": "Future empty slice",
            "expected_status": "INSUFFICIENT_DATA",
            "request": {
                "investigation_type": "revenue_growth",
                "target_start_date": "2025-01-01",
                "target_end_date": "2025-01-31",
                "comparison_start_date": "2017-01-01",
                "comparison_end_date": "2017-01-31",
            },
        },
    ]
    report = evaluate_investigator_benchmark(investigator, sample_scenarios)
    assert report["aggregate_metrics"]["completion_rate"] == 1.0
    assert report["aggregate_metrics"]["top1_contributor_hit_rate"] == 1.0

    r_anom = investigator.investigate_anomaly("2014-03-18")
    r_yoy = investigator.investigate_revenue_change("2017-01-01", "2017-12-30")
    charts = generate_investigation_charts(r_anom, r_yoy, tmp_path)
    assert len(charts) == 2
    assert all(p.is_file() and p.stat().st_size > 1000 for p in charts)
    hit = evaluate_scenario_hits("category", ["Technology"], ["Technology", "Furniture"])
    assert hit["top1_hit"] == 1.0
