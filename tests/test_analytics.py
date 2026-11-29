"""Comprehensive unit and integration tests for Phase 8 Business Analytics Engine."""

from pathlib import Path
import sqlite3

import pytest

from database import DatabaseService, SQLValidationError
from scripts.load_database import DEFAULT_SCHEMA_PATH
from scripts.verify_database import verify_database
from services.analytics import (
    AnalyticsFilters,
    AnalyticsResult,
    AnalyticsService,
    KPISummary,
    build_where_clause,
    calculate_average_order_value,
    calculate_growth_rate,
    calculate_profit_margin,
    get_bottom_products_by_profit,
    get_category_performance,
    get_city_performance,
    get_customer_retention_summary,
    get_discount_profitability_analysis,
    get_extreme_performing_periods,
    get_loss_making_categories_and_subcategories,
    get_loss_making_products,
    get_monthly_trends,
    get_product_profit_margins,
    get_product_quantity_rankings,
    get_quarterly_trends,
    get_region_performance,
    get_segment_performance,
    get_state_performance,
    get_sub_category_performance,
    get_top_and_bottom_regions_or_states,
    get_top_customers_by_profit,
    get_top_customers_by_revenue,
    get_top_products_by_profit,
    get_top_products_by_revenue,
    get_yearly_trends,
)


@pytest.fixture(scope="module")
def db() -> DatabaseService:
    """Shared read-only DatabaseService connected to the project SQLite database."""
    return DatabaseService()


@pytest.fixture(scope="module")
def analytics(db: DatabaseService) -> AnalyticsService:
    """Shared AnalyticsService backed by the read-only DatabaseService."""
    return AnalyticsService(db_service=db)


def test_overall_kpis_match_verified_superstore_totals(
    analytics: AnalyticsService,
) -> None:
    """Case 1: Overall KPIs match verified AGENTS.md & DB totals."""
    kpis = analytics.get_overview_kpis()
    assert isinstance(kpis, KPISummary)
    assert not kpis.empty
    assert kpis.total_revenue == pytest.approx(2297200.86, abs=0.01)
    assert kpis.total_profit == pytest.approx(286397.02, abs=0.01)
    assert kpis.profit_margin_pct == pytest.approx(12.47, abs=0.05)
    assert kpis.total_orders == 5009
    assert kpis.total_customers == 793
    assert kpis.total_products_sold == 1862
    assert kpis.total_quantity == 37873


def test_profit_margin_and_aov_formulas() -> None:
    """Case 2 & 3: Pure KPI helper formulas handle normal and zero denominators."""
    assert calculate_profit_margin(286397.02, 2297200.86) == pytest.approx(12.47, abs=0.01)
    assert calculate_profit_margin(100.0, 0.0) == 0.0
    assert calculate_average_order_value(2297200.86, 5009) == pytest.approx(458.61, abs=0.01)
    assert calculate_average_order_value(100.0, 0) == 0.0


def test_growth_rate_zero_denominator_and_positive_negative() -> None:
    """Case 4: Growth rate handles positive, negative, and zero previous period."""
    assert calculate_growth_rate(150.0, 100.0) == 50.0
    assert calculate_growth_rate(80.0, 100.0) == -20.0
    assert calculate_growth_rate(100.0, 0.0) is None


def test_distinct_order_and_customer_counting(analytics: AnalyticsService) -> None:
    """Case 5: Distinct orders (5,009) and customers (793) are not inflated by 9,994 items."""
    kpis = analytics.get_overview_kpis()
    assert kpis.total_orders == 5009
    assert kpis.total_customers == 793
    assert kpis.average_order_value == pytest.approx(2297200.86 / 5009, abs=0.01)


def test_monthly_quarterly_yearly_trends_chronological_and_reconciled(
    db: DatabaseService,
) -> None:
    """Case 6, 7, 8: Monthly (48), quarterly (16), and yearly (4) series reconcile and sort cleanly."""
    monthly = get_monthly_trends(db)
    quarterly = get_quarterly_trends(db)
    yearly = get_yearly_trends(db)

    assert len(monthly.data) == 48
    assert len(quarterly.data) == 16
    assert len(yearly.data) == 4

    assert monthly.data["year_month"].is_monotonic_increasing
    assert quarterly.data["year_quarter"].is_monotonic_increasing
    assert yearly.data["year"].is_monotonic_increasing

    assert monthly.data["revenue"].sum() == pytest.approx(2297200.86, abs=0.10)
    assert quarterly.data["revenue"].sum() == pytest.approx(2297200.86, abs=0.10)
    assert yearly.data["revenue"].sum() == pytest.approx(2297200.86, abs=0.10)
    assert yearly.data["profit"].sum() == pytest.approx(286397.02, abs=0.10)


def test_growth_calculations_in_yearly_trends(db: DatabaseService) -> None:
    """Case 9: YoY growth in yearly trends is computed accurately and None for first year."""
    yearly = get_yearly_trends(db).data
    assert pd_isna_or_none(yearly.iloc[0]["revenue_growth_pct"])
    rev_2014 = float(yearly.iloc[0]["revenue"])
    rev_2015 = float(yearly.iloc[1]["revenue"])
    expected_2015_growth = round(((rev_2015 - rev_2014) / rev_2014) * 100.0, 2)
    assert float(yearly.iloc[1]["revenue_growth_pct"]) == pytest.approx(expected_2015_growth, abs=0.01)


def pd_isna_or_none(value: object) -> bool:
    """Return True if value is None or NaN."""
    import pandas as pd

    return value is None or bool(pd.isna(value))


def test_category_totals_and_contribution_reconcile(db: DatabaseService) -> None:
    """Case 10: Category revenue & shares reconcile with AGENTS.md."""
    cats = get_category_performance(db)
    df = cats.data.set_index("category")
    assert float(df.loc["Technology", "revenue"]) == pytest.approx(836154.03, abs=0.01)
    assert float(df.loc["Furniture", "revenue"]) == pytest.approx(741999.80, abs=0.01)
    assert float(df.loc["Office Supplies", "revenue"]) == pytest.approx(719047.03, abs=0.01)
    assert float(df["revenue"].sum()) == pytest.approx(2297200.86, abs=0.05)
    assert float(df["revenue_share_pct"].sum()) == pytest.approx(100.0, abs=0.1)


def test_sub_category_reconciliation_and_loss_makers(db: DatabaseService) -> None:
    """Case 11: Sub-categories reconcile with total and loss-makers match verified losses."""
    subs = get_sub_category_performance(db).data
    assert len(subs) == 17
    assert float(subs["revenue"].sum()) == pytest.approx(2297200.86, abs=0.10)
    assert float(subs["profit"].sum()) == pytest.approx(286397.02, abs=0.10)

    losses = get_loss_making_categories_and_subcategories(db)
    assert losses["categories"].empty
    loss_sub_df = losses["sub_categories"].data.set_index("sub_category")
    assert set(loss_sub_df.index) == {"Tables", "Bookcases", "Supplies"}
    assert float(loss_sub_df.loc["Tables", "profit"]) == pytest.approx(-17725.48, abs=0.05)
    assert float(loss_sub_df.loc["Bookcases", "profit"]) == pytest.approx(-3472.56, abs=0.05)
    assert float(loss_sub_df.loc["Supplies", "profit"]) == pytest.approx(-1189.10, abs=0.05)


def test_discount_profitability_tiers_reconcile(db: DatabaseService) -> None:
    """Case 12: Descriptive discount tiers sum to 9,994 items and total revenue/profit."""
    disc = get_discount_profitability_analysis(db).data
    assert int(disc["line_items"].sum()) == 9994
    assert float(disc["revenue"].sum()) == pytest.approx(2297200.86, abs=0.05)
    assert float(disc["profit"].sum()) == pytest.approx(286397.02, abs=0.05)


def test_extreme_performing_periods(db: DatabaseService) -> None:
    """Case 13: Highest and lowest monthly performing periods are returned cleanly."""
    ext = get_extreme_performing_periods(db, granularity="month")
    assert not ext["empty"]
    assert ext["highest_revenue"]["revenue"] >= ext["lowest_revenue"]["revenue"]
    assert ext["highest_profit"]["profit"] >= ext["lowest_profit"]["profit"]


def test_product_rankings_and_canonical_id_grouping(db: DatabaseService) -> None:
    """Case 14: Product rankings group by product_id and match top revenue product."""
    top_rev = get_top_products_by_revenue(db, limit=5).data
    assert len(top_rev) == 5
    assert top_rev.iloc[0]["product_id"] == "TEC-CO-10004722"
    assert float(top_rev.iloc[0]["revenue"]) == pytest.approx(61599.82, abs=0.01)

    top_prof = get_top_products_by_profit(db, limit=5).data
    assert len(top_prof) == 5
    assert float(top_prof.iloc[0]["profit"]) >= float(top_prof.iloc[1]["profit"])

    qty = get_product_quantity_rankings(db, limit=5).data
    assert len(qty) == 5
    assert int(qty.iloc[0]["quantity"]) >= int(qty.iloc[1]["quantity"])

    margins = get_product_profit_margins(db, limit=5, min_revenue=500.0).data
    assert len(margins) == 5
    assert float(margins.iloc[0]["profit_margin_pct"]) >= float(margins.iloc[1]["profit_margin_pct"])


def test_loss_making_and_bottom_products_detection(db: DatabaseService) -> None:
    """Case 15: Bottom profit & loss-making products detect negative-profit items accurately."""
    bottom = get_bottom_products_by_profit(db, limit=5).data
    assert len(bottom) == 5
    assert float(bottom.iloc[0]["profit"]) < 0
    assert float(bottom.iloc[0]["profit"]) <= float(bottom.iloc[1]["profit"])

    losses = get_loss_making_products(db, limit=500).data
    assert not losses.empty
    assert (losses["profit"] < 0).all()


def test_deterministic_product_tie_breaking_on_temp_db(tmp_path: Path) -> None:
    """Case 16: Equal-revenue products sort deterministically by product_id ASC."""
    temp_db = tmp_path / "tie_break.db"
    conn = sqlite3.connect(temp_db)
    conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.execute("INSERT INTO customers VALUES ('C1', 'Alice', 'Consumer')")
    conn.execute("INSERT INTO locations VALUES (1, 'United States', 'Austin', 'Texas', '78701', 'Central')")
    conn.execute("INSERT INTO products VALUES ('P-B', 'Technology', 'Phones', 'Phone B')")
    conn.execute("INSERT INTO products VALUES ('P-A', 'Technology', 'Phones', 'Phone A')")
    conn.execute("INSERT INTO orders VALUES ('O1', '2017-01-01', '2017-01-02', 'Standard Class', 'C1', 1)")
    conn.execute("INSERT INTO order_items VALUES (1, 'O1', 'P-B', 'Phone B', 100.0, 1, 0.0, 20.0)")
    conn.execute("INSERT INTO order_items VALUES (2, 'O1', 'P-A', 'Phone A', 100.0, 1, 0.0, 20.0)")
    conn.commit()
    conn.close()

    temp_service = DatabaseService(db_path=temp_db)
    res = get_top_products_by_revenue(temp_service, limit=2).data
    assert list(res["product_id"]) == ["P-A", "P-B"]


def test_customer_segment_and_top_customers(db: DatabaseService) -> None:
    """Case 17: Customer segments reconcile to total customers, orders, sales, and profit."""
    seg_df = get_segment_performance(db).data
    assert int(seg_df["unique_customers"].sum()) == 793
    assert int(seg_df["order_count"].sum()) == 5009
    assert float(seg_df["revenue"].sum()) == pytest.approx(2297200.86, abs=0.05)
    assert float(seg_df["profit"].sum()) == pytest.approx(286397.02, abs=0.05)

    top_cust_rev = get_top_customers_by_revenue(db, limit=5).data
    assert top_cust_rev.iloc[0]["customer_name"] == "Sean Miller"
    top_cust_prof = get_top_customers_by_profit(db, limit=5).data
    assert len(top_cust_prof) == 5


def test_repeat_customer_uses_distinct_orders_not_line_items(tmp_path: Path) -> None:
    """Case 18: Customer with 1 order and 3 line items is NOT counted as a repeat customer."""
    temp_db = tmp_path / "repeat_test.db"
    conn = sqlite3.connect(temp_db)
    conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.execute("INSERT INTO customers VALUES ('C1', 'Single Order Multi Items', 'Consumer')")
    conn.execute("INSERT INTO customers VALUES ('C2', 'Repeat Buyer', 'Corporate')")
    conn.execute("INSERT INTO locations VALUES (1, 'United States', 'Austin', 'Texas', '78701', 'Central')")
    conn.execute("INSERT INTO products VALUES ('P1', 'Technology', 'Phones', 'Phone')")
    conn.execute("INSERT INTO orders VALUES ('O1', '2017-01-01', '2017-01-02', 'Standard Class', 'C1', 1)")
    conn.execute("INSERT INTO orders VALUES ('O2', '2017-01-05', '2017-01-06', 'Standard Class', 'C2', 1)")
    conn.execute("INSERT INTO orders VALUES ('O3', '2017-02-05', '2017-02-06', 'Standard Class', 'C2', 1)")
    # C1 has 3 line items in 1 order -> NOT repeat; C2 has 2 distinct orders -> repeat
    conn.execute("INSERT INTO order_items VALUES (1, 'O1', 'P1', 'Phone', 100.0, 1, 0.0, 10.0)")
    conn.execute("INSERT INTO order_items VALUES (2, 'O1', 'P1', 'Phone', 100.0, 1, 0.0, 10.0)")
    conn.execute("INSERT INTO order_items VALUES (3, 'O1', 'P1', 'Phone', 100.0, 1, 0.0, 10.0)")
    conn.execute("INSERT INTO order_items VALUES (4, 'O2', 'P1', 'Phone', 200.0, 1, 0.0, 20.0)")
    conn.execute("INSERT INTO order_items VALUES (5, 'O3', 'P1', 'Phone', 300.0, 1, 0.0, 30.0)")
    conn.commit()
    conn.close()

    retention = get_customer_retention_summary(DatabaseService(db_path=temp_db))
    assert retention["unique_customers"] == 2
    assert retention["repeat_customers"] == 1
    assert retention["repeat_customer_pct"] == 50.0
    assert retention["avg_orders_per_customer"] == 1.5


def test_regional_state_and_city_analytics_avoid_city_collision(db: DatabaseService) -> None:
    """Case 19: Regional totals reconcile and cities group by (city, state, region)."""
    reg = get_region_performance(db).data.set_index("region")
    assert float(reg.loc["West", "profit"]) == pytest.approx(108418.45, abs=0.05)
    assert float(reg["revenue"].sum()) == pytest.approx(2297200.86, abs=0.05)
    assert float(reg["profit"].sum()) == pytest.approx(286397.02, abs=0.05)

    states = get_state_performance(db).data
    assert float(states["revenue"].sum()) == pytest.approx(2297200.86, abs=0.25)

    tb = get_top_and_bottom_regions_or_states(db, level="state", limit=3, metric="profit")
    assert tb["top"].data.iloc[0]["state"] == "California"
    assert tb["bottom"].data.iloc[0]["state"] == "Texas"

    cities = get_city_performance(db, limit=100).data
    # Same-named cities in different states (e.g. Springfield) remain distinct rows
    springfields = cities[cities["city"] == "Springfield"]
    if len(springfields) > 1:
        assert springfields["state"].nunique() == len(springfields)


def test_individual_and_combined_filters(analytics: AnalyticsService) -> None:
    """Case 20 & 21: Date, category, and combined filters work consistently across services."""
    f_2017 = AnalyticsFilters(start_date="2017-01-01", end_date="2017-12-31")
    kpi_2017 = analytics.get_overview_kpis(filters=f_2017)
    assert kpi_2017.total_revenue == pytest.approx(733215.26, abs=0.05)
    assert kpi_2017.total_profit == pytest.approx(93439.27, abs=0.05)

    f_combo = AnalyticsFilters(
        start_date="2017-01-01",
        end_date="2017-12-31",
        category="Technology",
        region="West",
    )
    kpi_combo = analytics.get_overview_kpis(filters=f_combo)
    cat_combo = analytics.get_category_performance(filters=f_combo)["categories"].data
    assert len(cat_combo) == 1
    assert cat_combo.iloc[0]["category"] == "Technology"
    assert float(cat_combo.iloc[0]["revenue"]) == pytest.approx(kpi_combo.total_revenue, abs=0.01)


def test_filter_date_validation_rejects_invalid_ranges() -> None:
    """Case 22: Invalid ISO date strings and start_date > end_date raise ValueError."""
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        AnalyticsFilters(start_date="01/01/2017")
    with pytest.raises(ValueError, match="cannot be after"):
        AnalyticsFilters(start_date="2017-12-31", end_date="2017-01-01")


def test_empty_filtered_dataset_handled_gracefully(analytics: AnalyticsService) -> None:
    """Case 23: Empty filter scope returns zeroed KPIs and empty DataFrames without crashing."""
    empty_filters = AnalyticsFilters(start_date="2025-01-01", end_date="2025-12-31")
    kpis = analytics.get_overview_kpis(filters=empty_filters)
    trends = analytics.get_sales_trends(filters=empty_filters)
    cust = analytics.get_customer_performance(filters=empty_filters)

    assert kpis.empty is True
    assert kpis.total_revenue == 0.0
    assert kpis.total_orders == 0
    assert kpis.average_order_value == 0.0
    assert kpis.revenue_growth_pct is None
    assert trends["monthly"].empty is True
    assert trends["extremes"]["empty"] is True
    assert cust["retention"]["empty"] is True


def test_parameterized_filter_injection_is_harmless(analytics: AnalyticsService) -> None:
    """Case 24: SQL injection payload inside filter value is bound safely as a literal."""
    malicious_filter = AnalyticsFilters(category="Technology' OR '1'='1")
    where_sql, params = build_where_clause(malicious_filter)
    assert "Technology' OR '1'='1" not in where_sql
    assert params == ["Technology' OR '1'='1"]

    kpis = analytics.get_overview_kpis(filters=malicious_filter)
    assert kpis.empty is True
    assert kpis.total_revenue == 0.0


def test_analytics_does_not_bypass_database_service_validation(db: DatabaseService) -> None:
    """Case 25: Parameterized DatabaseService still blocks unsafe SQL."""
    with pytest.raises(SQLValidationError):
        db.execute_query("DELETE FROM orders WHERE order_id = ?", params=["CA-2016-152156"])


def test_analytics_runs_without_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case 26: AnalyticsService is completely independent of Gemini API credentials."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    service = AnalyticsService()
    kpis = service.get_overview_kpis()
    options = service.get_filter_options()

    assert kpis.total_revenue == pytest.approx(2297200.86, abs=0.01)
    assert options["categories"] == ["Furniture", "Office Supplies", "Technology"]
    assert options["min_order_date"] == "2014-01-03"
    assert options["max_order_date"] == "2017-12-30"


def test_analytics_result_metadata_and_database_integrity(
    analytics: AnalyticsService,
) -> None:
    """Case 27: AnalyticsResult includes metadata and preserves DB integrity."""
    res = analytics.get_category_performance()["categories"]
    assert isinstance(res, AnalyticsResult)
    assert res.row_count == 3
    assert res.execution_time_ms >= 0.0
    assert res.truncated is False
    assert res.validated_sql is not None

    report = verify_database()
    assert report.passed, f"Database integrity failed: {report.failures}"


def test_profitability_analysis_and_quarterly_trends_via_service(
    analytics: AnalyticsService,
) -> None:
    """Case 28: AnalyticsService profitability analysis and quarterly trends work cleanly."""
    prof = analytics.get_profitability_analysis()
    assert set(prof.keys()) == {
        "discount_tiers",
        "loss_making_categories",
        "loss_making_sub_categories",
    }
    assert prof["discount_tiers"].row_count == 4
    assert prof["loss_making_categories"].empty
    assert prof["loss_making_sub_categories"].row_count == 3

    trends = analytics.get_sales_trends()
    q_df = trends["quarterly"].data
    assert len(q_df) == 16
    assert pd_isna_or_none(q_df.iloc[0]["revenue_growth_pct"])
    assert not pd_isna_or_none(q_df.iloc[1]["revenue_growth_pct"])


def test_invalid_ranking_limits_rejected_cleanly(db: DatabaseService) -> None:
    """Case 29: Non-positive or boolean ranking limits raise ValueError."""
    for bad_limit in (0, -3, True):
        with pytest.raises(ValueError, match="positive integer"):
            get_top_products_by_revenue(db, limit=bad_limit)
        with pytest.raises(ValueError, match="positive integer"):
            get_top_customers_by_revenue(db, limit=bad_limit)
        with pytest.raises(ValueError, match="positive integer"):
            get_city_performance(db, limit=bad_limit)


def test_bounded_period_without_prior_data_returns_none_growth(
    analytics: AnalyticsService,
) -> None:
    """Case 30: Bounded date range at dataset start returns None growth cleanly."""
    first_month = AnalyticsFilters(start_date="2014-01-01", end_date="2014-01-31")
    kpis = analytics.get_overview_kpis(filters=first_month)
    assert not kpis.empty
    assert kpis.revenue_growth_pct is None
    assert kpis.profit_growth_pct is None
    assert "No baseline transactions" in (kpis.comparison_note or "")
