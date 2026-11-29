"""Business analytics engine demonstration and reference SQL verification (Phase 8)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import DatabaseService  # noqa: E402
from services.analytics import AnalyticsFilters, AnalyticsService  # noqa: E402


def main() -> int:
    """Demonstrate all 10 analytics capabilities and verify against reference SQL."""
    db = DatabaseService()
    analytics = AnalyticsService(db_service=db)

    print("=== 1. OVERALL BUSINESS KPI SUMMARY ===")
    kpis = analytics.get_overview_kpis()
    print(f"Total Revenue       : ${kpis.total_revenue:,.2f}")
    print(f"Total Profit        : ${kpis.total_profit:,.2f}")
    print(f"Profit Margin       : {kpis.profit_margin_pct:.2f}%")
    print(f"Unique Orders       : {kpis.total_orders:,}")
    print(f"Unique Customers    : {kpis.total_customers:,}")
    print(f"Unique Products     : {kpis.total_products_sold:,}")
    print(f"Total Quantity      : {kpis.total_quantity:,}")
    print(f"Average Order Value : ${kpis.average_order_value:,.2f}")
    print(f"Avg Discount        : {kpis.average_line_item_discount:.4f}")
    print(
        f"Growth ({kpis.comparison_note}): "
        f"Rev={kpis.revenue_growth_pct}%, Profit={kpis.profit_growth_pct}%"
    )

    print("\n=== 2. CATEGORY-WISE PERFORMANCE ===")
    cats = analytics.get_category_performance()
    print(cats["categories"].data.to_string(index=False))

    print("\n=== 3. YEARLY & SAMPLE MONTHLY TRENDS ===")
    trends = analytics.get_sales_trends()
    print("-- Yearly Trends --")
    print(trends["yearly"].data.to_string(index=False))
    print("\n-- Monthly Trends (First 6 and Last 6 of 48 months) --")
    monthly_df = trends["monthly"].data
    print(monthly_df.head(6).to_string(index=False))
    print("...")
    print(monthly_df.tail(6).to_string(index=False))
    print("Extremes:", trends["extremes"])

    print("\n=== 4. TOP 5 PRODUCTS BY REVENUE ===")
    prods = analytics.get_product_performance(limit=5)
    print(prods["top_by_revenue"].data.to_string(index=False))

    print("\n=== 5. LOSS-MAKING SUB-CATEGORIES ===")
    print(cats["loss_making_sub_categories"].data.to_string(index=False))

    print("\n=== 6. REGIONAL PERFORMANCE ===")
    regions = analytics.get_regional_performance(limit=5)
    print(regions["regions"].data.to_string(index=False))

    print("\n=== 7. CUSTOMER SEGMENT PERFORMANCE & RETENTION ===")
    cust = analytics.get_customer_performance(limit=5)
    print(cust["segments"].data.to_string(index=False))
    print("Retention Summary:", cust["retention"])

    print("\n=== 8. FILTERED ANALYTICS FOR 2017 ===")
    filters_2017 = AnalyticsFilters(start_date="2017-01-01", end_date="2017-12-31")
    kpis_2017 = analytics.get_overview_kpis(filters=filters_2017)
    print(
        f"2017 -> Revenue=${kpis_2017.total_revenue:,.2f}, Profit=${kpis_2017.total_profit:,.2f}, "
        f"Orders={kpis_2017.total_orders:,}, YoY Rev Growth={kpis_2017.revenue_growth_pct}%"
    )

    print("\n=== 9. COMBINED FILTER (2017 + Technology + West) ===")
    combo_filters = AnalyticsFilters(
        start_date="2017-01-01",
        end_date="2017-12-31",
        category="Technology",
        region="West",
    )
    combo_kpis = analytics.get_overview_kpis(filters=combo_filters)
    print(
        f"2017 Technology West -> Revenue=${combo_kpis.total_revenue:,.2f}, "
        f"Profit=${combo_kpis.total_profit:,.2f}, Orders={combo_kpis.total_orders:,}, "
        f"Margin={combo_kpis.profit_margin_pct:.2f}%"
    )

    print("\n=== 10. EMPTY-RESULT HANDLING (Future Date Range 2025) ===")
    empty_filters = AnalyticsFilters(start_date="2025-01-01", end_date="2025-12-31")
    empty_kpis = analytics.get_overview_kpis(filters=empty_filters)
    empty_trends = analytics.get_sales_trends(filters=empty_filters)
    print(
        f"2025 Empty -> empty={empty_kpis.empty}, revenue=${empty_kpis.total_revenue:.2f}, "
        f"monthly_rows={empty_trends['monthly'].row_count}"
    )

    print("\n=== INDEPENDENT REFERENCE SQL CROSS-CHECK ===")
    ref_row = db.execute_query(
        """
        SELECT
            ROUND(SUM(sales), 2),
            ROUND(SUM(profit), 2),
            COUNT(DISTINCT order_id),
            SUM(quantity)
        FROM order_items
        """
    ).rows[0]
    assert abs(kpis.total_revenue - ref_row[0]) <= 0.01
    assert abs(kpis.total_profit - ref_row[1]) <= 0.01
    assert kpis.total_orders == ref_row[2]
    assert kpis.total_quantity == ref_row[3]
    print("Reference SQL cross-check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
