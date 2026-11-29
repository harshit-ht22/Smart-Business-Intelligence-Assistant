"""Core deterministic business KPI calculations (Phase 8)."""

from database.db_service import DatabaseService
from services.analytics.filters import (
    STANDARD_JOIN_FROM,
    AnalyticsFilters,
    build_previous_period_filters,
    build_where_clause,
    execute_filtered_query,
)
from services.analytics.models import KPISummary


def calculate_profit_margin(profit: float, revenue: float) -> float:
    """Calculate profit margin percentage safely, returning 0.0 when revenue is zero."""
    if revenue == 0:
        return 0.0
    return round((profit / revenue) * 100.0, 2)


def calculate_average_order_value(revenue: float, unique_orders: int) -> float:
    """Calculate average order value safely, returning 0.0 when orders are zero."""
    if unique_orders <= 0:
        return 0.0
    return round(revenue / unique_orders, 2)


def calculate_growth_rate(current: float, previous: float) -> float | None:
    """Calculate percentage growth rate, returning None if previous period is zero."""
    if previous == 0:
        return None
    return round(((current - previous) / previous) * 100.0, 2)


def _fetch_totals_for_filters(
    db: DatabaseService,
    filters: AnalyticsFilters | None,
) -> tuple[float, float, int, int, int, int, float, float]:
    """Fetch aggregate revenue, profit, counts, and execution time in one SQL query."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        ROUND(COALESCE(SUM(oi.sales), 0.0), 2) AS total_revenue,
        ROUND(COALESCE(SUM(oi.profit), 0.0), 2) AS total_profit,
        COUNT(DISTINCT oi.order_id) AS total_orders,
        COUNT(DISTINCT o.customer_id) AS total_customers,
        COUNT(DISTINCT oi.product_id) AS total_products_sold,
        COALESCE(SUM(oi.quantity), 0) AS total_quantity,
        ROUND(COALESCE(AVG(oi.discount), 0.0), 4) AS avg_discount
    {STANDARD_JOIN_FROM}
    {where_sql}
    """
    res, _, _ = execute_filtered_query(db, sql, filters=filters)
    row = res.rows[0]
    return (
        float(row[0] or 0.0),
        float(row[1] or 0.0),
        int(row[2] or 0),
        int(row[3] or 0),
        int(row[4] or 0),
        int(row[5] or 0),
        float(row[6] or 0.0),
        res.execution_time_ms,
    )


def fetch_kpi_summary(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> KPISummary:
    """Compute core business KPIs and period-over-period growth for the filter scope."""
    active = filters or AnalyticsFilters()
    (
        revenue,
        profit,
        orders,
        customers,
        products_sold,
        quantity,
        avg_discount,
        exec_ms,
    ) = _fetch_totals_for_filters(db, active)

    empty = orders == 0
    margin = calculate_profit_margin(profit, revenue)
    aov = calculate_average_order_value(revenue, orders)

    revenue_growth: float | None = None
    profit_growth: float | None = None
    comparison_note: str | None = None

    if not empty:
        prev_filters, bounded_note = build_previous_period_filters(active)
        if prev_filters is not None:
            prev_rev, prev_prof, prev_orders, *_ = _fetch_totals_for_filters(db, prev_filters)
            if prev_orders > 0:
                revenue_growth = calculate_growth_rate(revenue, prev_rev)
                profit_growth = calculate_growth_rate(profit, prev_prof)
                comparison_note = bounded_note
            else:
                comparison_note = f"No baseline transactions in preceding period ({bounded_note})."
        else:
            # No explicit date window: compare latest two years present in filtered data.
            where_sql, _ = build_where_clause(active)
            yearly_sql = f"""
            SELECT
                strftime('%Y', o.order_date) AS year,
                ROUND(SUM(oi.sales), 2) AS revenue,
                ROUND(SUM(oi.profit), 2) AS profit
            {STANDARD_JOIN_FROM}
            {where_sql}
            GROUP BY year
            ORDER BY year DESC
            LIMIT 2
            """
            yr_res, _, _ = execute_filtered_query(db, yearly_sql, filters=active)
            if len(yr_res.rows) == 2:
                curr_yr, curr_rev, curr_prof = yr_res.rows[0]
                prev_yr, prev_rev, prev_prof = yr_res.rows[1]
                revenue_growth = calculate_growth_rate(float(curr_rev), float(prev_rev))
                profit_growth = calculate_growth_rate(float(curr_prof), float(prev_prof))
                comparison_note = f"Latest year {curr_yr} vs {prev_yr}"
            else:
                comparison_note = "Single period available; growth rate requires at least two periods."

    return KPISummary(
        total_revenue=revenue,
        total_profit=profit,
        profit_margin_pct=margin,
        total_orders=orders,
        total_customers=customers,
        total_products_sold=products_sold,
        total_quantity=quantity,
        average_order_value=aov,
        average_line_item_discount=avg_discount,
        revenue_growth_pct=revenue_growth,
        profit_growth_pct=profit_growth,
        comparison_note=comparison_note,
        applied_filters=active.to_dict(),
        analysis_period=(active.start_date, active.end_date),
        execution_time_ms=exec_ms,
        empty=empty,
    )
