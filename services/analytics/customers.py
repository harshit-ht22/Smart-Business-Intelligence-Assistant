"""Customer and segment analytics using distinct order and customer counts (Phase 8)."""

from typing import Any

from database.db_service import DatabaseService
from services.analytics.filters import (
    STANDARD_JOIN_FROM,
    AnalyticsFilters,
    build_where_clause,
    execute_filtered_query,
)
from services.analytics.models import AnalyticsResult


def _validate_limit(limit: int) -> int:
    """Validate positive integer ranking limit."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    return limit


def _query_customer_ranking(
    db: DatabaseService,
    order_by_clause: str,
    limit: int,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Run parameterized customer ranking grouped by customer_id."""
    safe_limit = _validate_limit(limit)
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        c.customer_id,
        c.customer_name,
        c.segment,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY c.customer_id, c.customer_name, c.segment
    ORDER BY {order_by_clause}, c.customer_id ASC
    LIMIT {safe_limit}
    """
    res, applied_filters, period = execute_filtered_query(
        db, sql, filters=filters
    )
    return AnalyticsResult.from_dataframe(
        df=res.to_dataframe(),
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_top_customers_by_revenue(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top N customers ranked by total revenue."""
    return _query_customer_ranking(db, "revenue DESC", limit=limit, filters=filters)


def get_top_customers_by_profit(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top N customers ranked by total profit."""
    return _query_customer_ranking(db, "profit DESC", limit=limit, filters=filters)


def get_segment_performance(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return revenue, profit, unique customers, and per-customer averages by segment."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        c.segment,
        COUNT(DISTINCT c.customer_id) AS unique_customers,
        COUNT(DISTINCT o.order_id) AS order_count,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        ROUND(SUM(oi.sales) / NULLIF(COUNT(DISTINCT c.customer_id), 0), 2) AS avg_revenue_per_customer,
        ROUND(
            CAST(COUNT(DISTINCT o.order_id) AS REAL) / NULLIF(COUNT(DISTINCT c.customer_id), 0),
            2
        ) AS avg_orders_per_customer
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY c.segment
    ORDER BY revenue DESC, c.segment ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    return AnalyticsResult.from_dataframe(
        df=res.to_dataframe(),
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_customer_retention_summary(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> dict[str, Any]:
    """Compute repeat customers (>1 distinct order in period), repeat rate, and averages."""
    active = filters or AnalyticsFilters()
    where_sql, _ = build_where_clause(active)
    sql = f"""
    WITH customer_orders AS (
        SELECT
            c.customer_id,
            COUNT(DISTINCT o.order_id) AS distinct_orders,
            SUM(oi.sales) AS customer_sales
        {STANDARD_JOIN_FROM}
        {where_sql}
        GROUP BY c.customer_id
    )
    SELECT
        COUNT(*) AS unique_customers,
        COALESCE(SUM(CASE WHEN distinct_orders > 1 THEN 1 ELSE 0 END), 0) AS repeat_customers,
        ROUND(
            COALESCE(SUM(CASE WHEN distinct_orders > 1 THEN 1 ELSE 0 END), 0) * 100.0
            / NULLIF(COUNT(*), 0),
            2
        ) AS repeat_customer_pct,
        ROUND(COALESCE(SUM(customer_sales) / NULLIF(COUNT(*), 0), 0.0), 2) AS avg_revenue_per_customer,
        ROUND(COALESCE(SUM(distinct_orders) * 1.0 / NULLIF(COUNT(*), 0), 0.0), 2) AS avg_orders_per_customer
    FROM customer_orders
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=active)
    row = res.rows[0]
    unique_customers = int(row[0] or 0)
    return {
        "unique_customers": unique_customers,
        "repeat_customers": int(row[1] or 0),
        "repeat_customer_pct": float(row[2] or 0.0),
        "avg_revenue_per_customer": float(row[3] or 0.0),
        "avg_orders_per_customer": float(row[4] or 0.0),
        "applied_filters": applied_filters,
        "analysis_period": period,
        "execution_time_ms": res.execution_time_ms,
        "empty": unique_customers == 0,
    }
