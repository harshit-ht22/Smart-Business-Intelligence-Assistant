"""Product-level business analytics respecting canonical product_id grouping (Phase 8)."""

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


def _query_product_ranking(
    db: DatabaseService,
    order_by_clause: str,
    limit: int,
    filters: AnalyticsFilters | None = None,
    having_clause: str = "",
    having_params: list[float] | None = None,
) -> AnalyticsResult:
    """Run a parameterized product summary grouped by product_id with canonical product_name."""
    safe_limit = _validate_limit(limit)
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        p.product_id,
        p.product_name,
        p.category,
        p.sub_category,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        SUM(oi.quantity) AS quantity,
        COUNT(DISTINCT o.order_id) AS order_count
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY p.product_id, p.product_name, p.category, p.sub_category
    {having_clause}
    ORDER BY {order_by_clause}, p.product_id ASC
    LIMIT {safe_limit}
    """
    extra = list(having_params or [])
    res, applied_filters, period = execute_filtered_query(
        db, sql, filters=filters, extra_params=extra if extra else None
    )
    return AnalyticsResult.from_dataframe(
        df=res.to_dataframe(),
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_top_products_by_revenue(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top N products ranked by total revenue."""
    return _query_product_ranking(db, "revenue DESC", limit=limit, filters=filters)


def get_top_products_by_profit(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top N products ranked by total profit."""
    return _query_product_ranking(db, "profit DESC", limit=limit, filters=filters)


def get_bottom_products_by_profit(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return bottom N products ranked by lowest total profit."""
    return _query_product_ranking(db, "profit ASC", limit=limit, filters=filters)


def get_loss_making_products(
    db: DatabaseService,
    limit: int = 100,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return products with negative total profit sorted from worst loss upward."""
    return _query_product_ranking(
        db,
        order_by_clause="profit ASC",
        limit=limit,
        filters=filters,
        having_clause="HAVING ROUND(SUM(oi.profit), 2) < 0",
    )


def get_product_quantity_rankings(
    db: DatabaseService,
    limit: int = 10,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top N products ranked by total units sold."""
    return _query_product_ranking(db, "quantity DESC", limit=limit, filters=filters)


def get_product_profit_margins(
    db: DatabaseService,
    limit: int = 20,
    min_revenue: float = 0.0,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return products ranked by profit margin percentage above optional min_revenue."""
    return _query_product_ranking(
        db,
        order_by_clause="profit_margin_pct DESC",
        limit=limit,
        filters=filters,
        having_clause="HAVING SUM(oi.sales) > ?",
        having_params=[float(min_revenue)],
    )
