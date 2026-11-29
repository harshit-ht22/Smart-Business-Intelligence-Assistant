"""Geographic analytics over order_items -> orders -> locations (Phase 8)."""

import pandas as pd

from database.db_service import DatabaseService
from services.analytics.filters import (
    STANDARD_JOIN_FROM,
    AnalyticsFilters,
    build_where_clause,
    execute_filtered_query,
)
from services.analytics.models import AnalyticsResult


def _add_share_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Attach revenue_share_pct column safely without dividing by zero."""
    if df.empty:
        df["revenue_share_pct"] = pd.Series(dtype="float64")
        return df
    total = float(df["revenue"].sum())
    df["revenue_share_pct"] = 0.0 if total == 0 else (df["revenue"] / total * 100.0).round(2)
    return df


def get_region_performance(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return revenue, profit, profit margin, and share percentage by region."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        l.region,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        COUNT(DISTINCT o.customer_id) AS unique_customers
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY l.region
    ORDER BY revenue DESC, l.region ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_share_pct(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_state_performance(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return revenue, profit, profit margin, and share percentage by US state."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        l.state,
        l.region,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY l.state, l.region
    ORDER BY revenue DESC, l.state ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_share_pct(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_city_performance(
    db: DatabaseService,
    limit: int = 20,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return top cities by revenue, grouped by (city, state, region) to avoid collisions."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")

    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        l.city,
        l.state,
        l.region,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY l.city, l.state, l.region
    ORDER BY revenue DESC, l.city ASC, l.state ASC
    LIMIT {limit}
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


def get_top_and_bottom_regions_or_states(
    db: DatabaseService,
    level: str = "state",
    limit: int = 5,
    metric: str = "profit",
    filters: AnalyticsFilters | None = None,
) -> dict[str, AnalyticsResult]:
    """Return top N and bottom N regions or states ranked by profit or revenue."""
    if level not in ("region", "state"):
        raise ValueError("level must be 'region' or 'state'.")
    if metric not in ("profit", "revenue"):
        raise ValueError("metric must be 'profit' or 'revenue'.")
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")

    base = (
        get_region_performance(db, filters=filters)
        if level == "region"
        else get_state_performance(db, filters=filters)
    )
    df = base.data
    if df.empty:
        return {"top": base, "bottom": base}

    top_df = df.sort_values([metric, level], ascending=[False, True]).head(limit).reset_index(drop=True)
    bottom_df = df.sort_values([metric, level], ascending=[True, True]).head(limit).reset_index(drop=True)

    return {
        "top": AnalyticsResult.from_dataframe(
            df=top_df,
            execution_time_ms=base.execution_time_ms,
            applied_filters=base.applied_filters,
            analysis_period=base.analysis_period,
            applied_limit=limit,
            validated_sql=base.validated_sql,
        ),
        "bottom": AnalyticsResult.from_dataframe(
            df=bottom_df,
            execution_time_ms=base.execution_time_ms,
            applied_filters=base.applied_filters,
            analysis_period=base.analysis_period,
            applied_limit=limit,
            validated_sql=base.validated_sql,
        ),
    }
