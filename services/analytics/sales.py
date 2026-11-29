"""Sales trend, category, sub-category, and discount profitability analytics (Phase 8)."""

from typing import Any

import pandas as pd

from database.db_service import DatabaseService
from services.analytics.filters import (
    STANDARD_JOIN_FROM,
    AnalyticsFilters,
    build_where_clause,
    execute_filtered_query,
)
from services.analytics.kpis import calculate_growth_rate
from services.analytics.models import AnalyticsResult


def _add_period_growth_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add sequential revenue and profit growth percentage columns to a sorted trend DataFrame."""
    if df.empty:
        df["revenue_growth_pct"] = pd.Series(dtype="float64")
        df["profit_growth_pct"] = pd.Series(dtype="float64")
        return df

    rev_growth: list[float | None] = [None]
    prof_growth: list[float | None] = [None]
    for i in range(1, len(df)):
        rev_growth.append(
            calculate_growth_rate(float(df.iloc[i]["revenue"]), float(df.iloc[i - 1]["revenue"]))
        )
        prof_growth.append(
            calculate_growth_rate(float(df.iloc[i]["profit"]), float(df.iloc[i - 1]["profit"]))
        )
    df["revenue_growth_pct"] = rev_growth
    df["profit_growth_pct"] = prof_growth
    return df


def get_monthly_trends(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return chronologically sorted monthly revenue, profit, margin, and MoM growth."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        strftime('%Y-%m', o.order_date) AS year_month,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY year_month
    ORDER BY year_month ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_period_growth_columns(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_quarterly_trends(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return chronologically sorted quarterly revenue, profit, margin, and QoQ growth."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        strftime('%Y', o.order_date) || '-Q' ||
            ((CAST(strftime('%m', o.order_date) AS INTEGER) + 2) / 3) AS year_quarter,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY year_quarter
    ORDER BY year_quarter ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_period_growth_columns(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_yearly_trends(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return chronologically sorted yearly revenue, profit, margin, and YoY growth."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        strftime('%Y', o.order_date) AS year,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        COUNT(DISTINCT o.customer_id) AS unique_customers,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY year
    ORDER BY year ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_period_growth_columns(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def _add_contribution_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Add revenue_share_pct based on total grouped revenue when non-zero."""
    if df.empty:
        df["revenue_share_pct"] = pd.Series(dtype="float64")
        return df
    total_rev = float(df["revenue"].sum())
    if total_rev == 0:
        df["revenue_share_pct"] = 0.0
    else:
        df["revenue_share_pct"] = (df["revenue"] / total_rev * 100.0).round(2)
    return df


def get_category_performance(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return category-level revenue, profit, margin, and contribution percentage."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        p.category,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY p.category
    ORDER BY revenue DESC, p.category ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_contribution_pct(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_sub_category_performance(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Return sub-category revenue, profit, margin, and contribution percentage."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        p.category,
        p.sub_category,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY p.category, p.sub_category
    ORDER BY revenue DESC, p.sub_category ASC
    """
    res, applied_filters, period = execute_filtered_query(db, sql, filters=filters)
    df = _add_contribution_pct(res.to_dataframe())
    return AnalyticsResult.from_dataframe(
        df=df,
        execution_time_ms=res.execution_time_ms,
        applied_filters=applied_filters,
        analysis_period=period,
        applied_limit=res.applied_limit,
        validated_sql=res.validated_sql,
    )


def get_loss_making_categories_and_subcategories(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> dict[str, AnalyticsResult]:
    """Identify categories and sub-categories with negative aggregate profit."""
    where_sql, _ = build_where_clause(filters)
    cat_sql = f"""
    SELECT
        p.category,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY p.category
    HAVING SUM(oi.profit) < 0
    ORDER BY profit ASC, p.category ASC
    """
    sub_sql = f"""
    SELECT
        p.category,
        p.sub_category,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY p.category, p.sub_category
    HAVING SUM(oi.profit) < 0
    ORDER BY profit ASC, p.sub_category ASC
    """
    cat_res, applied_filters, period = execute_filtered_query(db, cat_sql, filters=filters)
    sub_res, _, _ = execute_filtered_query(db, sub_sql, filters=filters)
    return {
        "categories": AnalyticsResult.from_dataframe(
            df=cat_res.to_dataframe(),
            execution_time_ms=cat_res.execution_time_ms,
            applied_filters=applied_filters,
            analysis_period=period,
            applied_limit=cat_res.applied_limit,
            validated_sql=cat_res.validated_sql,
        ),
        "sub_categories": AnalyticsResult.from_dataframe(
            df=sub_res.to_dataframe(),
            execution_time_ms=sub_res.execution_time_ms,
            applied_filters=applied_filters,
            analysis_period=period,
            applied_limit=sub_res.applied_limit,
            validated_sql=sub_res.validated_sql,
        ),
    }


def get_discount_profitability_analysis(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
) -> AnalyticsResult:
    """Summarize descriptive sales and profit metrics grouped by discount tier."""
    where_sql, _ = build_where_clause(filters)
    sql = f"""
    SELECT
        CASE
            WHEN oi.discount = 0 THEN 'No Discount (0%)'
            WHEN oi.discount <= 0.2 THEN 'Low (0% - 20%]'
            WHEN oi.discount <= 0.5 THEN 'Medium (20% - 50%]'
            ELSE 'High (>50%)'
        END AS discount_tier,
        COUNT(*) AS line_items,
        ROUND(AVG(oi.discount), 4) AS avg_discount,
        ROUND(SUM(oi.sales), 2) AS revenue,
        ROUND(SUM(oi.profit), 2) AS profit,
        ROUND((SUM(oi.profit) * 100.0) / NULLIF(SUM(oi.sales), 0), 2) AS profit_margin_pct
    {STANDARD_JOIN_FROM}
    {where_sql}
    GROUP BY discount_tier
    ORDER BY avg_discount ASC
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


def get_extreme_performing_periods(
    db: DatabaseService,
    filters: AnalyticsFilters | None = None,
    granularity: str = "month",
) -> dict[str, Any]:
    """Identify highest and lowest revenue and profit periods from trend results."""
    if granularity == "year":
        trend = get_yearly_trends(db, filters=filters)
        period_col = "year"
    elif granularity == "quarter":
        trend = get_quarterly_trends(db, filters=filters)
        period_col = "year_quarter"
    else:
        trend = get_monthly_trends(db, filters=filters)
        period_col = "year_month"

    df = trend.data
    if df.empty:
        return {
            "empty": True,
            "period_column": period_col,
            "highest_revenue": None,
            "lowest_revenue": None,
            "highest_profit": None,
            "lowest_profit": None,
        }

    max_rev_row = df.sort_values(["revenue", period_col], ascending=[False, True]).iloc[0]
    min_rev_row = df.sort_values(["revenue", period_col], ascending=[True, True]).iloc[0]
    max_prof_row = df.sort_values(["profit", period_col], ascending=[False, True]).iloc[0]
    min_prof_row = df.sort_values(["profit", period_col], ascending=[True, True]).iloc[0]

    return {
        "empty": False,
        "period_column": period_col,
        "highest_revenue": {
            "period": str(max_rev_row[period_col]),
            "revenue": float(max_rev_row["revenue"]),
            "profit": float(max_rev_row["profit"]),
        },
        "lowest_revenue": {
            "period": str(min_rev_row[period_col]),
            "revenue": float(min_rev_row["revenue"]),
            "profit": float(min_rev_row["profit"]),
        },
        "highest_profit": {
            "period": str(max_prof_row[period_col]),
            "revenue": float(max_prof_row["revenue"]),
            "profit": float(max_prof_row["profit"]),
        },
        "lowest_profit": {
            "period": str(min_prof_row[period_col]),
            "revenue": float(min_prof_row["revenue"]),
            "profit": float(min_prof_row["profit"]),
        },
    }
