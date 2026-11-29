"""Read-only historical time-series extraction from SQLite (Phase 9)."""

from datetime import date, datetime, timedelta
import pandas as pd

from database import DatabaseService


def _fetch_daily_range(
    db: DatabaseService,
    start_date: str,
    end_date: str,
) -> list[tuple]:
    """Fetch daily sales/profit/orders/quantity in batches without hitting SQL_MAX_ROWS."""
    sql = """
    SELECT
        o.order_date AS order_date,
        SUM(oi.sales) AS sales,
        SUM(oi.profit) AS profit,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    WHERE o.order_date >= ? AND o.order_date <= ?
    GROUP BY o.order_date
    ORDER BY o.order_date ASC
    """
    res = db.execute_query(sql, params=[start_date, end_date])
    if res.row_count >= res.applied_limit:
        # Bisect date range recursively so SQL_MAX_ROWS never silently truncates daily data.
        s_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        e_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        if s_dt >= e_dt:
            raise RuntimeError(
                f"Cannot split single day {start_date} further; row_count={res.row_count}"
            )
        mid_dt = s_dt + timedelta(days=(e_dt - s_dt).days // 2)
        next_dt = mid_dt + timedelta(days=1)
        return _fetch_daily_range(db, start_date, mid_dt.isoformat()) + _fetch_daily_range(
            db, next_dt.isoformat(), end_date
        )
    return res.rows


def extract_daily_series(db: DatabaseService) -> pd.DataFrame:
    """Extract raw daily business series across the full historical order_date span."""
    bounds = db.execute_query("SELECT MIN(order_date), MAX(order_date) FROM orders").rows[0]
    min_date_str, max_date_str = str(bounds[0]), str(bounds[1])
    min_year = int(min_date_str[:4])
    max_year = int(max_date_str[:4])

    all_rows: list[tuple] = []
    for year in range(min_year, max_year + 1):
        start_str = max(min_date_str, f"{year}-01-01")
        end_str = min(max_date_str, f"{year}-12-31")
        if start_str <= end_str:
            all_rows.extend(_fetch_daily_range(db, start_str, end_str))

    df = pd.DataFrame(
        all_rows,
        columns=["order_date", "sales", "profit", "order_count", "quantity"],
    )
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
    df = df.sort_values("order_date").reset_index(drop=True)
    return df


def extract_monthly_series(db: DatabaseService) -> pd.DataFrame:
    """Extract monthly sales, profit, order count, and quantity sold (48 months)."""
    sql = """
    SELECT
        strftime('%Y-%m', o.order_date) AS year_month,
        MIN(o.order_date) AS first_order_date,
        MAX(o.order_date) AS last_order_date,
        SUM(oi.sales) AS sales,
        SUM(oi.profit) AS profit,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    GROUP BY year_month
    ORDER BY year_month ASC
    """
    df = db.query_to_dataframe(sql)
    df["period_start"] = pd.to_datetime(df["year_month"] + "-01", format="%Y-%m-%d")
    return df[
        [
            "year_month",
            "period_start",
            "first_order_date",
            "last_order_date",
            "sales",
            "profit",
            "order_count",
            "quantity",
        ]
    ]


def build_weekly_series_from_daily(daily_complete_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate complete daily series into Monday-to-Sunday weekly buckets (W-SUN)."""
    work = daily_complete_df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])
    min_dt = work["order_date"].min()
    max_dt = work["order_date"].max()

    grouped = (
        work.set_index("order_date")
        .resample("W-SUN")
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            order_count=("order_count", "sum"),
            quantity=("quantity", "sum"),
            observed_days=("has_transactions", "sum"),
            calendar_days=("has_transactions", "count"),
        )
        .reset_index()
        .rename(columns={"order_date": "week_end_date"})
    )
    grouped["week_start_date"] = grouped["week_end_date"] - pd.Timedelta(days=6)
    grouped["sales"] = grouped["sales"].astype(float)
    grouped["profit"] = grouped["profit"].astype(float)
    grouped["is_partial_period"] = grouped["calendar_days"] < 7
    grouped["effective_start_date"] = grouped["week_start_date"].clip(lower=min_dt)
    grouped["effective_end_date"] = grouped["week_end_date"].clip(upper=max_dt)
    return grouped[
        [
            "week_start_date",
            "week_end_date",
            "effective_start_date",
            "effective_end_date",
            "sales",
            "profit",
            "order_count",
            "quantity",
            "observed_days",
            "calendar_days",
            "is_partial_period",
        ]
    ]


def extract_monthly_category_series(db: DatabaseService) -> pd.DataFrame:
    """Extract complete monthly category sales & profit series (48 months x 3 categories)."""
    sql = """
    SELECT
        strftime('%Y-%m', o.order_date) AS year_month,
        p.category AS category,
        SUM(oi.sales) AS sales,
        SUM(oi.profit) AS profit,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    GROUP BY year_month, p.category
    ORDER BY year_month ASC, p.category ASC
    """
    raw_df = db.query_to_dataframe(sql)
    months = sorted(raw_df["year_month"].unique())
    categories = sorted(raw_df["category"].unique())
    full_index = pd.MultiIndex.from_product(
        [months, categories], names=["year_month", "category"]
    )
    df = (
        raw_df.set_index(["year_month", "category"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    df["sales"] = df["sales"].astype(float)
    df["profit"] = df["profit"].astype(float)
    df["order_count"] = df["order_count"].astype(int)
    df["quantity"] = df["quantity"].astype(int)
    return df


def extract_monthly_region_series(db: DatabaseService) -> pd.DataFrame:
    """Extract complete monthly regional sales & profit series (48 months x 4 regions)."""
    sql = """
    SELECT
        strftime('%Y-%m', o.order_date) AS year_month,
        l.region AS region,
        SUM(oi.sales) AS sales,
        SUM(oi.profit) AS profit,
        COUNT(DISTINCT o.order_id) AS order_count,
        SUM(oi.quantity) AS quantity
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN locations l ON o.location_id = l.location_id
    GROUP BY year_month, l.region
    ORDER BY year_month ASC, l.region ASC
    """
    raw_df = db.query_to_dataframe(sql)
    months = sorted(raw_df["year_month"].unique())
    regions = sorted(raw_df["region"].unique())
    full_index = pd.MultiIndex.from_product(
        [months, regions], names=["year_month", "region"]
    )
    df = (
        raw_df.set_index(["year_month", "region"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    df["sales"] = df["sales"].astype(float)
    df["profit"] = df["profit"].astype(float)
    df["order_count"] = df["order_count"].astype(int)
    df["quantity"] = df["quantity"].astype(int)
    return df
