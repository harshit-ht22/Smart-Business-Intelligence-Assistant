"""Time-series quality checks, gap filling, and exploratory analysis (Phase 9)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeSeriesQualityReport:
    """Validation summary for a chronological time-series DataFrame."""

    is_valid: bool
    row_count: int
    start_date: str
    end_date: str
    duplicate_timestamps: int
    missing_values: int
    infinite_values: int
    is_monotonic_increasing: bool
    gap_count: int
    issues: list[str]


def build_complete_daily_index(raw_daily_df: pd.DataFrame) -> pd.DataFrame:
    """Reindex raw transaction days onto a continuous daily calendar index.

    Confirmed days with zero recorded orders are filled with 0.0 and tagged with
    `has_transactions=False` and `period_status='zero_transaction_day'`.
    Genuine historical spikes and negative profits are preserved untouched.
    """
    work = raw_daily_df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])
    if work["order_date"].duplicated().any():
        raise ValueError("raw_daily_df contains duplicate order_date timestamps.")

    min_dt = work["order_date"].min()
    max_dt = work["order_date"].max()
    full_dates = pd.date_range(start=min_dt, end=max_dt, freq="D")

    work["has_transactions"] = True
    complete = (
        work.set_index("order_date")
        .reindex(full_dates)
        .rename_axis("order_date")
        .reset_index()
    )
    complete["has_transactions"] = complete["has_transactions"].astype("boolean").fillna(False).astype(bool)
    for col in ("sales", "profit"):
        complete[col] = complete[col].fillna(0.0).astype(float)
    for col in ("order_count", "quantity"):
        complete[col] = complete[col].fillna(0).astype(int)

    complete["period_status"] = np.where(
        complete["has_transactions"], "observed", "zero_transaction_day"
    )
    return complete


def validate_time_series_integrity(
    df: pd.DataFrame,
    timestamp_col: str,
    numeric_cols: list[str],
    expected_freq: str | None = None,
) -> TimeSeriesQualityReport:
    """Validate ordering, uniqueness, types, missing/infinite values, and gaps."""
    issues: list[str] = []
    if df.empty:
        return TimeSeriesQualityReport(
            is_valid=False,
            row_count=0,
            start_date="",
            end_date="",
            duplicate_timestamps=0,
            missing_values=0,
            infinite_values=0,
            is_monotonic_increasing=False,
            gap_count=0,
            issues=["Time-series DataFrame is empty."],
        )

    timestamps = pd.to_datetime(df[timestamp_col], errors="coerce")
    unparseable_ts = int(timestamps.isna().sum())
    if unparseable_ts > 0:
        issues.append(f"Found {unparseable_ts} unparseable timestamps in {timestamp_col}.")

    dup_count = int(timestamps.duplicated().sum())
    if dup_count > 0:
        issues.append(f"Found {dup_count} duplicate timestamps in {timestamp_col}.")

    monotonic = bool(timestamps.is_monotonic_increasing)
    if not monotonic:
        issues.append(f"Timestamps in {timestamp_col} are not chronologically sorted.")

    missing_num = 0
    inf_num = 0
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        missing_num += int(series.isna().sum())
        inf_num += int(np.isinf(series.to_numpy(dtype=float)).sum())

    if missing_num > 0:
        issues.append(f"Found {missing_num} missing/non-numeric values across {numeric_cols}.")
    if inf_num > 0:
        issues.append(f"Found {inf_num} infinite values across {numeric_cols}.")

    gap_count = 0
    if expected_freq is not None and unparseable_ts == 0 and monotonic and dup_count == 0:
        expected_index = pd.date_range(
            start=timestamps.min(),
            end=timestamps.max(),
            freq=expected_freq,
        )
        gap_count = int(len(expected_index) - len(timestamps))
        if gap_count != 0:
            issues.append(
                f"Expected {len(expected_index)} periods at freq='{expected_freq}', "
                f"found {len(timestamps)} (gap_count={gap_count})."
            )

    return TimeSeriesQualityReport(
        is_valid=len(issues) == 0,
        row_count=len(df),
        start_date=str(timestamps.min().date()) if unparseable_ts == 0 else "",
        end_date=str(timestamps.max().date()) if unparseable_ts == 0 else "",
        duplicate_timestamps=dup_count,
        missing_values=missing_num,
        infinite_values=inf_num,
        is_monotonic_increasing=monotonic,
        gap_count=gap_count,
        issues=issues,
    )


def compute_exploratory_statistics(
    monthly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute actual descriptive statistics, seasonal averages, and autocorrelations."""
    m = monthly_df.copy()
    m["period_start"] = pd.to_datetime(m["period_start"])
    m["month_num"] = m["period_start"].dt.month
    m["quarter_num"] = m["period_start"].dt.quarter
    m["year"] = m["period_start"].dt.year

    sales_series = m["sales"].astype(float)
    profit_series = m["profit"].astype(float)

    # Linear trend slope (USD per month) over the 48 monthly observations
    x = np.arange(len(m), dtype=float)
    slope_per_month = float(np.polyfit(x, sales_series.to_numpy(), 1)[0])

    yearly = (
        m.groupby("year")
        .agg(sales=("sales", "sum"), profit=("profit", "sum"), orders=("order_count", "sum"))
        .sort_index()
    )
    yearly_growth = {}
    prev_sales = None
    for yr, row in yearly.iterrows():
        if prev_sales is not None and prev_sales != 0:
            yearly_growth[str(yr)] = round(((float(row["sales"]) - prev_sales) / prev_sales) * 100.0, 2)
        else:
            yearly_growth[str(yr)] = None
        prev_sales = float(row["sales"])

    monthly_seasonality = {
        int(month_num): round(float(val), 2)
        for month_num, val in m.groupby("month_num")["sales"].mean().items()
    }
    quarterly_avg = {
        f"Q{int(q)}": round(float(val), 2)
        for q, val in m.groupby("quarter_num")["sales"].mean().items()
    }

    autocorr = {
        f"lag_{lag}": round(float(sales_series.autocorr(lag=lag)), 4)
        for lag in (1, 3, 6, 12)
        if len(sales_series) > lag
    }

    max_sales_row = m.loc[sales_series.idxmax()]
    min_sales_row = m.loc[sales_series.idxmin()]
    max_profit_row = m.loc[profit_series.idxmax()]
    min_profit_row = m.loc[profit_series.idxmin()]

    mean_sales = float(sales_series.mean())
    std_sales = float(sales_series.std(ddof=1))

    return {
        "counts": {
            "daily_calendar_days": int(len(daily_df)),
            "daily_observed_transaction_days": int(daily_df["has_transactions"].sum()),
            "daily_zero_transaction_days": int((~daily_df["has_transactions"]).sum()),
            "weekly_buckets": int(len(weekly_df)),
            "weekly_partial_boundary_buckets": int(weekly_df["is_partial_period"].sum()),
            "monthly_observations": int(len(m)),
        },
        "monthly_sales_summary": {
            "total": round(float(sales_series.sum()), 2),
            "mean": round(mean_sales, 2),
            "std": round(std_sales, 2),
            "cv": round(std_sales / mean_sales, 4) if mean_sales else 0.0,
            "min": round(float(sales_series.min()), 2),
            "median": round(float(sales_series.median()), 2),
            "max": round(float(sales_series.max()), 2),
            "linear_trend_usd_per_month": round(slope_per_month, 2),
        },
        "monthly_profit_summary": {
            "total": round(float(profit_series.sum()), 2),
            "mean": round(float(profit_series.mean()), 2),
            "std": round(float(profit_series.std(ddof=1)), 2),
            "min": round(float(profit_series.min()), 2),
            "median": round(float(profit_series.median()), 2),
            "max": round(float(profit_series.max()), 2),
        },
        "extremes": {
            "highest_sales_month": {"period": str(max_sales_row["year_month"]), "sales": float(max_sales_row["sales"])},
            "lowest_sales_month": {"period": str(min_sales_row["year_month"]), "sales": float(min_sales_row["sales"])},
            "highest_profit_month": {"period": str(max_profit_row["year_month"]), "profit": float(max_profit_row["profit"])},
            "lowest_profit_month": {"period": str(min_profit_row["year_month"]), "profit": float(min_profit_row["profit"])},
        },
        "yearly_sales_growth_pct": yearly_growth,
        "monthly_seasonality_avg_sales": monthly_seasonality,
        "quarterly_avg_sales": quarterly_avg,
        "sales_autocorrelation": autocorr,
        "sample_size_note": (
            "Monthly series contains only 48 observations (4 annual cycles). "
            "Observed Q4 spikes and lag-12 autocorrelation do not guarantee that LSTM will "
            "outperform simpler seasonal-naive or statistical baselines."
        ),
    }
