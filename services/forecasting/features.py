"""Causal, leakage-free time-series feature engineering (Phase 9)."""

import numpy as np
import pandas as pd

CAUSAL_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "lag_1_sales": "Previous month sales: sales[t - 1]",
    "lag_3_sales": "Three-month lagged sales: sales[t - 3]",
    "lag_6_sales": "Six-month lagged sales: sales[t - 6]",
    "lag_12_sales": "Twelve-month lagged sales: sales[t - 12]",
    "rolling_mean_3m": "Trailing 3-month mean computed strictly prior to t: mean(sales[t-3..t-1])",
    "rolling_std_3m": "Trailing 3-month std dev computed strictly prior to t: std(sales[t-3..t-1])",
    "rolling_mean_6m": "Trailing 6-month mean computed strictly prior to t: mean(sales[t-6..t-1])",
    "month_num": "Calendar month number (1-12) known for target timestamp t",
    "quarter_num": "Calendar quarter number (1-4) known for target timestamp t",
    "month_sin": "Cyclical month sine encoding: sin(2 * pi * month_num / 12)",
    "month_cos": "Cyclical month cosine encoding: cos(2 * pi * month_num / 12)",
    "lag_1_profit": "Previous month profit: profit[t - 1] (optional multivariate)",
    "lag_1_order_count": "Previous month distinct orders: order_count[t - 1] (optional multivariate)",
    "lag_1_quantity": "Previous month units sold: quantity[t - 1] (optional multivariate)",
}


def engineer_monthly_features(
    monthly_df: pd.DataFrame,
    include_multivariate: bool = True,
) -> pd.DataFrame:
    """Create strictly causal lag, shifted rolling, and calendar features for monthly sales.

    All lag and rolling features for target time `t` are shifted by at least 1 step so
    zero contemporaneous (`profit[t]`, `order_count[t]`, `quantity[t]`) or future data leaks.
    """
    df = monthly_df.copy()
    df["period_start"] = pd.to_datetime(df["period_start"])
    df = df.sort_values("period_start").reset_index(drop=True)

    sales = df["sales"].astype(float)
    shifted_sales = sales.shift(1)

    df["lag_1_sales"] = sales.shift(1)
    df["lag_3_sales"] = sales.shift(3)
    df["lag_6_sales"] = sales.shift(6)
    df["lag_12_sales"] = sales.shift(12)

    df["rolling_mean_3m"] = shifted_sales.rolling(window=3, min_periods=1).mean().round(2)
    df["rolling_std_3m"] = shifted_sales.rolling(window=3, min_periods=2).std(ddof=1).round(2)
    df["rolling_mean_6m"] = shifted_sales.rolling(window=6, min_periods=1).mean().round(2)

    df["month_num"] = df["period_start"].dt.month.astype(int)
    df["quarter_num"] = df["period_start"].dt.quarter.astype(int)
    radians = 2.0 * np.pi * df["month_num"] / 12.0
    df["month_sin"] = np.sin(radians).round(6)
    df["month_cos"] = np.cos(radians).round(6)

    if include_multivariate:
        df["lag_1_profit"] = df["profit"].astype(float).shift(1)
        df["lag_1_order_count"] = df["order_count"].astype(float).shift(1)
        df["lag_1_quantity"] = df["quantity"].astype(float).shift(1)

    return df
