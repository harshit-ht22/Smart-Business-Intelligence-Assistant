"""Statistical causal anomaly detection baselines (Phase 11)."""

from typing import Any, Iterable

import numpy as np
import pandas as pd

from services.anomaly_detection.preprocessing import (
    apply_dow_deseasonalization,
    compute_dow_median_profile,
)

BASELINE_ANOMALY_MODELS: tuple[str, ...] = (
    "rolling_zscore",
    "robust_rolling_zscore",
    "seasonal_residual_zscore",
)


def _safe_zscore_score(value: float, reference_window: np.ndarray, robust: bool = False) -> tuple[float, float, str]:
    """Compute causal Z-score or robust median/MAD Z-score and direction without including `value`.

    Handles zero variance and zero MAD safely without division by zero or NaN/inf.
    """
    if len(reference_window) == 0:
        raise ValueError("Reference window must not be empty.")

    if not robust:
        center = float(np.mean(reference_window))
        spread = float(np.std(reference_window, ddof=1)) if len(reference_window) > 1 else 0.0
        diff = value - center
        if spread <= 1e-9:
            # Zero variance fallback: 0 if value matches constant level, else normalized deviation
            fallback_scale = max(abs(center), 1.0)
            score = 0.0 if abs(diff) <= 1e-9 else abs(diff) / fallback_scale
        else:
            score = abs(diff) / spread
    else:
        center = float(np.median(reference_window))
        diff = value - center
        abs_dev = np.abs(reference_window - center)
        mad = float(np.median(abs_dev))
        spread = 1.4826 * mad
        if spread <= 1e-9:
            # Zero MAD can occur when >50% of days in short window equal zero or same value;
            # fall back to Mean Absolute Deviation scaled by 1.2533 before zero-spread fallback.
            mean_ad = 1.2533 * float(np.mean(abs_dev))
            if mean_ad > 1e-9:
                score = abs(diff) / mean_ad
            else:
                fallback_scale = max(abs(center), 1.0)
                score = 0.0 if abs(diff) <= 1e-9 else abs(diff) / fallback_scale
        else:
            score = abs(diff) / spread

    if abs(diff) <= 1e-9:
        direction = "normal"
    elif diff > 0:
        direction = "high_spike"
    else:
        direction = "low_drop"

    return float(score), center, direction


def score_statistical_baseline(
    series_df: pd.DataFrame,
    model_name: str,
    window_size: int = 14,
    target_dates: Iterable[str] | None = None,
    dow_profile: dict[int, float] | None = None,
    date_col: str = "order_date",
    value_col: str = "sales",
) -> pd.DataFrame:
    """Score daily observations strictly causally: target day y_t is NEVER inside its own reference window.

    Uses reference window `series[idx - window_size : idx]` (`[t - W, ..., t - 1]`).
    """
    if model_name not in BASELINE_ANOMALY_MODELS:
        raise ValueError(
            f"Unknown statistical baseline {model_name!r}. Supported: {BASELINE_ANOMALY_MODELS}."
        )
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 2:
        raise ValueError(f"window_size must be an integer >= 2, got {window_size!r}.")

    work = series_df.copy()
    work[date_col] = work[date_col].astype(str).str.slice(0, 10)
    work = work.sort_values(date_col).reset_index(drop=True)
    if len(work) <= window_size:
        raise ValueError(
            f"Insufficient history ({len(work)} rows) for causal reference window_size={window_size}."
        )

    raw_sales = work[value_col].to_numpy(dtype=np.float64)
    if model_name == "seasonal_residual_zscore":
        if dow_profile is None:
            raise ValueError("seasonal_residual_zscore requires training-fitted `dow_profile`.")
        signal = apply_dow_deseasonalization(work, dow_profile, date_col=date_col, value_col=value_col)
        robust_flag = True
    elif model_name == "robust_rolling_zscore":
        signal = raw_sales
        robust_flag = True
    else:
        signal = raw_sales
        robust_flag = False

    all_dates = work[date_col].tolist()
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    if target_dates is None:
        indices = list(range(window_size, len(work)))
    else:
        indices = []
        for dt in target_dates:
            dt_str = str(dt)[:10]
            if dt_str not in date_to_idx:
                raise ValueError(f"Target date {dt_str!r} not found in daily series.")
            idx = date_to_idx[dt_str]
            if idx < window_size:
                continue
            indices.append(idx)

    rows: list[dict[str, Any]] = []
    for idx in indices:
        ref = signal[idx - window_size : idx]
        score, center, direction = _safe_zscore_score(float(signal[idx]), ref, robust=robust_flag)
        expected_sales = (
            float(dow_profile[int(pd.Timestamp(all_dates[idx]).day_of_week)] + center)
            if (model_name == "seasonal_residual_zscore" and dow_profile is not None)
            else center
        )
        rows.append(
            {
                "order_date": all_dates[idx],
                "actual_sales": float(raw_sales[idx]),
                "reference_expected_sales": float(max(0.0, expected_sales)),
                "anomaly_score": float(score),
                "direction": direction,
                "model_name": model_name,
            }
        )

    return pd.DataFrame(rows)


def fit_validation_dow_baseline(train_df: pd.DataFrame) -> dict[int, float]:
    """Convenience wrapper explicitly highlighting training-only day-of-week median fitting."""
    return compute_dow_median_profile(train_df)
