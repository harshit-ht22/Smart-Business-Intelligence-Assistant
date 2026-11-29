"""Recursive future hypothetical sales projection helper beyond 2017-12 (Phase 10)."""

from typing import Any

import numpy as np
import pandas as pd

from services.forecasting.baselines import BASELINE_MODEL_NAMES, predict_baseline_recursive
from services.forecasting.evaluation import _predict_lstm_recursive
from services.forecasting.models import ForecastSeries
from services.forecasting.scaling import TimeSeriesScaler

MAX_SUPPORTED_HORIZON = 12


def compute_next_year_months(last_year_month: str, horizon: int) -> list[str]:
    """Generate consecutive YYYY-MM period strings immediately after `last_year_month`."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError(f"Forecast horizon must be a positive integer, got {horizon!r}.")
    if horizon > MAX_SUPPORTED_HORIZON:
        raise ValueError(
            f"Forecast horizon={horizon} exceeds maximum supported horizon {MAX_SUPPORTED_HORIZON}."
        )
    start_ts = pd.Period(last_year_month, freq="M")
    return [str(start_ts + step) for step in range(1, horizon + 1)]


def generate_future_forecast(
    monthly_df: pd.DataFrame,
    model_name: str,
    horizon: int,
    ses_alpha: float = 0.3,
    lstm_model: object | None = None,
    scaler: TimeSeriesScaler | None = None,
    lstm_lookback: int = 6,
    model_metadata: dict[str, Any] | None = None,
) -> ForecastSeries:
    """Produce recursive future hypothetical sales projections after the latest observed month.

    Explicitly tags projections with `is_hypothetical_projection=True` and includes horizon
    uncertainty warnings. Never generates or claims actual post-2017 observations.
    """
    if monthly_df.empty:
        raise ValueError("Historical monthly DataFrame is empty.")
    work = monthly_df.sort_values("year_month").reset_index(drop=True)
    origin_period = str(work["year_month"].iloc[-1])
    history_sales = work["sales"].to_numpy(dtype=np.float64)
    forecast_periods = compute_next_year_months(origin_period, horizon=horizon)

    if model_name == "lstm":
        if lstm_model is None or scaler is None:
            raise ValueError(
                "Trained LSTM model artifact and scaler are required for 'lstm' future forecast."
            )
        predicted = _predict_lstm_recursive(
            history_sales,
            horizon=horizon,
            lstm_model=lstm_model,
            scaler=scaler,
            lookback=lstm_lookback,
        )
    elif model_name in BASELINE_MODEL_NAMES:
        predicted = predict_baseline_recursive(
            history_sales,
            horizon=horizon,
            model_name=model_name,
            ses_alpha=ses_alpha,
        )
    else:
        raise ValueError(
            f"Unsupported model_name={model_name!r}. Choose 'lstm' or one of {BASELINE_MODEL_NAMES}."
        )

    warning = (
        f"Hypothetical projection beyond historical Superstore dataset ending {origin_period} "
        "(not a current live business forecast; no calibrated prediction intervals)."
    )
    if horizon >= 6:
        warning += (
            f" High recursive uncertainty: {horizon}-month rollout compounds step-by-step error "
            "across n=48 monthly training observations."
        )

    return ForecastSeries(
        model_name=model_name,
        origin_period=origin_period,
        forecast_periods=forecast_periods,
        predicted_sales=[round(float(x), 2) for x in predicted],
        horizon=horizon,
        is_hypothetical_projection=True,
        warning_message=warning,
        model_metadata=dict(model_metadata or {}),
    )
