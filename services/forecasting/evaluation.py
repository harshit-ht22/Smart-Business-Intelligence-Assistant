"""Honest metric computation and two-protocol forecasting evaluation (Phase 10)."""

from typing import Iterable

import numpy as np
import pandas as pd

from services.forecasting.baselines import (
    BASELINE_MODEL_NAMES,
    predict_baseline_one_step,
    predict_baseline_recursive,
)
from services.forecasting.models import EvaluationMetrics
from services.forecasting.scaling import TimeSeriesScaler

DEFAULT_VALIDATION_ORIGINS: tuple[str, ...] = ("2015-12", "2016-03", "2016-06", "2016-09")
DEFAULT_TEST_ORIGINS: tuple[str, ...] = ("2016-12", "2017-03", "2017-06", "2017-09")


def _as_float_arrays(y_true: Iterable[float], y_pred: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned finite numeric arrays for error calculations."""
    yt = np.asarray(list(y_true), dtype=np.float64)
    yp = np.asarray(list(y_pred), dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(
            f"y_true and y_pred must be non-empty 1D arrays of equal length, "
            f"got {yt.shape} vs {yp.shape}."
        )
    if np.isnan(yt).any() or np.isnan(yp).any() or np.isinf(yt).any() or np.isinf(yp).any():
        raise ValueError("Metric inputs contain NaN or infinite values.")
    return yt, yp


def compute_mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Mean Absolute Error (USD): mean(|y_true - y_pred|)."""
    yt, yp = _as_float_arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Root Mean Squared Error (USD): sqrt(mean((y_true - y_pred)^2))."""
    yt, yp = _as_float_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_smape(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Symmetric Mean Absolute Percentage Error (%) with safe zero handling.

    Formula: (100 / n) * sum( |y_t - y_hat_t| / ((|y_t| + |y_hat_t|) / 2) ).
    Terms where both y_t == 0 and y_hat_t == 0 contribute 0.0 instead of NaN.
    """
    yt, yp = _as_float_arrays(y_true, y_pred)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    num = np.abs(yt - yp)
    ratio = np.divide(num, denom, out=np.zeros_like(num, dtype=np.float64), where=denom != 0.0)
    return float(100.0 * np.mean(ratio))


def compute_mape(y_true: Iterable[float], y_pred: Iterable[float]) -> float | None:
    """Mean Absolute Percentage Error (%), returning None when any actual target is zero."""
    yt, yp = _as_float_arrays(y_true, y_pred)
    if np.any(yt == 0.0):
        return None
    return float(100.0 * np.mean(np.abs((yt - yp) / yt)))


def evaluate_predictions(
    model_name: str,
    protocol: str,
    split_name: str,
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> EvaluationMetrics:
    """Compute MAE, RMSE, sMAPE, and safe MAPE for an aligned prediction series."""
    yt, yp = _as_float_arrays(y_true, y_pred)
    return EvaluationMetrics(
        model_name=model_name,
        protocol=protocol,
        split_name=split_name,
        mae=compute_mae(yt, yp),
        rmse=compute_rmse(yt, yp),
        smape=compute_smape(yt, yp),
        mape=compute_mape(yt, yp),
        n_predictions=len(yt),
    )


def _predict_lstm_one_step(
    history_usd: np.ndarray,
    lstm_model: object,
    scaler: TimeSeriesScaler,
    lookback: int,
) -> float:
    """Predict next single step in USD from strictly past raw sales values."""
    if len(history_usd) < lookback:
        raise ValueError(
            f"LSTM requires at least lookback={lookback} historical months, got {len(history_usd)}."
        )
    window_df = pd.DataFrame({"sales": history_usd[-lookback:]})
    scaled_window = scaler.transform(window_df)["sales"].to_numpy(dtype=np.float32)
    X_step = scaled_window.reshape(1, lookback, 1)
    pred_scaled = np.asarray(lstm_model.predict(X_step, verbose=0), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    pred_usd = float(scaler.inverse_transform_target(pred_scaled)[0])
    return max(0.0, pred_usd)


def _predict_lstm_recursive(
    history_usd: np.ndarray,
    horizon: int,
    lstm_model: object,
    scaler: TimeSeriesScaler,
    lookback: int,
) -> list[float]:
    """Generate recursive multi-step USD predictions from an LSTM without future leakage."""
    working = list(np.asarray(history_usd, dtype=np.float64))
    preds: list[float] = []
    for _ in range(horizon):
        step_pred = _predict_lstm_one_step(
            np.asarray(working, dtype=np.float64),
            lstm_model=lstm_model,
            scaler=scaler,
            lookback=lookback,
        )
        preds.append(step_pred)
        working.append(step_pred)
    return preds


def run_rolling_one_step_evaluation(
    monthly_df: pd.DataFrame,
    target_periods: list[str],
    split_name: str,
    model_names: Iterable[str] = (*BASELINE_MODEL_NAMES, "lstm"),
    ses_alpha: float = 0.3,
    lstm_model: object | None = None,
    scaler: TimeSeriesScaler | None = None,
    lstm_lookback: int = 6,
) -> tuple[pd.DataFrame, dict[str, EvaluationMetrics]]:
    """Primary protocol: rolling-origin one-step-ahead forecasts over exact target_periods.

    For each target timestamp t, only observed sales strictly prior to t (`[0..idx_t-1]`)
    are exposed to any baseline or LSTM window.
    """
    work = monthly_df.sort_values("year_month").reset_index(drop=True)
    period_to_idx = {str(p): idx for idx, p in enumerate(work["year_month"].tolist())}
    sales_arr = work["sales"].to_numpy(dtype=np.float64)

    rows: list[dict[str, object]] = []
    pred_map: dict[str, list[float]] = {name: [] for name in model_names}
    actual_list: list[float] = []

    for target_period in target_periods:
        if target_period not in period_to_idx:
            raise ValueError(f"Target period {target_period!r} not found in monthly series.")
        idx = period_to_idx[target_period]
        if idx == 0:
            raise ValueError(f"No prior observations exist before {target_period!r}.")
        history = sales_arr[:idx]
        actual_val = float(sales_arr[idx])
        actual_list.append(actual_val)

        row: dict[str, object] = {
            "year_month": target_period,
            "split": split_name,
            "protocol": "rolling_one_step",
            "actual_sales": round(actual_val, 2),
        }

        for model_name in model_names:
            if model_name == "lstm":
                if lstm_model is None or scaler is None:
                    raise ValueError("lstm_model and scaler are required to evaluate 'lstm'.")
                pred = _predict_lstm_one_step(history, lstm_model, scaler, lookback=lstm_lookback)
            else:
                pred = predict_baseline_one_step(history, model_name=model_name, ses_alpha=ses_alpha)
            pred_map[model_name].append(float(pred))
            row[f"pred_{model_name}"] = round(float(pred), 2)

        rows.append(row)

    metrics_by_model = {
        model_name: evaluate_predictions(
            model_name=model_name,
            protocol="rolling_one_step",
            split_name=split_name,
            y_true=actual_list,
            y_pred=pred_map[model_name],
        )
        for model_name in model_names
    }
    return pd.DataFrame(rows), metrics_by_model


def run_fixed_origin_recursive_evaluation(
    monthly_df: pd.DataFrame,
    origins: Iterable[str],
    horizon: int = 3,
    split_name: str = "test",
    model_names: Iterable[str] = (*BASELINE_MODEL_NAMES, "lstm"),
    ses_alpha: float = 0.3,
    lstm_model: object | None = None,
    scaler: TimeSeriesScaler | None = None,
    lstm_lookback: int = 6,
) -> tuple[pd.DataFrame, dict[str, EvaluationMetrics]]:
    """Secondary protocol: fixed-origin recursive h-step forecasts without future actuals.

    At each predefined `origin`, only observations up through `origin` (`[0..origin_idx]`)
    are visible; horizons 2..horizon consume prior predicted outputs recursively.
    """
    work = monthly_df.sort_values("year_month").reset_index(drop=True)
    periods = [str(p) for p in work["year_month"].tolist()]
    period_to_idx = {p: idx for idx, p in enumerate(periods)}
    sales_arr = work["sales"].to_numpy(dtype=np.float64)

    rows: list[dict[str, object]] = []
    pred_map: dict[str, list[float]] = {name: [] for name in model_names}
    actual_list: list[float] = []

    for origin in origins:
        if origin not in period_to_idx:
            raise ValueError(f"Forecast origin {origin!r} not found in monthly series.")
        origin_idx = period_to_idx[origin]
        if origin_idx + horizon >= len(work):
            raise ValueError(
                f"Insufficient future observations after origin {origin!r} for horizon={horizon}."
            )
        history = sales_arr[: origin_idx + 1]

        rollout_by_model: dict[str, list[float]] = {}
        for model_name in model_names:
            if model_name == "lstm":
                if lstm_model is None or scaler is None:
                    raise ValueError("lstm_model and scaler are required to evaluate 'lstm'.")
                rollout_by_model[model_name] = _predict_lstm_recursive(
                    history, horizon=horizon, lstm_model=lstm_model, scaler=scaler, lookback=lstm_lookback
                )
            else:
                rollout_by_model[model_name] = predict_baseline_recursive(
                    history, horizon=horizon, model_name=model_name, ses_alpha=ses_alpha
                )

        for step_offset in range(1, horizon + 1):
            target_idx = origin_idx + step_offset
            actual_val = float(sales_arr[target_idx])
            actual_list.append(actual_val)
            row: dict[str, object] = {
                "origin_period": origin,
                "horizon_step": step_offset,
                "year_month": periods[target_idx],
                "split": split_name,
                "protocol": f"fixed_recursive_{horizon}m",
                "actual_sales": round(actual_val, 2),
            }
            for model_name in model_names:
                pred = rollout_by_model[model_name][step_offset - 1]
                pred_map[model_name].append(float(pred))
                row[f"pred_{model_name}"] = round(float(pred), 2)
            rows.append(row)

    metrics_by_model = {
        model_name: evaluate_predictions(
            model_name=model_name,
            protocol=f"fixed_recursive_{horizon}m",
            split_name=split_name,
            y_true=actual_list,
            y_pred=pred_map[model_name],
        )
        for model_name in model_names
    }
    return pd.DataFrame(rows), metrics_by_model


def build_comparison_table(
    val_metrics: dict[str, EvaluationMetrics],
    test_metrics: dict[str, EvaluationMetrics],
    protocol: str = "rolling_one_step",
) -> pd.DataFrame:
    """Assemble standardized baseline-vs-LSTM comparison table sorted by Validation MAE."""
    records = []
    for model_name, tm in test_metrics.items():
        vm = val_metrics.get(model_name)
        records.append(
            {
                "model_name": model_name,
                "validation_mae": round(vm.mae, 2) if vm else None,
                "test_mae": round(tm.mae, 2),
                "test_rmse": round(tm.rmse, 2),
                "test_smape": round(tm.smape, 2),
                "test_mape": round(tm.mape, 2) if tm.mape is not None else None,
                "n_predictions": tm.n_predictions,
                "evaluation_protocol": protocol,
            }
        )
    df = pd.DataFrame(records)
    return df.sort_values(["validation_mae", "model_name"], na_position="last").reset_index(drop=True)


def select_recommended_model(
    comparison_df: pd.DataFrame,
    selection_metric: str = "validation_mae",
) -> tuple[str, str]:
    """Select recommended model strictly from validation metrics — never test metrics."""
    if selection_metric != "validation_mae":
        raise ValueError(
            "Model selection must use 'validation_mae' to prevent test-set leakage."
        )
    valid = comparison_df.dropna(subset=[selection_metric])
    if valid.empty:
        raise ValueError("Comparison table has no valid validation MAE scores.")
    ordered = valid.sort_values([selection_metric, "model_name"]).reset_index(drop=True)
    winner = str(ordered.iloc[0]["model_name"])
    winner_val_mae = float(ordered.iloc[0][selection_metric])
    rationale = (
        f"Selected '{winner}' strictly by lowest 2016 validation MAE "
        f"(${winner_val_mae:,.2f}) under rolling one-step evaluation without inspecting 2017 test metrics."
    )
    return winner, rationale
