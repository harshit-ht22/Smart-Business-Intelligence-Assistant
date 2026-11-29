"""Traditional causal forecasting baselines (Phase 10)."""

from typing import Iterable

import numpy as np

BASELINE_MODEL_NAMES: tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "moving_average_3",
    "moving_average_6",
    "simple_exponential_smoothing",
    "linear_regression",
)

SES_ALPHA_CANDIDATES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _validate_history(history: Iterable[float], min_length: int, model_name: str) -> np.ndarray:
    """Convert observed history to finite float64 array and verify minimum length."""
    arr = np.asarray(list(history), dtype=np.float64)
    if arr.ndim != 1 or len(arr) < min_length:
        raise ValueError(
            f"Baseline '{model_name}' requires at least {min_length} historical observations, "
            f"got {len(arr)}."
        )
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"Historical series for '{model_name}' contains NaN or inf.")
    return arr


def _simple_exponential_smoothing_level(arr: np.ndarray, alpha: float) -> float:
    """Compute final smoothed level l_T using causal recursion l_t = alpha*y_t + (1-alpha)*l_{t-1}."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"SES alpha must be in (0, 1], got {alpha}.")
    level = float(arr[0])
    for value in arr[1:]:
        level = alpha * float(value) + (1.0 - alpha) * level
    return level


def select_best_ses_alpha(
    train_and_val_sales: Iterable[float],
    val_start_index: int,
    alphas: tuple[float, ...] = SES_ALPHA_CANDIDATES,
) -> tuple[float, float]:
    """Tune SES smoothing alpha strictly on the validation window (never test data).

    Evaluates rolling one-step-ahead MAE across indices [val_start_index, len(series) - 1].
    """
    arr = _validate_history(train_and_val_sales, min_length=2, model_name="simple_exponential_smoothing")
    if val_start_index < 1 or val_start_index >= len(arr):
        raise ValueError(
            f"val_start_index={val_start_index} out of bounds for length {len(arr)}."
        )

    best_alpha = alphas[0]
    best_mae = float("inf")
    val_targets = arr[val_start_index:]

    for alpha in alphas:
        errors = []
        for idx in range(val_start_index, len(arr)):
            pred = _simple_exponential_smoothing_level(arr[:idx], alpha=alpha)
            errors.append(abs(float(arr[idx]) - pred))
        mae = float(np.mean(errors))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(alpha)

    if len(val_targets) == 0:
        raise ValueError("Validation window for SES tuning is empty.")
    return best_alpha, best_mae


def predict_baseline_one_step(
    history: Iterable[float],
    model_name: str,
    ses_alpha: float = 0.3,
) -> float:
    """Generate a single next-period sales prediction using strictly past observations.

    `history` must contain only values strictly prior to the target period (`[0..t-1]`).
    """
    if model_name == "naive":
        arr = _validate_history(history, min_length=1, model_name=model_name)
        return float(arr[-1])

    if model_name == "seasonal_naive":
        arr = _validate_history(history, min_length=12, model_name=model_name)
        return float(arr[-12])

    if model_name == "moving_average_3":
        arr = _validate_history(history, min_length=3, model_name=model_name)
        return float(np.mean(arr[-3:]))

    if model_name == "moving_average_6":
        arr = _validate_history(history, min_length=6, model_name=model_name)
        return float(np.mean(arr[-6:]))

    if model_name == "simple_exponential_smoothing":
        arr = _validate_history(history, min_length=1, model_name=model_name)
        return _simple_exponential_smoothing_level(arr, alpha=ses_alpha)

    if model_name == "linear_regression":
        arr = _validate_history(history, min_length=2, model_name=model_name)
        x = np.arange(len(arr), dtype=np.float64)
        slope, intercept = np.polyfit(x, arr, deg=1)
        next_x = float(len(arr))
        return float(max(0.0, slope * next_x + intercept))

    raise ValueError(
        f"Unknown baseline model {model_name!r}. Supported: {BASELINE_MODEL_NAMES}."
    )


def predict_baseline_recursive(
    history: Iterable[float],
    horizon: int,
    model_name: str,
    ses_alpha: float = 0.3,
) -> list[float]:
    """Generate multi-step recursive forecasts from a fixed origin without future leakage.

    Prior predictions are fed back into the working buffer for steps `h >= 2`;
    actual future values are never accessed.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError(f"Forecast horizon must be a positive integer, got {horizon!r}.")

    working = list(_validate_history(history, min_length=1, model_name=model_name))
    predictions: list[float] = []
    for _ in range(horizon):
        next_pred = predict_baseline_one_step(working, model_name=model_name, ses_alpha=ses_alpha)
        predictions.append(float(next_pred))
        working.append(float(next_pred))
    return predictions
