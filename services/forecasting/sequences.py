"""Sliding-window sequence builders for LSTM forecasting and CNN anomaly inputs (Phase 9)."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SequenceBundle:
    """Generated 3D feature windows, 2D target array, and aligned target timestamps."""

    X: np.ndarray
    y: np.ndarray
    target_timestamps: list[str]
    lookback: int
    feature_cols: list[str]
    target_col: str


def generate_sliding_windows(
    series_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    timestamp_col: str = "year_month",
) -> SequenceBundle:
    """Build one-step-ahead sliding windows `(samples, lookback, features) -> (samples, 1)`.

    Window `i` contains rows `[i, ..., i + lookback - 1]` and predicts `target_col` at
    `i + lookback` (strictly causal).
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback <= 0:
        raise ValueError(f"lookback must be a positive integer, got {lookback!r}.")
    if len(series_df) <= lookback:
        raise ValueError(
            f"Insufficient history ({len(series_df)} rows) for lookback={lookback}."
        )

    work = series_df.sort_values(timestamp_col).reset_index(drop=True)
    feat_matrix = work[feature_cols].to_numpy(dtype=float)
    target_vec = work[target_col].to_numpy(dtype=float)
    timestamps = [str(ts) for ts in work[timestamp_col].tolist()]

    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    target_ts: list[str] = []

    for target_idx in range(lookback, len(work)):
        X_list.append(feat_matrix[target_idx - lookback : target_idx])
        y_list.append(float(target_vec[target_idx]))
        target_ts.append(timestamps[target_idx])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32).reshape(-1, 1)

    return SequenceBundle(
        X=X,
        y=y,
        target_timestamps=target_ts,
        lookback=lookback,
        feature_cols=list(feature_cols),
        target_col=target_col,
    )


def generate_split_sequences(
    full_scaled_df: pd.DataFrame,
    train_end: str,
    val_end: str,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    timestamp_col: str = "year_month",
) -> dict[str, SequenceBundle]:
    """Generate split-aligned rolling one-step-ahead sequences without future leakage.

    - `train`: target timestamps <= `train_end` (using only training history)
    - `validation`: `train_end < target <= val_end` (window uses prior observed history <= t-1)
    - `test`: `target > val_end` (window uses prior observed history <= t-1)
    """
    full_bundle = generate_sliding_windows(
        series_df=full_scaled_df,
        feature_cols=feature_cols,
        target_col=target_col,
        lookback=lookback,
        timestamp_col=timestamp_col,
    )

    ts_arr = np.array(full_bundle.target_timestamps)
    train_mask = ts_arr <= train_end
    val_mask = (ts_arr > train_end) & (ts_arr <= val_end)
    test_mask = ts_arr > val_end

    def _slice(mask: np.ndarray) -> SequenceBundle:
        return SequenceBundle(
            X=full_bundle.X[mask],
            y=full_bundle.y[mask],
            target_timestamps=[ts for ts, keep in zip(full_bundle.target_timestamps, mask) if keep],
            lookback=lookback,
            feature_cols=list(feature_cols),
            target_col=target_col,
        )

    return {
        "train": _slice(train_mask),
        "validation": _slice(val_mask),
        "test": _slice(test_mask),
    }


def prepare_anomaly_windows(
    series_df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = 14,
    timestamp_col: str = "order_date",
) -> tuple[np.ndarray, list[str]]:
    """Build clean unlabelled chronological windows `(samples, window_size, features)` for Phase 11."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
        raise ValueError(f"window_size must be a positive integer, got {window_size!r}.")
    if len(series_df) < window_size:
        raise ValueError(
            f"Insufficient series length ({len(series_df)}) for window_size={window_size}."
        )

    work = series_df.sort_values(timestamp_col).reset_index(drop=True)
    values = work[feature_cols].to_numpy(dtype=np.float32)
    timestamps = [str(ts)[:10] for ts in work[timestamp_col].tolist()]

    windows = []
    window_end_timestamps = []
    for end_idx in range(window_size, len(work) + 1):
        windows.append(values[end_idx - window_size : end_idx])
        window_end_timestamps.append(timestamps[end_idx - 1])

    return np.array(windows, dtype=np.float32), window_end_timestamps
