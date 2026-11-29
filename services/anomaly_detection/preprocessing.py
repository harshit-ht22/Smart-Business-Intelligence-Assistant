"""Chronological daily splitting, training-only scaling (raw vs log1p), and causal windows (Phase 11)."""

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from services.anomaly_detection.models import DailyAnomalySplit

DEFAULT_DAILY_TRAIN_END = "2015-12-31"
DEFAULT_DAILY_VAL_END = "2016-12-31"
SUPPORTED_TRANSFORMS = ("raw", "log1p")


def split_daily_chronologically(
    daily_df: pd.DataFrame,
    train_end: str = DEFAULT_DAILY_TRAIN_END,
    val_end: str = DEFAULT_DAILY_VAL_END,
    date_col: str = "order_date",
) -> DailyAnomalySplit:
    """Split sorted daily series strictly chronologically into train / validation / test."""
    if daily_df.empty:
        raise ValueError("Cannot split an empty daily DataFrame.")

    work = daily_df.copy()
    work[date_col] = work[date_col].astype(str).str.slice(0, 10)
    work = work.sort_values(date_col).reset_index(drop=True)
    if work[date_col].duplicated().any():
        raise ValueError(f"Duplicate {date_col} entries detected in daily series.")

    train_df = work[work[date_col] <= train_end].copy().reset_index(drop=True)
    val_df = (
        work[(work[date_col] > train_end) & (work[date_col] <= val_end)]
        .copy()
        .reset_index(drop=True)
    )
    test_df = work[work[date_col] > val_end].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty daily partition produced for train_end={train_end!r}, val_end={val_end!r}: "
            f"sizes=({len(train_df)}, {len(val_df)}, {len(test_df)})."
        )

    assert_no_daily_overlap(train_df, val_df, test_df, date_col=date_col)

    return DailyAnomalySplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        train_range=(str(train_df[date_col].iloc[0]), str(train_df[date_col].iloc[-1])),
        validation_range=(str(val_df[date_col].iloc[0]), str(val_df[date_col].iloc[-1])),
        test_range=(str(test_df[date_col].iloc[0]), str(test_df[date_col].iloc[-1])),
    )


def assert_no_daily_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str = "order_date",
) -> None:
    """Verify strict chronological boundary ordering and zero overlapping target dates."""
    train_max = str(train_df[date_col].max())
    val_min = str(val_df[date_col].min())
    val_max = str(val_df[date_col].max())
    test_min = str(test_df[date_col].min())

    if not (train_max < val_min and val_max < test_min):
        raise ValueError(
            f"Daily split ordering violated: train_max={train_max}, "
            f"val=({val_min}..{val_max}), test_min={test_min}."
        )


def compute_dow_median_profile(
    train_df: pd.DataFrame,
    date_col: str = "order_date",
    value_col: str = "sales",
) -> dict[int, float]:
    """Compute day-of-week median sales profile strictly on training history (0=Mon..6=Sun)."""
    if train_df.empty:
        raise ValueError("Cannot compute day-of-week profile on empty DataFrame.")
    work = train_df.copy()
    work["dow"] = pd.to_datetime(work[date_col]).dt.day_of_week
    medians = work.groupby("dow")[value_col].median()
    return {int(day): float(medians.get(day, float(work[value_col].median()))) for day in range(7)}


def apply_dow_deseasonalization(
    daily_df: pd.DataFrame,
    dow_profile: dict[int, float],
    date_col: str = "order_date",
    value_col: str = "sales",
) -> np.ndarray:
    """Subtract training day-of-week median profile from sales to expose weekday-adjusted residuals."""
    dows = pd.to_datetime(daily_df[date_col]).dt.day_of_week.to_numpy()
    baseline = np.array([float(dow_profile[int(d)]) for d in dows], dtype=np.float64)
    return daily_df[value_col].to_numpy(dtype=np.float64) - baseline


class AnomalySalesPreprocessor:
    """Training-only value transform (`raw` or `log1p`) + MinMaxScaler(0, 1)."""

    def __init__(
        self,
        transform: str = "log1p",
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        if transform not in SUPPORTED_TRANSFORMS:
            raise ValueError(
                f"Unsupported transform {transform!r}. Choose from {SUPPORTED_TRANSFORMS}."
            )
        self.transform = transform
        self.feature_range = feature_range
        self.scaler = MinMaxScaler(feature_range=feature_range)
        self.is_fitted = False
        self.train_sample_count = 0
        self.train_date_range: tuple[str, str] | None = None

    def _apply_forward_transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input values contain NaN or inf.")
        clamped = np.maximum(0.0, arr)
        if self.transform == "log1p":
            return np.log1p(clamped)
        return clamped

    def _apply_inverse_transform(self, transformed: np.ndarray) -> np.ndarray:
        if self.transform == "log1p":
            return np.maximum(0.0, np.expm1(transformed))
        return np.maximum(0.0, transformed)

    def fit(
        self,
        train_df: pd.DataFrame,
        value_col: str = "sales",
        date_col: str = "order_date",
    ) -> "AnomalySalesPreprocessor":
        """Fit scaler strictly on training partition daily sales."""
        if train_df.empty:
            raise ValueError("Cannot fit AnomalySalesPreprocessor on empty training DataFrame.")
        raw = train_df[value_col].to_numpy(dtype=np.float64)
        transformed = self._apply_forward_transform(raw).reshape(-1, 1)
        self.scaler.fit(transformed)
        self.is_fitted = True
        self.train_sample_count = len(train_df)
        if date_col in train_df.columns:
            self.train_date_range = (
                str(train_df[date_col].iloc[0])[:10],
                str(train_df[date_col].iloc[-1])[:10],
            )
        return self

    def transform_values(self, values: Iterable[float]) -> np.ndarray:
        """Transform raw USD daily sales into scaled CNN input floats."""
        if not self.is_fitted:
            raise RuntimeError("AnomalySalesPreprocessor must be fitted before transform_values().")
        raw = np.asarray(list(values), dtype=np.float64)
        transformed = self._apply_forward_transform(raw).reshape(-1, 1)
        return self.scaler.transform(transformed).reshape(-1).astype(np.float32)

    def inverse_transform_values(self, scaled_values: Iterable[float]) -> np.ndarray:
        """Convert scaled CNN reconstructions back into non-negative USD sales values."""
        if not self.is_fitted:
            raise RuntimeError(
                "AnomalySalesPreprocessor must be fitted before inverse_transform_values()."
            )
        arr = np.asarray(list(scaled_values), dtype=np.float64).reshape(-1, 1)
        unscaled = self.scaler.inverse_transform(arr).reshape(-1)
        return self._apply_inverse_transform(unscaled).astype(np.float64)

    def to_metadata(self) -> dict[str, Any]:
        """Serialize preprocessor configuration and fitted scaler parameters."""
        if not self.is_fitted:
            raise RuntimeError("AnomalySalesPreprocessor is not fitted.")
        return {
            "transform": self.transform,
            "scaler_type": "MinMaxScaler",
            "feature_range": list(self.feature_range),
            "train_sample_count": self.train_sample_count,
            "train_date_range": list(self.train_date_range) if self.train_date_range else None,
            "data_min": [float(x) for x in self.scaler.data_min_],
            "data_max": [float(x) for x in self.scaler.data_max_],
            "scale": [float(x) for x in self.scaler.scale_],
            "min": [float(x) for x in self.scaler.min_],
        }

    def save(self, path: Path) -> None:
        """Persist preprocessor parameters safely as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_metadata(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AnomalySalesPreprocessor":
        """Reconstruct a fitted AnomalySalesPreprocessor from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        instance = cls(
            transform=payload["transform"],
            feature_range=tuple(payload["feature_range"]),
        )
        instance.scaler.data_min_ = np.array(payload["data_min"], dtype=float)
        instance.scaler.data_max_ = np.array(payload["data_max"], dtype=float)
        instance.scaler.data_range_ = instance.scaler.data_max_ - instance.scaler.data_min_
        instance.scaler.scale_ = np.array(payload["scale"], dtype=float)
        instance.scaler.min_ = np.array(payload["min"], dtype=float)
        instance.scaler.n_features_in_ = 1
        instance.scaler.n_samples_seen_ = int(payload["train_sample_count"])
        instance.train_sample_count = int(payload["train_sample_count"])
        instance.train_date_range = (
            tuple(payload["train_date_range"]) if payload.get("train_date_range") else None
        )
        instance.is_fitted = True
        return instance


def build_causal_trailing_windows(
    series_df: pd.DataFrame,
    preprocessor: AnomalySalesPreprocessor,
    target_dates: Iterable[str] | None = None,
    window_size: int = 14,
    date_col: str = "order_date",
    value_col: str = "sales",
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build causal trailing windows `[d - window_size + 1, ..., d]` ending at each target date.

    - Strictly no observations > target date `d` appear in window `d`.
    - Returns `(X_windows (N, window_size, 1), end_dates, raw_sales_at_end_dates)`.
    """
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
        raise ValueError(f"window_size must be a positive integer, got {window_size!r}.")
    work = series_df.copy()
    work[date_col] = work[date_col].astype(str).str.slice(0, 10)
    work = work.sort_values(date_col).reset_index(drop=True)

    if len(work) < window_size:
        raise ValueError(
            f"Insufficient daily observations ({len(work)}) for window_size={window_size}."
        )

    scaled = preprocessor.transform_values(work[value_col].to_numpy(dtype=np.float64))
    raw_sales = work[value_col].to_numpy(dtype=np.float64)
    all_dates = work[date_col].tolist()
    date_to_idx = {d: idx for idx, d in enumerate(all_dates)}

    if target_dates is None:
        selected_indices = list(range(window_size - 1, len(work)))
    else:
        selected_indices = []
        for dt in target_dates:
            dt_str = str(dt)[:10]
            if dt_str not in date_to_idx:
                raise ValueError(f"Target date {dt_str!r} not found in daily series.")
            idx = date_to_idx[dt_str]
            if idx < window_size - 1:
                continue
            selected_indices.append(idx)

    if not selected_indices:
        raise ValueError("No eligible target dates have full historical trailing context.")

    windows = np.array(
        [scaled[idx - window_size + 1 : idx + 1].reshape(window_size, 1) for idx in selected_indices],
        dtype=np.float32,
    )
    end_dates = [all_dates[idx] for idx in selected_indices]
    target_raw = np.array([raw_sales[idx] for idx in selected_indices], dtype=np.float64)
    return windows, end_dates, target_raw
