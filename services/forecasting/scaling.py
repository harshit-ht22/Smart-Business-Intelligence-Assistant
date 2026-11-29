"""Leakage-free feature scaling utilities fitted strictly on training data (Phase 9)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class TimeSeriesScaler:
    """Wrapper around sklearn MinMaxScaler that fits ONLY on training observations."""

    def __init__(
        self,
        feature_cols: list[str],
        target_col: str = "sales",
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Initialize scaler configuration with explicit ordered feature columns."""
        if not feature_cols:
            raise ValueError("feature_cols must not be empty.")
        if target_col not in feature_cols:
            raise ValueError(f"target_col '{target_col}' must be included in feature_cols.")

        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.target_idx = self.feature_cols.index(target_col)
        self.feature_range = feature_range
        self.scaler = MinMaxScaler(feature_range=feature_range)
        self.is_fitted = False
        self.train_sample_count = 0
        self.train_period_range: tuple[str, str] | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        period_col: str = "year_month",
    ) -> "TimeSeriesScaler":
        """Fit MinMaxScaler strictly on the training DataFrame."""
        if train_df.empty:
            raise ValueError("Cannot fit TimeSeriesScaler on an empty training DataFrame.")
        values = train_df[self.feature_cols].to_numpy(dtype=float)
        if np.isnan(values).any() or np.isinf(values).any():
            raise ValueError("Training features contain NaN or infinite values.")

        self.scaler.fit(values)
        self.is_fitted = True
        self.train_sample_count = len(train_df)
        if period_col in train_df.columns:
            self.train_period_range = (
                str(train_df[period_col].iloc[0]),
                str(train_df[period_col].iloc[-1]),
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using parameters fitted solely on training data."""
        if not self.is_fitted:
            raise RuntimeError("TimeSeriesScaler must be fitted on training data before transform().")
        out = df.copy()
        values = out[self.feature_cols].to_numpy(dtype=float)
        scaled = self.scaler.transform(values)
        for idx, col in enumerate(self.feature_cols):
            out[col] = scaled[:, idx]
        return out

    def inverse_transform_target(self, scaled_target: np.ndarray) -> np.ndarray:
        """Convert scaled model predictions back into original USD sales units."""
        if not self.is_fitted:
            raise RuntimeError("TimeSeriesScaler must be fitted before inverse_transform_target().")
        arr = np.asarray(scaled_target, dtype=float).reshape(-1)
        dummy = np.zeros((len(arr), len(self.feature_cols)), dtype=float)
        dummy[:, self.target_idx] = arr
        inverted = self.scaler.inverse_transform(dummy)
        return inverted[:, self.target_idx]

    def to_metadata(self) -> dict[str, Any]:
        """Export fitted scaler parameters as JSON-serializable metadata."""
        if not self.is_fitted:
            raise RuntimeError("TimeSeriesScaler is not fitted.")
        return {
            "scaler_type": "MinMaxScaler",
            "feature_range": list(self.feature_range),
            "feature_cols": self.feature_cols,
            "target_col": self.target_col,
            "train_sample_count": self.train_sample_count,
            "train_period_range": list(self.train_period_range) if self.train_period_range else None,
            "data_min": [float(x) for x in self.scaler.data_min_],
            "data_max": [float(x) for x in self.scaler.data_max_],
            "scale": [float(x) for x in self.scaler.scale_],
            "min": [float(x) for x in self.scaler.min_],
        }

    def save(self, path: Path) -> None:
        """Persist fitted scaler state safely as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_metadata(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TimeSeriesScaler":
        """Reconstruct a fitted TimeSeriesScaler from JSON metadata."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        instance = cls(
            feature_cols=payload["feature_cols"],
            target_col=payload["target_col"],
            feature_range=tuple(payload["feature_range"]),
        )
        instance.scaler.data_min_ = np.array(payload["data_min"], dtype=float)
        instance.scaler.data_max_ = np.array(payload["data_max"], dtype=float)
        instance.scaler.data_range_ = instance.scaler.data_max_ - instance.scaler.data_min_
        instance.scaler.scale_ = np.array(payload["scale"], dtype=float)
        instance.scaler.min_ = np.array(payload["min"], dtype=float)
        instance.scaler.n_features_in_ = len(instance.feature_cols)
        instance.scaler.n_samples_seen_ = int(payload["train_sample_count"])
        instance.train_sample_count = int(payload["train_sample_count"])
        instance.train_period_range = (
            tuple(payload["train_period_range"]) if payload.get("train_period_range") else None
        )
        instance.is_fitted = True
        return instance
