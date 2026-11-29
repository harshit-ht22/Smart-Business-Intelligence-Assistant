"""Reusable AnomalyDetectionService facade for CLI, Phase 13 investigator, & Streamlit (Phase 11)."""

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import settings
from database import DatabaseService
from services.anomaly_detection.baselines import (
    BASELINE_ANOMALY_MODELS,
    fit_validation_dow_baseline,
    score_statistical_baseline,
)
from services.anomaly_detection.cnn_model import load_cnn_model
from services.anomaly_detection.preprocessing import (
    DEFAULT_DAILY_TRAIN_END,
    AnomalySalesPreprocessor,
    build_causal_trailing_windows,
)
from services.anomaly_detection.scoring import (
    apply_threshold_to_baseline_scores,
    score_cnn_causal_series,
)
from services.forecasting.extractor import extract_daily_series
from services.forecasting.preprocessing import build_complete_daily_index


def _validate_date_range(start_date: str | None, end_date: str | None) -> None:
    """Validate optional ISO YYYY-MM-DD filter bounds and ordering."""
    parsed_start = None
    parsed_end = None
    if start_date is not None:
        try:
            parsed_start = datetime.strptime(start_date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"start_date must be YYYY-MM-DD, got {start_date!r}.") from exc
    if end_date is not None:
        try:
            parsed_end = datetime.strptime(end_date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"end_date must be YYYY-MM-DD, got {end_date!r}.") from exc
    if parsed_start and parsed_end and parsed_start > parsed_end:
        raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date}).")


class AnomalyDetectionService:
    """Offline, Gemini-independent anomaly detection facade with causal full-history scoring."""

    def __init__(
        self,
        models_dir: Path | None = None,
        processed_dir: Path | None = None,
        db: DatabaseService | None = None,
    ) -> None:
        """Initialize artifact paths and optional DatabaseService fallback."""
        self.models_dir = Path(models_dir) if models_dir else settings.anomaly_models_dir
        self.processed_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
        self.db = db

        self.cnn_model_path = self.models_dir / "cnn_autoencoder.keras"
        self.scaler_path = self.models_dir / "anomaly_scaler.json"
        self.thresholds_path = self.models_dir / "anomaly_thresholds.json"
        self.metadata_path = self.models_dir / "model_metadata.json"
        self.metrics_path = self.models_dir / "anomaly_metrics.json"
        self.history_path = self.models_dir / "training_history.json"
        self.daily_series_path = self.processed_dir / "daily_business_series.csv"
        self.historical_candidates_path = self.processed_dir / "historical_anomaly_candidates.csv"
        self.test_predictions_path = self.processed_dir / "anomaly_test_predictions.csv"

    def get_model_metadata(self) -> dict[str, Any]:
        """Load saved anomaly metadata JSON, returning empty dict if absent."""
        if not self.metadata_path.is_file():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def get_model_metrics(self) -> dict[str, Any]:
        """Load saved synthetic validation/test benchmark metrics JSON."""
        if not self.metrics_path.is_file():
            return {}
        return json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def get_thresholds(self) -> dict[str, Any]:
        """Load frozen threshold config JSON or empty dict if absent."""
        if not self.thresholds_path.is_file():
            return {}
        return json.loads(self.thresholds_path.read_text(encoding="utf-8"))

    def get_recommended_model(self) -> tuple[str, str]:
        """Return (recommended_model_name, selection_rationale)."""
        meta = self.get_model_metadata()
        winner = meta.get("recommended_model")
        rationale = meta.get("recommendation_rationale")
        if winner:
            return str(winner), str(rationale or "")
        return "robust_rolling_zscore", "Default fallback statistical detector (metadata not found)."

    def get_available_models(self) -> list[str]:
        """Return currently callable anomaly detector names."""
        available = list(BASELINE_ANOMALY_MODELS)
        if self.cnn_model_path.is_file() and self.scaler_path.is_file():
            available.append("cnn_autoencoder")
        return available

    def get_historical_series(self) -> pd.DataFrame:
        """Load continuous chronological daily sales series from processed CSV or read-only DB."""
        if self.daily_series_path.is_file():
            df = pd.read_csv(self.daily_series_path)
            df["order_date"] = df["order_date"].astype(str).str.slice(0, 10)
            return df.sort_values("order_date").reset_index(drop=True)
        db_service = self.db or DatabaseService()
        raw_daily = extract_daily_series(db_service)
        return build_complete_daily_index(raw_daily)

    def load_cnn_artifacts(self) -> tuple[object, AnomalySalesPreprocessor, int, float]:
        """Safely load saved `.keras` CNN autoencoder, scaler, window size, and threshold."""
        if not self.cnn_model_path.is_file():
            raise FileNotFoundError(
                f"Saved CNN autoencoder artifact not found at {self.cnn_model_path}. "
                "Run `python scripts/train_anomaly_detector.py` first."
            )
        if not self.scaler_path.is_file():
            raise FileNotFoundError(
                f"Anomaly preprocessor scaler not found at {self.scaler_path}. "
                "Run `python scripts/train_anomaly_detector.py` first."
            )
        model = load_cnn_model(self.cnn_model_path)
        preproc = AnomalySalesPreprocessor.load(self.scaler_path)
        thresholds = self.get_thresholds()
        cnn_cfg = thresholds.get("models", {}).get("cnn_autoencoder", {})
        window_size = int(cnn_cfg.get("window_size") or model.input_shape[1])
        threshold = float(cnn_cfg.get("selected_threshold", 0.05))
        return model, preproc, window_size, threshold

    def _resolve_baseline_config(self, model_name: str, daily_df: pd.DataFrame) -> tuple[int, float, dict[int, float] | None]:
        """Retrieve calibrated baseline window/threshold or clean fallback defaults."""
        thresholds = self.get_thresholds()
        cfg = thresholds.get("models", {}).get(model_name, {})
        window_size = int(cfg.get("window_size", 14))
        default_thr = 3.0
        threshold = float(cfg.get("selected_threshold", default_thr))
        dow_profile = None
        if model_name == "seasonal_residual_zscore":
            meta = self.get_model_metadata()
            raw_dow = meta.get("dow_median_profile")
            if raw_dow:
                dow_profile = {int(k): float(v) for k, v in raw_dow.items()}
            else:
                train_slice = daily_df[daily_df["order_date"] <= DEFAULT_DAILY_TRAIN_END]
                if train_slice.empty:
                    train_slice = daily_df
                dow_profile = fit_validation_dow_baseline(train_slice)
        return window_size, threshold, dow_profile

    def detect_anomalies(
        self,
        model_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        threshold_override: float | None = None,
    ) -> pd.DataFrame:
        """Score historical daily series causally, then filter to optional [start_date, end_date].

        Full historical context prior to `start_date` is always preserved before filtering so
        edge-window scoring accuracy never degrades when the user zooms into a date range.
        """
        _validate_date_range(start_date, end_date)
        selected_model = model_name or self.get_recommended_model()[0]
        daily_df = self.get_historical_series()

        if selected_model == "cnn_autoencoder":
            cnn_model, preproc, window_size, frozen_thr = self.load_cnn_artifacts()
            threshold = float(threshold_override) if threshold_override is not None else frozen_thr
            windows, end_dates, raw_sales = build_causal_trailing_windows(
                daily_df, preprocessor=preproc, target_dates=None, window_size=window_size
            )
            scored_df = score_cnn_causal_series(
                cnn_model=cnn_model,
                preprocessor=preproc,
                windows=windows,
                end_dates=end_dates,
                raw_sales=raw_sales,
                threshold=threshold,
                model_name="cnn_autoencoder",
                is_historical=True,
            )
        elif selected_model in BASELINE_ANOMALY_MODELS:
            window_size, frozen_thr, dow_profile = self._resolve_baseline_config(
                selected_model, daily_df
            )
            threshold = float(threshold_override) if threshold_override is not None else frozen_thr
            raw_scores = score_statistical_baseline(
                daily_df,
                model_name=selected_model,
                window_size=window_size,
                target_dates=None,
                dow_profile=dow_profile,
            )
            scored_df = apply_threshold_to_baseline_scores(
                raw_scores, threshold=threshold, is_historical=True
            )
        else:
            raise ValueError(
                f"Unsupported anomaly model {selected_model!r}. "
                f"Choose from {self.get_available_models()}."
            )

        if start_date is not None:
            scored_df = scored_df[scored_df["order_date"] >= start_date]
        if end_date is not None:
            scored_df = scored_df[scored_df["order_date"] <= end_date]
        return scored_df.reset_index(drop=True)

    def get_anomaly_details(
        self,
        model_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return flagged potential historical anomalies sorted by score descending (for Phase 13)."""
        scored = self.detect_anomalies(
            model_name=model_name, start_date=start_date, end_date=end_date
        )
        if scored.empty:
            return []
        flagged = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        if top_n is not None:
            flagged = flagged.head(top_n)
        return flagged.to_dict(orient="records")

    def get_anomaly_summary(
        self,
        model_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Return concise summary counts & severity breakdown for a scored historical range."""
        scored = self.detect_anomalies(
            model_name=model_name, start_date=start_date, end_date=end_date
        )
        selected_model = model_name or self.get_recommended_model()[0]
        if scored.empty:
            return {
                "model_name": selected_model,
                "n_scored_days": 0,
                "n_potential_anomalies": 0,
                "empty": True,
                "severity_counts": {},
                "note": "No observations matched the requested date filter.",
            }
        flagged = scored[scored["is_anomaly"]]
        return {
            "model_name": selected_model,
            "date_range": [str(scored["order_date"].iloc[0]), str(scored["order_date"].iloc[-1])],
            "n_scored_days": int(len(scored)),
            "n_potential_anomalies": int(len(flagged)),
            "potential_anomaly_rate_pct": round(100.0 * len(flagged) / len(scored), 2),
            "threshold": float(scored["threshold"].iloc[0]),
            "max_score": round(float(scored["anomaly_score"].max()), 4),
            "severity_counts": flagged["severity"].value_counts().to_dict(),
            "empty": False,
            "note": (
                "Potential historical anomalies flagged statistically; unverified against ground-truth "
                "labels and require Phase 13 root-cause investigation."
            ),
        }

    def get_test_predictions_dataframe(self) -> pd.DataFrame:
        """Load saved synthetic test predictions table if present."""
        if not self.test_predictions_path.is_file():
            return pd.DataFrame()
        return pd.read_csv(self.test_predictions_path)

    def get_historical_candidates_dataframe(self) -> pd.DataFrame:
        """Load saved historical anomaly candidate table if present."""
        if not self.historical_candidates_path.is_file():
            return pd.DataFrame()
        return pd.read_csv(self.historical_candidates_path)
