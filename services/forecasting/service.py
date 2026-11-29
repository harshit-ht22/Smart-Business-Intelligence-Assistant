"""Unified ForecastingService facade for CLI scripts, insights, and Streamlit UI (Phase 10)."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import settings
from database import DatabaseService
from services.forecasting.baselines import BASELINE_MODEL_NAMES
from services.forecasting.extractor import extract_monthly_series
from services.forecasting.lstm_model import load_lstm_model
from services.forecasting.models import ForecastSeries
from services.forecasting.predictor import generate_future_forecast
from services.forecasting.scaling import TimeSeriesScaler


class ForecastingService:
    """Reusable, Gemini-independent forecasting facade backed by Phase 9-10 artifacts."""

    def __init__(
        self,
        models_dir: Path | None = None,
        processed_dir: Path | None = None,
        db: DatabaseService | None = None,
    ) -> None:
        """Initialize paths and optional read-only DatabaseService fallback."""
        self.models_dir = Path(models_dir) if models_dir else settings.forecasting_models_dir
        self.processed_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
        self.db = db

        self.lstm_model_path = self.models_dir / "lstm_sales.keras"
        self.metadata_path = self.models_dir / "model_metadata.json"
        self.history_path = self.models_dir / "training_history.json"
        self.metrics_path = self.models_dir / "forecasting_metrics.json"
        self.scaler_path = self.processed_dir / "forecasting_univariate_scaler.json"
        self.monthly_series_path = self.processed_dir / "monthly_business_series.csv"
        self.test_predictions_path = self.processed_dir / "forecasting_test_predictions.csv"
        self.val_predictions_path = self.processed_dir / "forecasting_validation_predictions.csv"

    def get_model_metadata(self) -> dict[str, Any]:
        """Load saved forecasting metadata JSON, returning empty dict if artifacts are absent."""
        if not self.metadata_path.is_file():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def get_evaluation_metrics(self) -> dict[str, Any]:
        """Load saved evaluation metrics JSON, or empty dict if not generated yet."""
        if not self.metrics_path.is_file():
            return {}
        return json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def get_recommended_model(self) -> tuple[str, str]:
        """Return (recommended_model_name, selection_rationale) from saved metadata."""
        metadata = self.get_model_metadata()
        model_name = metadata.get("recommended_model")
        rationale = metadata.get("recommendation_rationale")
        if model_name:
            return str(model_name), str(rationale or "")
        return "seasonal_naive", "Default fallback baseline (saved metadata not found)."

    def get_available_models(self) -> list[str]:
        """Return list of callable forecasting models currently ready for inference."""
        available = list(BASELINE_MODEL_NAMES)
        if self.lstm_model_path.is_file() and self.scaler_path.is_file():
            available.append("lstm")
        return available

    def load_lstm_artifacts(self) -> tuple[object, TimeSeriesScaler, int, dict[str, Any]]:
        """Safely load saved `.keras` LSTM model, training-only scaler, lookback, and metadata."""
        if not self.lstm_model_path.is_file():
            raise FileNotFoundError(
                f"Trained LSTM artifact not found at {self.lstm_model_path}. "
                "Run `python scripts/train_forecasting.py` first."
            )
        if not self.scaler_path.is_file():
            raise FileNotFoundError(
                f"Training scaler artifact not found at {self.scaler_path}. "
                "Run `python scripts/prepare_time_series.py` first."
            )
        model = load_lstm_model(self.lstm_model_path)
        scaler = TimeSeriesScaler.load(self.scaler_path)
        metadata = self.get_model_metadata()
        lookback = int(metadata.get("selected_lookback") or model.input_shape[1])
        return model, scaler, lookback, metadata

    def get_historical_sales(self) -> pd.DataFrame:
        """Return chronological monthly sales from processed CSV or read-only DatabaseService."""
        if self.monthly_series_path.is_file():
            df = pd.read_csv(self.monthly_series_path)
            return df.sort_values("year_month").reset_index(drop=True)
        db_service = self.db or DatabaseService()
        return extract_monthly_series(db_service)

    def _resolve_ses_alpha(self) -> float:
        """Read validation-tuned SES alpha from saved metadata or use conservative default."""
        metadata = self.get_model_metadata()
        return float(metadata.get("ses_alpha", 0.3))

    def forecast_horizon(
        self,
        horizon: int,
        model_name: str | None = None,
    ) -> ForecastSeries:
        """Generate hypothetical projections for `horizon` months past latest observed month."""
        selected_model = model_name or self.get_recommended_model()[0]
        historical_df = self.get_historical_sales()
        metadata = self.get_model_metadata()

        lstm_model = None
        scaler = None
        lookback = 6
        if selected_model == "lstm":
            lstm_model, scaler, lookback, metadata = self.load_lstm_artifacts()

        return generate_future_forecast(
            monthly_df=historical_df,
            model_name=selected_model,
            horizon=horizon,
            ses_alpha=self._resolve_ses_alpha(),
            lstm_model=lstm_model,
            scaler=scaler,
            lstm_lookback=lookback,
            model_metadata=metadata,
        )

    def forecast_next_month(self, model_name: str | None = None) -> ForecastSeries:
        """Generate one-month hypothetical sales projection beyond historical data."""
        return self.forecast_horizon(horizon=1, model_name=model_name)

    def forecast_next_three_months(self, model_name: str | None = None) -> ForecastSeries:
        """Generate recursive three-month hypothetical sales projection beyond historical data."""
        return self.forecast_horizon(horizon=3, model_name=model_name)

    def forecast_to_dataframe(
        self,
        horizon: int,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Return chart-ready DataFrame for future projections."""
        forecast = self.forecast_horizon(horizon=horizon, model_name=model_name)
        return pd.DataFrame(forecast.to_records())

    def get_comparison_dataframe(self, protocol: str = "rolling_one_step") -> pd.DataFrame:
        """Return chart-ready evaluation comparison table for all models."""
        metrics_payload = self.get_evaluation_metrics()
        key = (
            "rolling_one_step_comparison"
            if protocol == "rolling_one_step"
            else "fixed_recursive_3m_comparison"
        )
        rows = metrics_payload.get(key, [])
        return pd.DataFrame(rows)

    def get_test_predictions_dataframe(self) -> pd.DataFrame:
        """Return saved historical 2017 test predictions DataFrame if available."""
        if not self.test_predictions_path.is_file():
            return pd.DataFrame()
        return pd.read_csv(self.test_predictions_path)

    def get_validation_predictions_dataframe(self) -> pd.DataFrame:
        """Return saved historical 2016 validation predictions DataFrame if available."""
        if not self.val_predictions_path.is_file():
            return pd.DataFrame()
        return pd.read_csv(self.val_predictions_path)

    def get_training_history_dataframe(self) -> pd.DataFrame:
        """Return epoch-level train/validation loss curve for the selected LSTM."""
        if not self.history_path.is_file():
            return pd.DataFrame()
        payload = json.loads(self.history_path.read_text(encoding="utf-8"))
        curve = payload.get("selected_history", {})
        if not curve or "loss" not in curve:
            return pd.DataFrame()
        epochs = list(range(1, len(curve["loss"]) + 1))
        return pd.DataFrame(
            {
                "epoch": epochs,
                "train_loss": curve["loss"],
                "val_loss": curve.get("val_loss", []),
            }
        )
