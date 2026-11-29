"""Data contracts and structured results for Phase 10 forecasting."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LSTMHyperparams:
    """Configuration for a compact univariate LSTM forecasting experiment."""

    config_name: str
    lookback: int
    units: int = 8
    dropout_rate: float = 0.0
    learning_rate: float = 0.001
    batch_size: int = 4
    max_epochs: int = 100
    patience: int = 15
    seed: int = 42
    loss: str = "mse"

    def to_dict(self) -> dict[str, Any]:
        """Serialize hyperparameters to a JSON-safe dictionary."""
        return {
            "config_name": self.config_name,
            "lookback": self.lookback,
            "units": self.units,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "loss": self.loss,
        }


@dataclass(frozen=True)
class EvaluationMetrics:
    """Error metrics computed in original USD units for one model and evaluation protocol."""

    model_name: str
    protocol: str
    split_name: str
    mae: float
    rmse: float
    smape: float
    mape: float | None
    n_predictions: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a JSON-safe dictionary."""
        return {
            "model_name": self.model_name,
            "protocol": self.protocol,
            "split_name": self.split_name,
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "smape": round(self.smape, 4),
            "mape": round(self.mape, 4) if self.mape is not None else None,
            "n_predictions": self.n_predictions,
        }


@dataclass(frozen=True)
class TrainingCandidateResult:
    """Recorded metrics and training trace for one LSTM candidate evaluated on validation."""

    config: LSTMHyperparams
    trainable_params: int
    epochs_completed: int
    best_epoch: int
    final_train_loss: float
    best_val_loss: float
    val_mae_usd: float
    val_rmse_usd: float
    val_smape: float
    duration_seconds: float
    history: dict[str, list[float]] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        """Serialize candidate summary without verbose per-epoch history arrays."""
        return {
            "config_name": self.config.config_name,
            "lookback": self.config.lookback,
            "units": self.config.units,
            "dropout_rate": self.config.dropout_rate,
            "learning_rate": self.config.learning_rate,
            "batch_size": self.config.batch_size,
            "max_epochs": self.config.max_epochs,
            "patience": self.config.patience,
            "seed": self.config.seed,
            "trainable_params": self.trainable_params,
            "epochs_completed": self.epochs_completed,
            "best_epoch": self.best_epoch,
            "final_train_loss": round(self.final_train_loss, 6),
            "best_val_loss": round(self.best_val_loss, 6),
            "val_mae_usd": round(self.val_mae_usd, 2),
            "val_rmse_usd": round(self.val_rmse_usd, 2),
            "val_smape": round(self.val_smape, 2),
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass(frozen=True)
class ForecastSeries:
    """Structured future forecast output ready for CLI, insights, and Streamlit charts."""

    model_name: str
    origin_period: str
    forecast_periods: list[str]
    predicted_sales: list[float]
    horizon: int
    is_hypothetical_projection: bool
    warning_message: str | None = None
    model_metadata: dict[str, Any] = field(default_factory=dict)

    def to_records(self) -> list[dict[str, Any]]:
        """Return row records for DataFrame creation and JSON serialization."""
        return [
            {
                "forecast_period": period,
                "predicted_sales": round(float(val), 2),
                "model_name": self.model_name,
                "origin_period": self.origin_period,
                "step": step_idx,
                "is_hypothetical_projection": self.is_hypothetical_projection,
            }
            for step_idx, (period, val) in enumerate(
                zip(self.forecast_periods, self.predicted_sales), start=1
            )
        ]
