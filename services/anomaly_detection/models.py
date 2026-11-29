"""Data contracts and structured outputs for Phase 11 anomaly detection."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DailyAnomalySplit:
    """Strictly chronological train, validation, and test daily partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_range: tuple[str, str]
    validation_range: tuple[str, str]
    test_range: tuple[str, str]


@dataclass(frozen=True)
class CNNHyperparams:
    """Hyperparameters for a compact 1D-CNN Autoencoder experiment."""

    config_name: str
    window_size: int = 14
    filters_1: int = 8
    filters_2: int = 4
    kernel_size: int = 3
    dropout_rate: float = 0.0
    learning_rate: float = 0.001
    batch_size: int = 16
    max_epochs: int = 100
    patience: int = 15
    seed: int = 42
    loss: str = "mse"
    transform: str = "log1p"

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-safe dict."""
        return {
            "config_name": self.config_name,
            "window_size": self.window_size,
            "filters_1": self.filters_1,
            "filters_2": self.filters_2,
            "kernel_size": self.kernel_size,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "loss": self.loss,
            "transform": self.transform,
        }


@dataclass(frozen=True)
class CNNCandidateResult:
    """Training and validation-only benchmark metrics for one CNN Autoencoder candidate."""

    config: CNNHyperparams
    trainable_params: int
    epochs_completed: int
    best_epoch: int
    final_train_loss: float
    best_val_loss: float
    val_roc_auc: float | None
    val_pr_auc: float | None
    val_best_f1: float
    val_best_threshold: float
    duration_seconds: float
    history: dict[str, list[float]] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        """Serialize candidate summary without per-epoch arrays."""
        return {
            "config_name": self.config.config_name,
            "transform": self.config.transform,
            "window_size": self.config.window_size,
            "filters_1": self.config.filters_1,
            "filters_2": self.config.filters_2,
            "loss": self.config.loss,
            "trainable_params": self.trainable_params,
            "epochs_completed": self.epochs_completed,
            "best_epoch": self.best_epoch,
            "final_train_loss": round(self.final_train_loss, 6),
            "best_val_loss": round(self.best_val_loss, 6),
            "val_roc_auc": round(self.val_roc_auc, 4) if self.val_roc_auc is not None else None,
            "val_pr_auc": round(self.val_pr_auc, 4) if self.val_pr_auc is not None else None,
            "val_best_f1": round(self.val_best_f1, 4),
            "val_best_threshold": round(self.val_best_threshold, 6),
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass(frozen=True)
class AnomalyEvaluationMetrics:
    """Confusion counts and classification metrics evaluated on synthetic labels."""

    model_name: str
    scenario_name: str
    split_name: str
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    fpr: float
    roc_auc: float | None
    pr_auc: float | None
    n_evaluated: int
    n_positive: int
    threshold_used: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to JSON-safe dictionary."""
        return {
            "model_name": self.model_name,
            "scenario_name": self.scenario_name,
            "split_name": self.split_name,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "fpr": round(self.fpr, 4),
            "roc_auc": round(self.roc_auc, 4) if self.roc_auc is not None else None,
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
            "n_evaluated": self.n_evaluated,
            "n_positive": self.n_positive,
            "threshold_used": round(self.threshold_used, 6),
        }


@dataclass(frozen=True)
class AnomalyPointRecord:
    """Single scored daily observation formatted for dashboard & Phase 13 investigator."""

    date: str
    actual_sales: float
    reconstructed_sales: float | None
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    direction: str
    severity: str
    model_name: str
    is_potential_historical_anomaly: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert point record into JSON/DataFrame-friendly dict."""
        return {
            "order_date": self.date,
            "actual_sales": round(float(self.actual_sales), 2),
            "reconstructed_sales": (
                round(float(self.reconstructed_sales), 2)
                if self.reconstructed_sales is not None
                else None
            ),
            "anomaly_score": round(float(self.anomaly_score), 6),
            "threshold": round(float(self.threshold), 6),
            "is_anomaly": bool(self.is_anomaly),
            "direction": self.direction,
            "severity": self.severity,
            "model_name": self.model_name,
            "is_potential_historical_anomaly": bool(self.is_potential_historical_anomaly),
        }
