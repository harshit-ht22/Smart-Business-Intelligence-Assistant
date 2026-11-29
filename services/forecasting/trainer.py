"""Leakage-free LSTM training and validation-only model selection (Phase 10)."""

import time

import keras
import numpy as np
import pandas as pd

from services.forecasting.evaluation import compute_mae, compute_rmse, compute_smape
from services.forecasting.lstm_model import (
    build_lstm_model,
    count_trainable_parameters,
    set_reproducible_seed,
)
from services.forecasting.models import LSTMHyperparams, TrainingCandidateResult
from services.forecasting.scaling import TimeSeriesScaler
from services.forecasting.sequences import generate_split_sequences
from services.forecasting.splitting import DEFAULT_TRAIN_END, DEFAULT_VAL_END

DEFAULT_LSTM_CANDIDATES: tuple[LSTMHyperparams, ...] = (
    LSTMHyperparams(
        config_name="lstm_lb3_u8",
        lookback=3,
        units=8,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        patience=15,
        seed=42,
    ),
    LSTMHyperparams(
        config_name="lstm_lb6_u8",
        lookback=6,
        units=8,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        patience=15,
        seed=42,
    ),
    LSTMHyperparams(
        config_name="lstm_lb6_u16_d01",
        lookback=6,
        units=16,
        dropout_rate=0.1,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        patience=15,
        seed=42,
    ),
    LSTMHyperparams(
        config_name="lstm_lb12_u8",
        lookback=12,
        units=8,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        patience=15,
        seed=42,
    ),
)


def train_single_lstm_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scaler: TimeSeriesScaler,
    config: LSTMHyperparams,
    verbose: int = 0,
) -> tuple[keras.Model, TrainingCandidateResult]:
    """Train one compact LSTM on training sequences only and score on validation USD targets.

    Strictly uses `shuffle=False` and `EarlyStopping(monitor='val_loss', restore_best_weights=True)`.
    Never accepts or inspects test split sequences.
    """
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Both X_train and X_val must contain at least 1 sequence.")

    set_reproducible_seed(config.seed)
    n_features = int(X_train.shape[2])
    model = build_lstm_model(
        lookback=config.lookback,
        units=config.units,
        dropout_rate=config.dropout_rate,
        learning_rate=config.learning_rate,
        loss=config.loss,
        n_features=n_features,
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
        verbose=0,
    )

    start_time = time.perf_counter()
    fit_history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.max_epochs,
        batch_size=min(config.batch_size, len(X_train)),
        shuffle=False,
        callbacks=[early_stop],
        verbose=verbose,
    )
    duration_seconds = time.perf_counter() - start_time

    loss_curve = [float(v) for v in fit_history.history["loss"]]
    val_loss_curve = [float(v) for v in fit_history.history["val_loss"]]
    best_epoch_idx = int(np.argmin(val_loss_curve))

    val_pred_scaled = model.predict(X_val, verbose=0).reshape(-1)
    val_pred_usd = scaler.inverse_transform_target(val_pred_scaled)
    val_true_usd = scaler.inverse_transform_target(y_val.reshape(-1))

    result = TrainingCandidateResult(
        config=config,
        trainable_params=count_trainable_parameters(model),
        epochs_completed=len(loss_curve),
        best_epoch=best_epoch_idx + 1,
        final_train_loss=loss_curve[best_epoch_idx],
        best_val_loss=val_loss_curve[best_epoch_idx],
        val_mae_usd=compute_mae(val_true_usd, val_pred_usd),
        val_rmse_usd=compute_rmse(val_true_usd, val_pred_usd),
        val_smape=compute_smape(val_true_usd, val_pred_usd),
        duration_seconds=duration_seconds,
        history={
            "loss": loss_curve,
            "val_loss": val_loss_curve,
            "mae": [float(v) for v in fit_history.history.get("mae", [])],
            "val_mae": [float(v) for v in fit_history.history.get("val_mae", [])],
        },
    )
    return model, result


def select_best_lstm_candidate(
    monthly_df: pd.DataFrame,
    scaler: TimeSeriesScaler,
    candidates: tuple[LSTMHyperparams, ...] = DEFAULT_LSTM_CANDIDATES,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    target_col: str = "sales",
) -> tuple[keras.Model, TrainingCandidateResult, list[TrainingCandidateResult]]:
    """Evaluate a small predefined LSTM candidate set strictly on train + validation only.

    Test split observations (`year_month > val_end`) are dropped BEFORE scaling or slicing so
    model selection cannot inspect test data under any circumstance.
    """
    if not candidates:
        raise ValueError("candidates must contain at least one LSTMHyperparams configuration.")

    # Drop test period entirely before generating training/validation sequences.
    train_val_only = (
        monthly_df[monthly_df["year_month"] <= val_end]
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    if train_val_only.empty:
        raise ValueError(f"No rows found at or before val_end={val_end!r}.")

    scaled_train_val = scaler.transform(train_val_only)

    best_model: keras.Model | None = None
    best_result: TrainingCandidateResult | None = None
    all_results: list[TrainingCandidateResult] = []

    for candidate in candidates:
        bundles = generate_split_sequences(
            full_scaled_df=scaled_train_val,
            train_end=train_end,
            val_end=val_end,
            feature_cols=[target_col],
            target_col=target_col,
            lookback=candidate.lookback,
        )
        train_bundle = bundles["train"]
        val_bundle = bundles["validation"]

        model, res = train_single_lstm_experiment(
            X_train=train_bundle.X,
            y_train=train_bundle.y,
            X_val=val_bundle.X,
            y_val=val_bundle.y,
            scaler=scaler,
            config=candidate,
            verbose=0,
        )
        all_results.append(res)
        if best_result is None or res.val_mae_usd < best_result.val_mae_usd:
            best_result = res
            best_model = model

    assert best_model is not None and best_result is not None
    return best_model, best_result, all_results
