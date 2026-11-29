"""Leakage-free 1D-CNN Autoencoder training & validation-only selection (Phase 11)."""

import time

import keras
import numpy as np
import pandas as pd

from services.anomaly_detection.cnn_model import (
    build_cnn_autoencoder,
    count_cnn_parameters,
    set_anomaly_seed,
)
from services.anomaly_detection.evaluation import compute_binary_classification_metrics
from services.anomaly_detection.models import CNNCandidateResult, CNNHyperparams
from services.anomaly_detection.preprocessing import (
    DEFAULT_DAILY_TRAIN_END,
    DEFAULT_DAILY_VAL_END,
    AnomalySalesPreprocessor,
    build_causal_trailing_windows,
)
from services.anomaly_detection.scoring import (
    compute_cnn_reconstruction_errors,
    select_validation_optimal_threshold,
)

DEFAULT_CNN_CANDIDATES: tuple[CNNHyperparams, ...] = (
    CNNHyperparams(
        config_name="cnn_raw_f8_b1_mse",
        window_size=14,
        filters_1=8,
        filters_2=1,
        kernel_size=3,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=16,
        max_epochs=100,
        patience=15,
        seed=42,
        loss="mse",
        transform="raw",
    ),
    CNNHyperparams(
        config_name="cnn_log1p_f8_b1_mse",
        window_size=14,
        filters_1=8,
        filters_2=1,
        kernel_size=3,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=16,
        max_epochs=100,
        patience=15,
        seed=42,
        loss="mse",
        transform="log1p",
    ),
    CNNHyperparams(
        config_name="cnn_log1p_f16_b1_mse",
        window_size=14,
        filters_1=16,
        filters_2=1,
        kernel_size=3,
        dropout_rate=0.05,
        learning_rate=0.001,
        batch_size=16,
        max_epochs=100,
        patience=15,
        seed=42,
        loss="mse",
        transform="log1p",
    ),
    CNNHyperparams(
        config_name="cnn_log1p_f8_b1_huber",
        window_size=14,
        filters_1=8,
        filters_2=1,
        kernel_size=3,
        dropout_rate=0.0,
        learning_rate=0.001,
        batch_size=16,
        max_epochs=100,
        patience=15,
        seed=42,
        loss="huber",
        transform="log1p",
    ),
)


def train_single_cnn_experiment(
    X_train: np.ndarray,
    X_val_clean: np.ndarray,
    config: CNNHyperparams,
    X_val_synthetic: np.ndarray | None = None,
    y_val_synthetic: np.ndarray | None = None,
    verbose: int = 0,
) -> tuple[keras.Model, CNNCandidateResult]:
    """Train one compact 1D-CNN Autoencoder strictly on `X_train` and evaluate on validation.

    Uses `X_val_clean` for EarlyStopping(monitor='val_loss', restore_best_weights=True),
    and scores reconstruction error on `X_val_synthetic` (if supplied) for validation PR-AUC / F1.
    Never accesses test data.
    """
    if len(X_train) == 0 or len(X_val_clean) == 0:
        raise ValueError("Both X_train and X_val_clean must contain at least 1 window.")

    set_anomaly_seed(config.seed)
    n_features = int(X_train.shape[2])
    model = build_cnn_autoencoder(
        window_size=config.window_size,
        filters_1=config.filters_1,
        filters_2=config.filters_2,
        kernel_size=config.kernel_size,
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
        X_train,
        validation_data=(X_val_clean, X_val_clean),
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

    val_roc_auc: float | None = None
    val_pr_auc: float | None = None
    val_best_f1 = 0.0
    val_best_thr = 0.0

    if X_val_synthetic is not None and y_val_synthetic is not None:
        recon_syn = model.predict(X_val_synthetic, verbose=0)
        ep_scores, _ = compute_cnn_reconstruction_errors(X_val_synthetic, recon_syn)
        val_best_thr, val_best_f1 = select_validation_optimal_threshold(ep_scores, y_val_synthetic)
        val_metrics = compute_binary_classification_metrics(
            model_name=config.config_name,
            scenario_name="validation_synthetic",
            split_name="validation",
            y_true=y_val_synthetic,
            scores=ep_scores,
            threshold=val_best_thr,
        )
        val_roc_auc = val_metrics.roc_auc
        val_pr_auc = val_metrics.pr_auc

    result = CNNCandidateResult(
        config=config,
        trainable_params=count_cnn_parameters(model),
        epochs_completed=len(loss_curve),
        best_epoch=best_epoch_idx + 1,
        final_train_loss=loss_curve[best_epoch_idx],
        best_val_loss=val_loss_curve[best_epoch_idx],
        val_roc_auc=val_roc_auc,
        val_pr_auc=val_pr_auc,
        val_best_f1=val_best_f1,
        val_best_threshold=val_best_thr,
        duration_seconds=duration_seconds,
        history={
            "loss": loss_curve,
            "val_loss": val_loss_curve,
            "mae": [float(v) for v in fit_history.history.get("mae", [])],
            "val_mae": [float(v) for v in fit_history.history.get("val_mae", [])],
        },
    )
    return model, result


def select_best_cnn_candidate(
    clean_daily_df: pd.DataFrame,
    val_synthetic_df: pd.DataFrame,
    candidates: tuple[CNNHyperparams, ...] = DEFAULT_CNN_CANDIDATES,
    train_end: str = DEFAULT_DAILY_TRAIN_END,
    val_end: str = DEFAULT_DAILY_VAL_END,
) -> tuple[keras.Model, AnomalySalesPreprocessor, CNNCandidateResult, list[CNNCandidateResult]]:
    """Train predefined CNN configs strictly on 2014-2015 and select winner on 2016 validation.

    Strictly drops any dates > `val_end` before building preprocessors or windows.
    """
    if not candidates:
        raise ValueError("candidates must contain at least one CNNHyperparams configuration.")

    clean_tv = (
        clean_daily_df[clean_daily_df["order_date"] <= val_end]
        .sort_values("order_date")
        .reset_index(drop=True)
    )
    train_only = clean_tv[clean_tv["order_date"] <= train_end].reset_index(drop=True)
    val_only = clean_tv[clean_tv["order_date"] > train_end].reset_index(drop=True)

    syn_tv = (
        val_synthetic_df[val_synthetic_df["order_date"] <= val_end]
        .sort_values("order_date")
        .reset_index(drop=True)
    )
    val_dates = val_only["order_date"].astype(str).tolist()
    val_labels_map = dict(
        zip(
            syn_tv["order_date"].astype(str).tolist(),
            syn_tv["is_synthetic_injected"].astype(int).tolist(),
        )
    )

    best_model: keras.Model | None = None
    best_preproc: AnomalySalesPreprocessor | None = None
    best_result: CNNCandidateResult | None = None
    all_results: list[CNNCandidateResult] = []

    for cfg in candidates:
        preproc = AnomalySalesPreprocessor(transform=cfg.transform).fit(train_only)

        # Training windows come STRICTLY from inside 2014-2015 (zero 2016+ observations)
        X_train, _, _ = build_causal_trailing_windows(
            train_only, preprocessor=preproc, target_dates=None, window_size=cfg.window_size
        )
        # Validation clean windows target 2016 dates using trailing context <= 2016-12-31
        X_val_clean, _, _ = build_causal_trailing_windows(
            clean_tv, preprocessor=preproc, target_dates=val_dates, window_size=cfg.window_size
        )
        X_val_syn, end_dates_syn, _ = build_causal_trailing_windows(
            syn_tv, preprocessor=preproc, target_dates=val_dates, window_size=cfg.window_size
        )
        y_val_syn = np.array([val_labels_map[d] for d in end_dates_syn], dtype=int)

        model, res = train_single_cnn_experiment(
            X_train=X_train,
            X_val_clean=X_val_clean,
            config=cfg,
            X_val_synthetic=X_val_syn,
            y_val_synthetic=y_val_syn,
            verbose=0,
        )
        all_results.append(res)

        score_tuple = (
            float(res.val_best_f1),
            float(res.val_pr_auc if res.val_pr_auc is not None else 0.0),
            -float(res.best_val_loss),
        )
        if best_result is None:
            best_score_tuple = score_tuple
            best_model, best_preproc, best_result = model, preproc, res
        elif score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_model, best_preproc, best_result = model, preproc, res

    assert best_model is not None and best_preproc is not None and best_result is not None
    return best_model, best_preproc, best_result, all_results
