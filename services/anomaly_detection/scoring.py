"""Causal reconstruction-error scoring, threshold calibration, and severity tags (Phase 11)."""

from typing import Any, Iterable

import numpy as np
import pandas as pd

from services.anomaly_detection.models import AnomalyPointRecord
from services.anomaly_detection.preprocessing import AnomalySalesPreprocessor


def classify_anomaly_severity(score: float, threshold: float) -> str:
    """Return a documented score-ratio indicator (`normal`, `low`, `medium`, `high`).

    Note: Threshold-ratio severity is a numerical score tier, NOT verified financial impact.
    """
    if threshold <= 0.0:
        return "low" if score > 0.0 else "normal"
    ratio = score / threshold
    if ratio < 1.0:
        return "normal"
    if ratio < 1.5:
        return "low"
    if ratio < 2.5:
        return "medium"
    return "high"


def compute_cnn_reconstruction_errors(
    windows: np.ndarray,
    reconstructed_windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal point-level endpoint squared error AND full window MSE per trailing window.

    Using the endpoint squared error `(x[d] - x_hat[d])^2` keeps anomaly attribution sharply
    aligned on date `d` without echoing past anomalies across all 14 trailing days.
    """
    if windows.shape != reconstructed_windows.shape:
        raise ValueError(
            f"Shape mismatch: windows={windows.shape} vs reconstructed={reconstructed_windows.shape}."
        )
    diff = windows.astype(np.float64) - reconstructed_windows.astype(np.float64)
    endpoint_sq_err = (diff[:, -1, 0]) ** 2
    window_mse = np.mean(diff**2, axis=(1, 2))
    return endpoint_sq_err, window_mse


def score_cnn_causal_series(
    cnn_model: object,
    preprocessor: AnomalySalesPreprocessor,
    windows: np.ndarray,
    end_dates: list[str],
    raw_sales: np.ndarray,
    threshold: float | None = None,
    model_name: str = "cnn_autoencoder",
    is_historical: bool = True,
) -> pd.DataFrame:
    """Score trailing causal daily windows with CNN Autoencoder and reconstruct USD values."""
    if len(windows) != len(end_dates) or len(windows) != len(raw_sales):
        raise ValueError("windows, end_dates, and raw_sales must share equal length.")
    if len(windows) == 0:
        raise ValueError("Cannot score empty CNN window array.")

    recon = np.asarray(cnn_model.predict(windows, verbose=0), dtype=np.float64)  # type: ignore[attr-defined]
    endpoint_err, window_mse = compute_cnn_reconstruction_errors(windows, recon)
    recon_usd = preprocessor.inverse_transform_values(recon[:, -1, 0])

    effective_threshold = float(threshold) if threshold is not None else float("inf")
    rows: list[dict[str, Any]] = []
    for dt, actual, pred_usd, ep_score, w_mse in zip(
        end_dates, raw_sales, recon_usd, endpoint_err, window_mse
    ):
        is_anom = bool(ep_score >= effective_threshold) if threshold is not None else False
        if abs(actual - pred_usd) <= 1e-6:
            direction = "normal"
        elif actual > pred_usd:
            direction = "high_spike"
        else:
            direction = "low_drop"
        severity = (
            classify_anomaly_severity(float(ep_score), effective_threshold)
            if threshold is not None
            else "uncalibrated"
        )
        rec = AnomalyPointRecord(
            date=str(dt),
            actual_sales=float(actual),
            reconstructed_sales=float(pred_usd),
            anomaly_score=float(ep_score),
            threshold=float(effective_threshold) if threshold is not None else 0.0,
            is_anomaly=is_anom,
            direction=direction,
            severity=severity,
            model_name=model_name,
            is_potential_historical_anomaly=is_historical and is_anom,
        ).to_dict()
        rec["window_mse"] = round(float(w_mse), 6)
        rows.append(rec)

    return pd.DataFrame(rows)


def calibrate_unsupervised_thresholds(train_scores: Iterable[float]) -> dict[str, float]:
    """Compute unsupervised threshold candidates strictly on training distribution scores."""
    arr = np.asarray(list(train_scores), dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("train_scores must not be empty.")
    p95 = float(np.percentile(arr, 95.0))
    p99 = float(np.percentile(arr, 99.0))
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    robust_3sigma = float(med + 3.0 * (1.4826 * mad if mad > 1e-9 else float(np.std(arr))))
    return {
        "train_p95": p95,
        "train_p99": p99,
        "train_robust_mad_3sigma": robust_3sigma,
    }


def select_validation_optimal_threshold(
    val_scores: Iterable[float],
    val_labels: Iterable[int],
    n_grid: int = 120,
) -> tuple[float, float]:
    """Select the score threshold maximizing F1-score strictly on synthetic validation labels.

    Never accepts test labels or test scores. Ties prefer lower FPR (higher threshold).
    """
    scores = np.asarray(list(val_scores), dtype=np.float64)
    labels = np.asarray(list(val_labels), dtype=int)
    if len(scores) == 0 or len(scores) != len(labels):
        raise ValueError("val_scores and val_labels must be non-empty and equal length.")
    if int(labels.sum()) == 0:
        raise ValueError("Validation labels contain zero positive examples.")

    unique_sorted = np.unique(scores)
    if len(unique_sorted) <= n_grid:
        candidates = unique_sorted
    else:
        quantiles = np.linspace(0.50, 0.998, n_grid)
        candidates = np.unique(np.quantile(scores, quantiles))

    best_thr = float(candidates[0])
    best_f1 = -1.0
    for thr in candidates:
        preds = (scores >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 or (abs(f1 - best_f1) <= 1e-12 and float(thr) > best_thr):
            best_f1 = f1
            best_thr = float(thr)

    return best_thr, float(best_f1)


def apply_threshold_to_baseline_scores(
    baseline_df: pd.DataFrame,
    threshold: float,
    is_historical: bool = True,
) -> pd.DataFrame:
    """Attach threshold, anomaly flag, severity, and schema parity to statistical baseline output."""
    out_rows = []
    for _, row in baseline_df.iterrows():
        score = float(row["anomaly_score"])
        is_anom = bool(score >= threshold)
        rec = AnomalyPointRecord(
            date=str(row["order_date"]),
            actual_sales=float(row["actual_sales"]),
            reconstructed_sales=None,
            anomaly_score=score,
            threshold=float(threshold),
            is_anomaly=is_anom,
            direction=str(row["direction"]),
            severity=classify_anomaly_severity(score, threshold),
            model_name=str(row["model_name"]),
            is_potential_historical_anomaly=is_historical and is_anom,
        ).to_dict()
        rec["reference_expected_sales"] = round(float(row["reference_expected_sales"]), 2)
        out_rows.append(rec)
    return pd.DataFrame(out_rows)
