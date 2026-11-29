"""Honest point-level, event-level, and subgroup evaluation for anomaly detection (Phase 11)."""

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from services.anomaly_detection.baselines import (
    BASELINE_ANOMALY_MODELS,
    score_statistical_baseline,
)
from services.anomaly_detection.models import AnomalyEvaluationMetrics
from services.anomaly_detection.scoring import select_validation_optimal_threshold

CANDIDATE_BASELINE_WINDOWS: tuple[int, ...] = (14, 28)


def compute_binary_classification_metrics(
    model_name: str,
    scenario_name: str,
    split_name: str,
    y_true: Iterable[int],
    scores: Iterable[float],
    threshold: float,
) -> AnomalyEvaluationMetrics:
    """Calculate confusion counts, precision, recall, F1, FPR, ROC-AUC, and PR-AUC safely."""
    yt = np.asarray(list(y_true), dtype=int)
    sc = np.asarray(list(scores), dtype=np.float64)
    if len(yt) == 0 or len(yt) != len(sc):
        raise ValueError("y_true and scores must be non-empty and equal length.")
    if np.isnan(sc).any() or np.isinf(sc).any():
        raise ValueError("Anomaly scores contain NaN or inf.")

    preds = (sc >= float(threshold)).astype(int)
    tp = int(np.sum((preds == 1) & (yt == 1)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    tn = int(np.sum((preds == 0) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc: float | None = None
    pr_auc: float | None = None
    if len(np.unique(yt)) == 2:
        roc_auc = float(roc_auc_score(yt, sc))
        pr_auc = float(average_precision_score(yt, sc))

    return AnomalyEvaluationMetrics(
        model_name=model_name,
        scenario_name=scenario_name,
        split_name=split_name,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        n_evaluated=len(yt),
        n_positive=int(np.sum(yt == 1)),
        threshold_used=float(threshold),
    )


def compute_pr_curve_points(
    y_true: Iterable[int],
    scores: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (recall_arr, precision_arr) for PR-curve plotting when both classes exist."""
    yt = np.asarray(list(y_true), dtype=int)
    sc = np.asarray(list(scores), dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0])
    precision_arr, recall_arr, _ = precision_recall_curve(yt, sc)
    return recall_arr, precision_arr


def evaluate_event_level_detection(
    events: list[dict[str, Any]],
    dates: Iterable[str],
    predicted_flags: Iterable[bool | int],
) -> dict[str, Any]:
    """Evaluate event-level hit rate and detection delay (days from event start to first flag)."""
    flag_map = {str(d)[:10]: bool(f) for d, f in zip(dates, predicted_flags)}
    detected_events = 0
    delays: list[int] = []
    per_event: list[dict[str, Any]] = []

    for evt in events:
        start_dt = pd.Timestamp(evt["start_date"])
        end_dt = pd.Timestamp(evt["end_date"])
        span = pd.date_range(start_dt, end_dt, freq="D").strftime("%Y-%m-%d").tolist()
        flagged_days = [d for d in span if flag_map.get(d, False)]
        hit = len(flagged_days) > 0
        delay_days: int | None = None
        if hit:
            detected_events += 1
            delay_days = int((pd.Timestamp(flagged_days[0]) - start_dt).days)
            delays.append(delay_days)
        per_event.append(
            {
                "event_id": evt["event_id"],
                "anomaly_type": evt["anomaly_type"],
                "magnitude_tier": evt["magnitude_tier"],
                "detected": hit,
                "delay_days": delay_days,
            }
        )

    total_events = len(events)
    return {
        "total_events": total_events,
        "detected_events": detected_events,
        "event_recall": round(detected_events / total_events, 4) if total_events > 0 else 0.0,
        "mean_detection_delay_days": round(float(np.mean(delays)), 2) if delays else None,
        "events": per_event,
    }


def evaluate_subgroups_by_column(
    eval_df: pd.DataFrame,
    group_col: str,
    model_flag_cols: dict[str, str],
) -> pd.DataFrame:
    """Report point-level detection recall per anomaly type or magnitude tier."""
    groups = [g for g in eval_df[group_col].unique().tolist() if g not in ("normal", "none")]
    rows: list[dict[str, Any]] = []
    for grp in sorted(groups):
        subset = eval_df[eval_df[group_col] == grp]
        n_days = len(subset)
        record: dict[str, Any] = {group_col: grp, "n_injected_days": n_days}
        for model_name, flag_col in model_flag_cols.items():
            hits = int(subset[flag_col].astype(bool).sum())
            record[f"{model_name}_hits"] = hits
            record[f"{model_name}_recall"] = round(hits / n_days, 4) if n_days > 0 else 0.0
        rows.append(record)
    return pd.DataFrame(rows)


def calibrate_baselines_on_validation(
    val_synthetic_df: pd.DataFrame,
    val_target_dates: list[str],
    dow_profile: dict[int, float],
    candidate_windows: tuple[int, ...] = CANDIDATE_BASELINE_WINDOWS,
) -> dict[str, dict[str, Any]]:
    """Select window size & threshold per statistical baseline using ONLY 2016 validation labels."""
    label_map = dict(
        zip(
            val_synthetic_df["order_date"].astype(str).tolist(),
            val_synthetic_df["is_synthetic_injected"].astype(int).tolist(),
        )
    )
    calibrated: dict[str, dict[str, Any]] = {}

    for model_name in BASELINE_ANOMALY_MODELS:
        best_cfg: dict[str, Any] | None = None
        for win in candidate_windows:
            scored = score_statistical_baseline(
                val_synthetic_df,
                model_name=model_name,
                window_size=win,
                target_dates=val_target_dates,
                dow_profile=dow_profile if model_name == "seasonal_residual_zscore" else None,
            )
            y_val = [label_map[d] for d in scored["order_date"].tolist()]
            sc_val = scored["anomaly_score"].to_numpy(dtype=float)
            thr, val_f1 = select_validation_optimal_threshold(sc_val, y_val)
            metrics = compute_binary_classification_metrics(
                model_name=model_name,
                scenario_name="validation_synthetic",
                split_name="validation",
                y_true=y_val,
                scores=sc_val,
                threshold=thr,
            )
            score_key = (
                round(metrics.f1, 6),
                round(metrics.pr_auc or 0.0, 6),
            )
            if best_cfg is None or score_key > best_cfg["_key"]:
                best_cfg = {
                    "_key": score_key,
                    "model_name": model_name,
                    "window_size": int(win),
                    "threshold": float(thr),
                    "val_f1": float(metrics.f1),
                    "val_precision": float(metrics.precision),
                    "val_recall": float(metrics.recall),
                    "val_roc_auc": metrics.roc_auc,
                    "val_pr_auc": metrics.pr_auc,
                }
        assert best_cfg is not None
        best_cfg.pop("_key")
        calibrated[model_name] = best_cfg

    return calibrated


def select_recommended_anomaly_detector(
    val_metrics_list: list[AnomalyEvaluationMetrics],
) -> tuple[str, str]:
    """Select recommended anomaly detector strictly from validation F1/PR-AUC (never test)."""
    if not val_metrics_list:
        raise ValueError("val_metrics_list must not be empty.")
    for item in val_metrics_list:
        if item.split_name != "validation":
            raise ValueError(
                f"Detector selection must use validation split only, got {item.split_name!r}."
            )

    ranked = sorted(
        val_metrics_list,
        key=lambda m: (m.f1, m.pr_auc if m.pr_auc is not None else 0.0, -m.fpr),
        reverse=True,
    )
    winner = ranked[0]
    pr_str = f"{winner.pr_auc:.4f}" if winner.pr_auc is not None else "N/A"
    rationale = (
        f"Selected '{winner.model_name}' strictly by highest 2016 synthetic validation "
        f"F1={winner.f1:.4f} (Precision={winner.precision:.4f}, Recall={winner.recall:.4f}, "
        f"PR-AUC={pr_str}) without inspecting 2017 test results."
    )
    return winner.model_name, rationale
