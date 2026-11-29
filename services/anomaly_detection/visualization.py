"""Matplotlib visualization suite for Phase 11 anomaly detection (Agg backend)."""

import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from services.anomaly_detection.evaluation import compute_pr_curve_points


def generate_anomaly_charts(
    clean_daily_df: pd.DataFrame,
    historical_scored_rec: pd.DataFrame,
    historical_scored_cnn: pd.DataFrame,
    test_synthetic_df: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    history_df: pd.DataFrame,
    cnn_sample_window_normal: tuple[np.ndarray, np.ndarray, list[str]],
    cnn_sample_window_anomaly: tuple[np.ndarray, np.ndarray, list[str]],
    output_dir: Path,
    recommended_model: str,
    cnn_threshold: float,
) -> list[Path]:
    """Generate all Phase 11 charts clearly labelling historical vs synthetic outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Historical Daily Sales with Potential Anomaly Markers
    hist_plot = clean_daily_df.copy()
    hist_plot["dt"] = pd.to_datetime(hist_plot["order_date"])
    rec_flags = historical_scored_rec[historical_scored_rec["is_anomaly"]].copy()
    rec_flags["dt"] = pd.to_datetime(rec_flags["order_date"])
    cnn_flags = historical_scored_cnn[historical_scored_cnn["is_anomaly"]].copy()
    cnn_flags["dt"] = pd.to_datetime(cnn_flags["order_date"])

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(hist_plot["dt"], hist_plot["sales"], linewidth=0.9, color="#1f77b4", alpha=0.85, label="Actual Daily Sales (2014-2017)")
    ax.scatter(
        rec_flags["dt"],
        rec_flags["actual_sales"],
        color="#d62728",
        s=32,
        zorder=4,
        label=f"Potential Historical Anomalies ({recommended_model})",
    )
    ax.scatter(
        cnn_flags["dt"],
        cnn_flags["actual_sales"],
        facecolors="none",
        edgecolors="#ff7f0e",
        s=55,
        linewidths=1.2,
        zorder=5,
        label="Potential Historical Anomalies (1D-CNN Autoencoder)",
    )
    ax.axvline(pd.to_datetime("2016-01-01"), color="#666666", linestyle="--", linewidth=1.0, label="Train/Val Split")
    ax.axvline(pd.to_datetime("2017-01-01"), color="#9467bd", linestyle=":", linewidth=1.2, label="Val/Test Split")
    ax.set_title("Historical Daily Sales with Potential Anomalies (Unverified / Requires Investigation)")
    ax.set_ylabel("Daily Sales (USD)")
    ax.set_xlabel("Order Date")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p1 = output_dir / "anomaly_daily_historical_candidates.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Synthetic Anomaly Injection Examples (2017 Test Copy vs Untouched Original)
    syn_plot = test_synthetic_df[test_synthetic_df["order_date"] >= "2017-01-01"].copy()
    syn_plot["dt"] = pd.to_datetime(syn_plot["order_date"])
    injected_pts = syn_plot[syn_plot["is_synthetic_injected"] == 1]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(syn_plot["dt"], syn_plot["original_sales"], color="#7f7f7f", linewidth=1.1, alpha=0.75, label="Original Untouched 2017 Sales")
    ax.plot(syn_plot["dt"], syn_plot["sales"], color="#1f77b4", linewidth=1.0, alpha=0.9, label="Synthetic Test Copy (With Injected Events)")
    ax.scatter(
        injected_pts["dt"],
        injected_pts["sales"],
        color="#d62728",
        s=36,
        zorder=5,
        label=f"SYNTHETIC Injected Anomalies (n={len(injected_pts)} days)",
    )
    ax.set_title("Synthetic Anomaly Injection Scenario (2017 Copy — Explicitly Synthetic Labels)")
    ax.set_ylabel("Daily Sales (USD)")
    ax.set_xlabel("Order Date (2017)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p2 = output_dir / "anomaly_synthetic_examples.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Original vs Reconstructed 1D-CNN 14-Day Windows (Normal vs Synthetic Spike)
    orig_norm, recon_norm, dates_norm = cnn_sample_window_normal
    orig_anom, recon_anom, dates_anom = cnn_sample_window_anomaly
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(range(len(orig_norm)), orig_norm, marker="o", label="Original Scaled Window")
    axes[0].plot(range(len(recon_norm)), recon_norm, marker="s", linestyle="--", label="1D-CNN Reconstructed")
    axes[0].set_title(f"Normal 14-Day Window (End: {dates_norm[-1]})")
    axes[0].set_xlabel("Day Step in 14-Day Window")
    axes[0].set_ylabel("log1p + MinMax Scaled Sales")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(range(len(orig_anom)), orig_anom, marker="o", color="#d62728", label="SYNTHETIC Anomaly Window")
    axes[1].plot(range(len(recon_anom)), recon_anom, marker="s", linestyle="--", color="#ff7f0e", label="1D-CNN Reconstructed")
    axes[1].set_title(f"SYNTHETIC Anomaly Window (End: {dates_anom[-1]})")
    axes[1].set_xlabel("Day Step in 14-Day Window")
    axes[1].set_ylabel("log1p + MinMax Scaled Sales")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p3 = output_dir / "cnn_original_vs_reconstructed_windows.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. CNN Training & Validation Loss Curve
    if not history_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss (2014-2015)", linewidth=1.8)
        ax.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss (2016 Clean)", linewidth=1.8, linestyle="--")
        best_idx = int(history_df["val_loss"].idxmin())
        best_epoch = int(history_df.loc[best_idx, "epoch"])
        ax.axvline(best_epoch, color="#d62728", linestyle=":", label=f"Best Epoch ({best_epoch})")
        ax.set_title("1D-CNN Autoencoder Training vs Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction Loss")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p4 = output_dir / "cnn_training_loss.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(p4)

    # 5. Reconstruction Error & Frozen Threshold on Synthetic 2017 Test
    eval_plot = test_eval_df.copy()
    eval_plot["dt"] = pd.to_datetime(eval_plot["order_date"])
    pos_eval = eval_plot[eval_plot["is_synthetic_injected"] == 1]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(eval_plot["dt"], eval_plot["score_cnn_autoencoder"], color="#1f77b4", linewidth=1.1, label="1D-CNN Causal Endpoint Score")
    ax.axhline(cnn_threshold, color="#d62728", linestyle="--", linewidth=1.3, label=f"Frozen Threshold ({cnn_threshold:.5f})")
    ax.scatter(
        pos_eval["dt"],
        pos_eval["score_cnn_autoencoder"],
        color="#d62728",
        s=36,
        zorder=5,
        label="True SYNTHETIC Anomaly Dates",
    )
    ax.set_title("1D-CNN Reconstruction Error & Frozen Validation Threshold (2017 Synthetic Test)")
    ax.set_ylabel("Endpoint Squared Error")
    ax.set_xlabel("Test Date (2017)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p5 = output_dir / "anomaly_scores_and_thresholds.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Multi-panel Evaluation: P/R/F1 Bars, PR Curve, & Confusion Matrices
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    # Top-left: Precision / Recall / F1 Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(comparison_df))
    w = 0.26
    ax1.bar(x - w, comparison_df["test_precision"], width=w, label="Precision")
    ax1.bar(x, comparison_df["test_recall"], width=w, label="Recall")
    ax1.bar(x + w, comparison_df["test_f1"], width=w, label="F1-Score")
    ax1.set_xticks(x)
    ax1.set_xticklabels(comparison_df["model_name"], rotation=20, ha="right", fontsize=8)
    ax1.set_ylim(0, 1.08)
    ax1.set_title("2017 SYNTHETIC Test: Precision / Recall / F1")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Top-right: Precision-Recall Curves
    ax2 = fig.add_subplot(gs[0, 1])
    yt_arr = test_eval_df["is_synthetic_injected"].to_numpy(dtype=int)
    for model_name in comparison_df["model_name"].tolist():
        sc_col = f"score_{model_name}"
        if sc_col in test_eval_df.columns:
            rec_pts, prec_pts = compute_pr_curve_points(yt_arr, test_eval_df[sc_col].to_numpy(dtype=float))
            pr_auc_val = comparison_df.loc[comparison_df["model_name"] == model_name, "test_pr_auc"].iloc[0]
            ax2.plot(rec_pts, prec_pts, linewidth=1.6, label=f"{model_name} (AP={pr_auc_val:.3f})")
    ax2.set_title("Precision-Recall Curves (2017 SYNTHETIC Test)")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.25)

    # Bottom confusion matrices: Recommended Model vs 1D-CNN
    for panel_idx, target_model in enumerate([recommended_model, "cnn_autoencoder"]):
        ax_cm = fig.add_subplot(gs[1, panel_idx])
        row = comparison_df[comparison_df["model_name"] == target_model].iloc[0]
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        ax_cm.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        ax_cm.set_xticks([0, 1])
        ax_cm.set_xticklabels(["Pred Normal", "Pred Anomaly"])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_yticklabels(["Actual Normal", "Actual Synthetic Anomaly"])
        role_tag = "Recommended Detector" if target_model == recommended_model else "Deep Learning Experiment"
        ax_cm.set_title(f"Confusion Matrix: {target_model} ({role_tag})")

    fig.tight_layout()
    p6 = output_dir / "anomaly_evaluation_comparison_cm_pr.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved
