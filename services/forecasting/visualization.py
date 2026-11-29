"""Historical and forecasting visualization utilities using Matplotlib (Phases 9 & 10)."""

import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def generate_historical_charts(
    monthly_df: pd.DataFrame,
    output_dir: Path,
    train_end: str = "2015-12",
    val_end: str = "2016-12",
) -> list[Path]:
    """Generate and save historical sales, profit, yearly, and seasonal charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = monthly_df.copy()
    df["period_start"] = pd.to_datetime(df["period_start"])
    df = df.sort_values("period_start").reset_index(drop=True)

    train_end_dt = pd.to_datetime(train_end + "-01")
    val_end_dt = pd.to_datetime(val_end + "-01")
    saved_paths: list[Path] = []

    # 1. Monthly Historical Sales & Profit with Train / Validation / Test boundaries
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(df["period_start"], df["sales"], marker="o", linewidth=1.8, color="#1f77b4")
    axes[0].set_title("Monthly Historical Sales (2014-01 to 2017-12) with Chronological Splits")
    axes[0].set_ylabel("Sales (USD)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["period_start"], df["profit"], marker="o", linewidth=1.8, color="#2ca02c")
    axes[1].axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    axes[1].set_title("Monthly Historical Profit (2014-01 to 2017-12)")
    axes[1].set_ylabel("Profit (USD)")
    axes[1].set_xlabel("Order Month")
    axes[1].grid(alpha=0.3)

    split_1 = train_end_dt + pd.Timedelta(days=15)
    split_2 = val_end_dt + pd.Timedelta(days=15)
    for ax in axes:
        ax.axvline(split_1, color="#d62728", linestyle="--", linewidth=1.2, label="Train / Val Split")
        ax.axvline(split_2, color="#9467bd", linestyle=":", linewidth=1.4, label="Val / Test Split")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    sales_profit_path = output_dir / "monthly_sales_profit_splits.png"
    fig.savefig(sales_profit_path, dpi=150)
    plt.close(fig)
    saved_paths.append(sales_profit_path)

    # 2. Yearly Revenue & Monthly Seasonal Pattern
    df["year"] = df["period_start"].dt.year
    df["month_num"] = df["period_start"].dt.month
    yearly = df.groupby("year")["sales"].sum()
    seasonal = df.groupby("month_num")["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(yearly.index.astype(str), yearly.values, color="#1f77b4")
    axes[0].set_title("Yearly Historical Revenue (2014-2017)")
    axes[0].set_ylabel("Total Revenue (USD)")
    axes[0].grid(axis="y", alpha=0.3)

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    axes[1].plot(month_labels, [seasonal[m] for m in range(1, 13)], marker="o", color="#ff7f0e")
    axes[1].set_title("Average Monthly Sales (Seasonal Pattern)")
    axes[1].set_ylabel("Mean Monthly Sales (USD)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    yearly_season_path = output_dir / "yearly_and_seasonal_sales.png"
    fig.savefig(yearly_season_path, dpi=150)
    plt.close(fig)
    saved_paths.append(yearly_season_path)

    return saved_paths


def generate_forecasting_charts(
    monthly_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    history_df: pd.DataFrame,
    future_3m_df: pd.DataFrame,
    output_dir: Path,
    recommended_model: str,
) -> list[Path]:
    """Generate actual Phase 10 training loss, test comparison, MAE/RMSE bar, and future forecast charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. LSTM Training vs Validation Loss Curve
    if not history_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(history_df["epoch"], history_df["train_loss"], label="Train MSE (Scaled)", linewidth=1.8)
        ax.plot(
            history_df["epoch"],
            history_df["val_loss"],
            label="Validation MSE (Scaled)",
            linewidth=1.8,
            linestyle="--",
        )
        best_idx = int(history_df["val_loss"].idxmin())
        best_epoch = int(history_df.loc[best_idx, "epoch"])
        best_val = float(history_df.loc[best_idx, "val_loss"])
        ax.axvline(best_epoch, color="#d62728", linestyle=":", label=f"Best Epoch ({best_epoch})")
        ax.scatter([best_epoch], [best_val], color="#d62728", zorder=5)
        ax.set_title("Selected Compact LSTM Training vs Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Squared Error (0-1 Scaled)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        loss_path = output_dir / "lstm_training_loss.png"
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        saved_paths.append(loss_path)

    # 2. Historical Sales + 2017 Test Actual vs LSTM vs Seasonal Naive + Future 3M Projections
    hist_plot = monthly_df.copy()
    hist_plot["dt"] = pd.to_datetime(hist_plot["year_month"] + "-01")
    test_plot = test_preds_df.copy()
    test_plot["dt"] = pd.to_datetime(test_plot["year_month"] + "-01")
    fut_plot = future_3m_df.copy()
    fut_plot["dt"] = pd.to_datetime(fut_plot["forecast_period"] + "-01")

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(
        hist_plot["dt"],
        hist_plot["sales"],
        color="#1f77b4",
        marker="o",
        linewidth=1.8,
        label="Actual Historical Sales (2014-2017)",
    )
    if "pred_seasonal_naive" in test_plot.columns:
        ax.plot(
            test_plot["dt"],
            test_plot["pred_seasonal_naive"],
            color="#2ca02c",
            marker="^",
            linestyle="--",
            linewidth=1.8,
            label="Test Pred: Seasonal Naive (Rolling 1-Step)",
        )
    if "pred_lstm" in test_plot.columns:
        ax.plot(
            test_plot["dt"],
            test_plot["pred_lstm"],
            color="#ff7f0e",
            marker="s",
            linestyle="-.",
            linewidth=1.8,
            label="Test Pred: Compact LSTM (Rolling 1-Step)",
        )

    # Connect last observed point (2017-12) smoothly to hypothetical future projection line
    if not fut_plot.empty:
        last_dt = hist_plot["dt"].iloc[-1]
        last_val = float(hist_plot["sales"].iloc[-1])
        proj_dts = [last_dt] + fut_plot["dt"].tolist()
        proj_vals = [last_val] + fut_plot["predicted_sales"].tolist()
        ax.plot(
            proj_dts,
            proj_vals,
            color="#d62728",
            marker="D",
            linestyle=":",
            linewidth=2.0,
            label=f"Hypothetical Projection 2018 Q1 ({recommended_model})",
        )
        ax.axvline(last_dt + pd.Timedelta(days=15), color="#555555", linestyle="--", linewidth=1.2)

    ax.axvline(pd.to_datetime("2016-12-15"), color="#9467bd", linestyle=":", linewidth=1.3, label="Test Split Start (2017-01)")
    ax.set_title("Historical Sales, 2017 Rolling 1-Step Predictions & Hypothetical Future Projections")
    ax.set_ylabel("Monthly Sales (USD)")
    ax.set_xlabel("Month")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    series_path = output_dir / "test_actual_vs_predicted_and_baselines.png"
    fig.savefig(series_path, dpi=150)
    plt.close(fig)
    saved_paths.append(series_path)

    # 3. Model Comparison Bar Chart (Test MAE and Test RMSE under Rolling 1-Step)
    if not comparison_df.empty:
        comp = comparison_df.sort_values("test_mae", ascending=True).reset_index(drop=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

        colors_mae = ["#2ca02c" if m == recommended_model else "#1f77b4" for m in comp["model_name"]]
        axes[0].barh(comp["model_name"], comp["test_mae"], color=colors_mae)
        axes[0].invert_yaxis()
        axes[0].set_title("2017 Test MAE (USD) — Rolling 1-Step")
        axes[0].set_xlabel("MAE (Lower is Better)")
        axes[0].grid(axis="x", alpha=0.3)

        colors_rmse = ["#2ca02c" if m == recommended_model else "#ff7f0e" for m in comp["model_name"]]
        axes[1].barh(comp["model_name"], comp["test_rmse"], color=colors_rmse)
        axes[1].invert_yaxis()
        axes[1].set_title("2017 Test RMSE (USD) — Rolling 1-Step")
        axes[1].set_xlabel("RMSE (Lower is Better)")
        axes[1].grid(axis="x", alpha=0.3)

        fig.tight_layout()
        comp_path = output_dir / "forecasting_model_comparison_mae_rmse.png"
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)
        saved_paths.append(comp_path)

    return saved_paths
