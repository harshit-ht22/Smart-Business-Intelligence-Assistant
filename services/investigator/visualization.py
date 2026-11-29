"""Matplotlib visualizations for Phase 13 Root Cause Investigation results (Agg backend)."""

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

from services.investigator.models import InvestigationResult


def generate_investigation_charts(
    anomaly_result: InvestigationResult,
    growth_result: InvestigationResult,
    output_dir: Path,
) -> list[Path]:
    """Generate clean, non-overlapping financial contribution & decomposition PNG charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Anomaly Spike Investigation (2x2 Dashboard: Baseline, Category Waterfall, Region, Order/AOV Decomp)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top-left: Actual vs Causal Baseline (+ separate model estimate marker if available)
    ax0 = axes[0, 0]
    labels = ["Causal Baseline\n(Same-Weekday Mean)", "Actual Target\n(" + anomaly_result.target_period[:10] + ")"]
    vals = [anomaly_result.baseline_value, anomaly_result.actual_value]
    bars = ax0.bar(labels, vals, color=["#1f77b4", "#d62728"], width=0.5)
    cnn_est = anomaly_result.anomaly_context.get("model_reconstructed_sales_estimate")
    if cnn_est is not None:
        ax0.axhline(float(cnn_est), color="#ff7f0e", linestyle="--", linewidth=1.6, label=f"CNN Model Estimate (${float(cnn_est):,.0f})")
        ax0.legend(fontsize=8)
    ax0.set_title(f"Anomaly Target vs Baseline ({anomaly_result.target_period[:10]})")
    ax0.set_ylabel("Sales (USD)")
    ax0.grid(axis="y", alpha=0.25)
    for b in bars:
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height(), f"${b.get_height():,.0f}", ha="center", va="bottom", fontsize=8.5)

    # Top-right: Category Contribution Waterfall (strictly single dimension = category)
    ax1 = axes[0, 1]
    cat_rows = anomaly_result.chart_tables.get("category", [])
    if cat_rows:
        cdf = pd.DataFrame(cat_rows).sort_values("contribution_abs", ascending=False)
        wf_labels = ["Baseline"] + [f"{r['group_label']}" for _, r in cdf.iterrows()] + ["Actual Total"]
        running = anomaly_result.baseline_value
        bottoms = [0.0]
        heights = [anomaly_result.baseline_value]
        colors = ["#1f77b4"]
        for _, r in cdf.iterrows():
            delta = float(r["contribution_abs"])
            if delta >= 0:
                bottoms.append(running)
                heights.append(delta)
                colors.append("#2ca02c")
            else:
                bottoms.append(running + delta)
                heights.append(abs(delta))
                colors.append("#d62728")
            running += delta
        bottoms.append(0.0)
        heights.append(anomaly_result.actual_value)
        colors.append("#9467bd")
        ax1.bar(wf_labels, heights, bottom=bottoms, color=colors, width=0.55)
        ax1.set_title("Category Sales Contribution Waterfall (USD)")
        ax1.set_ylabel("Cumulative Sales (USD)")
        ax1.tick_params(axis="x", rotation=18, labelsize=8)
        ax1.grid(axis="y", alpha=0.25)

    # Bottom-left: Regional Contribution Comparison
    ax2 = axes[1, 0]
    reg_rows = anomaly_result.chart_tables.get("region", [])
    if reg_rows:
        rdf = pd.DataFrame(reg_rows).sort_values("contribution_abs", ascending=True)
        r_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in rdf["contribution_abs"]]
        ax2.barh(rdf["group_label"], rdf["contribution_abs"], color=r_colors)
        ax2.axvline(0.0, color="#444444", linewidth=0.9)
        ax2.set_title("Regional Sales Contributions vs Baseline (USD)")
        ax2.set_xlabel("Contribution Diff (USD)")
        ax2.grid(axis="x", alpha=0.25)

    # Bottom-right: Order Volume vs AOV Decomposition
    ax3 = axes[1, 1]
    dec = anomaly_result.decomposition
    d_labels = ["Order Volume\nContribution", "Avg Order Value\nContribution", "Net Revenue\nChange"]
    d_vals = [
        float(dec.get("order_volume_contribution", 0.0)),
        float(dec.get("aov_contribution", 0.0)),
        float(dec.get("revenue_change", 0.0)),
    ]
    d_colors = ["#1f77b4", "#ff7f0e", "#2ca02c" if d_vals[2] >= 0 else "#d62728"]
    dbars = ax3.bar(d_labels, d_vals, color=d_colors, width=0.5)
    ax3.axhline(0.0, color="#444444", linewidth=0.9)
    ax3.set_title("Exact Revenue = Orders x AOV Decomposition")
    ax3.set_ylabel("USD Contribution")
    ax3.grid(axis="y", alpha=0.25)
    for b in dbars:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height(), f"${b.get_height():,.0f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle(f"Historical Anomaly Root-Cause Evidence ({anomaly_result.target_period[:10]})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = output_dir / "investigation_anomaly_breakdown.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. YoY Growth Product Contributors & Discount Profitability Bands (growth_result)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    prod_rows = growth_result.chart_tables.get("product", [])
    if prod_rows:
        pdf = pd.DataFrame(prod_rows)
        pos_top = pdf.sort_values("contribution_abs", ascending=False).head(4)
        neg_bot = pdf.sort_values("contribution_abs", ascending=True).head(4)
        combined = pd.concat([pos_top, neg_bot]).drop_duplicates(subset=["group_id"]).sort_values("contribution_abs")
        p_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in combined["contribution_abs"]]
        short_names = [lbl[:28] + "..." if len(lbl) > 28 else lbl for lbl in combined["group_label"]]
        axes[0].barh(short_names, combined["contribution_abs"], color=p_colors)
        axes[0].axvline(0.0, color="#444444", linewidth=0.9)
        axes[0].set_title(f"Top Positive & Negative Product Drivers ({growth_result.target_period[:4]} vs {growth_result.comparison_period[:4]})")
        axes[0].set_xlabel("Sales Contribution Change (USD)")
        axes[0].tick_params(axis="y", labelsize=7.5)
        axes[0].grid(axis="x", alpha=0.25)

    band_rows = growth_result.discount_analysis.get("bands", [])
    if band_rows:
        bdf = pd.DataFrame(band_rows)
        b_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in bdf["target_margin_pct"]]
        axes[1].bar(bdf["discount_band"], bdf["target_margin_pct"], color=b_colors, width=0.55)
        axes[1].axhline(0.0, color="#444444", linewidth=0.9)
        axes[1].set_title(f"Discount Bands vs Profit Margin (%) — {growth_result.target_period}")
        axes[1].set_ylabel("Profit Margin (%)")
        axes[1].tick_params(axis="x", rotation=15, labelsize=8)
        axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p2 = output_dir / "investigation_products_and_discounts.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    return saved
