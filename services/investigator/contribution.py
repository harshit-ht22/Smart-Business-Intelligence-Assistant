"""Mathematically reconciled contribution analysis & order-AOV decomposition (Phase 13)."""

from typing import Any

import pandas as pd


def compute_additive_contributions(
    target_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    metric: str,
    dimension: str,
    total_target: float,
    total_baseline: float,
    baseline_scale_factor: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute exact additive target vs baseline contributions preserving single-period groups.

    Negative contributions and signed contribution percentages (>100% when offsetting drivers
    exist) are preserved honestly and reconciled against the overall period change.
    """
    if metric not in ("sales", "profit", "quantity"):
        raise ValueError(f"Additive contributions apply only to additive metrics, got {metric!r}.")

    t_sub = (
        target_df[["group_id", "group_label", metric]].rename(columns={metric: "target_value"})
        if not target_df.empty
        else pd.DataFrame(columns=["group_id", "group_label", "target_value"])
    )
    b_sub = (
        baseline_df[["group_id", "group_label", metric]].rename(columns={metric: "baseline_raw"})
        if not baseline_df.empty
        else pd.DataFrame(columns=["group_id", "group_label", "baseline_raw"])
    )

    merged = pd.merge(t_sub, b_sub, on="group_id", how="outer", suffixes=("_t", "_b"))
    if merged.empty:
        return merged, {
            "dimension": dimension,
            "metric": metric,
            "overall_difference": 0.0,
            "sum_group_differences": 0.0,
            "unreconciled_residual": 0.0,
            "reconciled": True,
        }

    merged["group_label"] = merged["group_label_t"].fillna(merged["group_label_b"]).astype(str)
    merged["target_value"] = merged["target_value"].fillna(0.0).astype(float)
    merged["baseline_raw"] = merged["baseline_raw"].fillna(0.0).astype(float)
    merged["baseline_value"] = merged["baseline_raw"] * float(baseline_scale_factor)
    merged["contribution_abs"] = merged["target_value"] - merged["baseline_value"]

    overall_diff = float(total_target) - float(total_baseline)
    if abs(overall_diff) > 1e-6:
        merged["contribution_pct"] = (merged["contribution_abs"] / overall_diff) * 100.0
    else:
        merged["contribution_pct"] = None

    merged["direction"] = merged["contribution_abs"].apply(
        lambda v: (
            "positive_driver"
            if v > 1e-9
            else ("negative_driver" if v < -1e-9 else "neutral")
        )
    )
    merged["dimension"] = dimension

    sum_target = float(merged["target_value"].sum())
    sum_baseline = float(merged["baseline_value"].sum())
    sum_diff = float(merged["contribution_abs"].sum())
    residual = overall_diff - sum_diff

    summary = {
        "dimension": dimension,
        "metric": metric,
        "group_count": int(len(merged)),
        "sum_group_target": round(sum_target, 4),
        "sum_group_baseline": round(sum_baseline, 4),
        "overall_difference": round(overall_diff, 4),
        "sum_group_differences": round(sum_diff, 4),
        "unreconciled_residual": round(residual, 6),
        "positive_sum": round(float(merged[merged["contribution_abs"] > 0]["contribution_abs"].sum()), 4),
        "negative_sum": round(float(merged[merged["contribution_abs"] < 0]["contribution_abs"].sum()), 4),
        "has_offsetting_factors": bool(
            (merged["contribution_abs"] > 1e-6).any() and (merged["contribution_abs"] < -1e-6).any()
        ),
        "reconciled": abs(residual) <= 0.10,
    }
    out_df = merged[
        [
            "dimension",
            "group_id",
            "group_label",
            "target_value",
            "baseline_value",
            "contribution_abs",
            "contribution_pct",
            "direction",
        ]
    ].reset_index(drop=True)
    return out_df, summary


def compare_ratio_metric_by_group(
    target_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    ratio_metric: str,
    dimension: str,
) -> pd.DataFrame:
    """Descriptive target vs baseline comparison for non-additive ratios (margin, AOV, discount)."""
    if ratio_metric not in ("profit_margin_pct", "average_order_value", "avg_discount"):
        raise ValueError(f"Unsupported ratio metric: {ratio_metric!r}.")

    t_cols = (
        target_df[["group_id", "group_label", "sales", "profit", ratio_metric]].rename(
            columns={"sales": "target_sales", "profit": "target_profit", ratio_metric: "target_value"}
        )
        if not target_df.empty
        else pd.DataFrame(columns=["group_id", "group_label", "target_sales", "target_profit", "target_value"])
    )
    b_cols = (
        baseline_df[["group_id", "group_label", "sales", "profit", ratio_metric]].rename(
            columns={"sales": "baseline_sales", "profit": "baseline_profit", ratio_metric: "baseline_value"}
        )
        if not baseline_df.empty
        else pd.DataFrame(columns=["group_id", "group_label", "baseline_sales", "baseline_profit", "baseline_value"])
    )
    merged = pd.merge(t_cols, b_cols, on="group_id", how="outer", suffixes=("_t", "_b"))
    if merged.empty:
        return merged

    merged["group_label"] = merged["group_label_t"].fillna(merged["group_label_b"]).astype(str)
    for col in ("target_sales", "target_profit", "target_value", "baseline_sales", "baseline_profit", "baseline_value"):
        merged[col] = merged[col].fillna(0.0).astype(float)

    merged["contribution_abs"] = merged["target_value"] - merged["baseline_value"]
    merged["contribution_pct"] = None  # Never apply additive share percentages directly to ratios
    merged["direction"] = merged["contribution_abs"].apply(
        lambda v: ("positive_driver" if v > 1e-9 else ("negative_driver" if v < -1e-9 else "neutral"))
    )
    merged["dimension"] = dimension
    return merged[
        [
            "dimension",
            "group_id",
            "group_label",
            "target_value",
            "baseline_value",
            "contribution_abs",
            "contribution_pct",
            "direction",
            "target_sales",
            "target_profit",
        ]
    ].reset_index(drop=True)


def decompose_revenue_orders_aov(
    target_orders: float,
    target_revenue: float,
    baseline_orders: float,
    baseline_revenue: float,
) -> dict[str, Any]:
    """Exact Bennet / symmetric two-factor additive decomposition: Revenue = Orders * AOV.

    Uses mid-point weights `(A_0 + A_1) / 2` and `(N_0 + N_1) / 2` so:
        order_volume_contribution + aov_contribution == target_revenue - baseline_revenue
    identically with zero leftover interaction term when both periods have positive orders.
    """
    n1 = float(target_orders)
    r1 = float(target_revenue)
    n0 = float(baseline_orders)
    r0 = float(baseline_revenue)
    total_change = r1 - r0

    a1 = (r1 / n1) if n1 > 0 else 0.0
    a0 = (r0 / n0) if n0 > 0 else 0.0

    if n0 == 0 and n1 == 0:
        vol_effect = 0.0
        aov_effect = 0.0
    elif n0 == 0:
        vol_effect = total_change
        aov_effect = 0.0
    elif n1 == 0:
        vol_effect = total_change
        aov_effect = 0.0
    else:
        vol_effect = (n1 - n0) * ((a0 + a1) / 2.0)
        aov_effect = (a1 - a0) * ((n0 + n1) / 2.0)

    residual = total_change - (vol_effect + aov_effect)
    return {
        "target_orders": round(n1, 4),
        "target_aov": round(a1, 2),
        "target_revenue": round(r1, 2),
        "baseline_orders": round(n0, 4),
        "baseline_aov": round(a0, 2),
        "baseline_revenue": round(r0, 2),
        "revenue_change": round(total_change, 2),
        "order_volume_contribution": round(vol_effect, 2),
        "aov_contribution": round(aov_effect, 2),
        "order_volume_share_pct": (
            round(vol_effect / total_change * 100.0, 2) if abs(total_change) > 1e-6 else None
        ),
        "aov_share_pct": (
            round(aov_effect / total_change * 100.0, 2) if abs(total_change) > 1e-6 else None
        ),
        "reconciled": abs(residual) <= 0.05,
        "residual": round(residual, 6),
        "method": "symmetric_midpoint_bennet_decomposition",
    }


def summarize_discount_profitability(
    target_band_df: pd.DataFrame,
    baseline_band_df: pd.DataFrame,
    target_totals: dict[str, float],
    baseline_totals: dict[str, float],
) -> dict[str, Any]:
    """Summarize descriptive discount distribution & band profitability without causal claims."""
    bands = []
    if not target_band_df.empty:
        b_map = (
            baseline_band_df.set_index("group_id").to_dict("index")
            if not baseline_band_df.empty
            else {}
        )
        for _, row in target_band_df.iterrows():
            bid = str(row["group_id"])
            base_row = b_map.get(bid, {})
            bands.append(
                {
                    "discount_band": bid,
                    "target_sales": round(float(row["sales"]), 2),
                    "target_profit": round(float(row["profit"]), 2),
                    "target_margin_pct": round(float(row["profit_margin_pct"]), 2),
                    "target_line_items": int(row["line_items"]),
                    "target_loss_line_items": int(row["loss_line_items"]),
                    "baseline_margin_pct": (
                        round(float(base_row["profit_margin_pct"]), 2)
                        if "profit_margin_pct" in base_row
                        else None
                    ),
                }
            )

    return {
        "target_avg_discount": round(float(target_totals.get("avg_discount", 0.0)), 4),
        "baseline_avg_discount": round(float(baseline_totals.get("avg_discount", 0.0)), 4),
        "target_loss_line_items": int(target_totals.get("loss_line_items", 0)),
        "target_total_line_items": int(target_totals.get("line_items", 0)),
        "bands": bands,
        "interpretation_note": (
            "Discount-band margins report descriptive statistical associations inside historical "
            "transactions only; they do not prove causation without cost/pricing elasticity data."
        ),
    }
