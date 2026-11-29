"""Reusable causal comparison baseline calculator with calendar-aware scaling (Phase 13)."""

from datetime import datetime
import pandas as pd

from services.investigator.models import BaselinePeriodSummary, InvestigationPlan


def count_calendar_days(start_date: str, end_date: str) -> int:
    """Inclusive calendar days count between two ISO dates."""
    s = datetime.strptime(start_date, "%Y-%m-%d").date()
    e = datetime.strptime(end_date, "%Y-%m-%d").date()
    return max(0, (e - s).days + 1)


def count_same_weekday_calendar_days(start_date: str, end_date: str, target_date: str) -> int:
    """Count all calendar occurrences of `target_date`'s weekday strictly inside [start_date, end_date]."""
    target_dow = pd.Timestamp(target_date).day_of_week
    all_days = pd.date_range(start_date, end_date, freq="D")
    return int((all_days.day_of_week == target_dow).sum())


def build_baseline_summary(
    plan: InvestigationPlan,
    baseline_raw_totals: dict[str, float],
    observed_active_days: int,
) -> BaselinePeriodSummary:
    """Compute exact normalized baseline totals and document limitations cleanly.

    Crucially:
    - Never treats CNN/LSTM outputs as verified expected baseline values.
    - For averaging baselines (`trailing_28d_average`, `same_weekday_historical_average`) or
      unequal-length calendar periods, computes `scale_factor = target_days / baseline_days`
      so baseline revenue, profit, quantity, and order counts remain internally consistent and
      reconcile additively across groups.
    """
    target_days = count_calendar_days(plan.target_start_date, plan.target_end_date)
    if plan.baseline_method == "same_weekday_historical_average":
        baseline_days = count_same_weekday_calendar_days(
            plan.comparison_start_date,
            plan.comparison_end_date,
            plan.target_start_date,
        )
    else:
        baseline_days = count_calendar_days(
            plan.comparison_start_date, plan.comparison_end_date
        )

    zero_days = max(0, baseline_days - observed_active_days)
    scale_factor = (
        float(target_days) / float(baseline_days) if baseline_days > 0 else 0.0
    )

    scaled_sales = float(baseline_raw_totals.get("sales", 0.0)) * scale_factor
    scaled_profit = float(baseline_raw_totals.get("profit", 0.0)) * scale_factor
    scaled_quantity = float(baseline_raw_totals.get("quantity", 0.0)) * scale_factor
    scaled_orders = float(baseline_raw_totals.get("unique_orders", 0.0)) * scale_factor

    scaled_aov = (scaled_sales / scaled_orders) if scaled_orders > 0 else 0.0
    scaled_margin = (scaled_profit / scaled_sales * 100.0) if abs(scaled_sales) > 1e-9 else 0.0

    scaled_totals = {
        "sales": round(scaled_sales, 4),
        "profit": round(scaled_profit, 4),
        "quantity": round(scaled_quantity, 4),
        "unique_orders": round(scaled_orders, 4),
        "average_order_value": round(scaled_aov, 4),
        "profit_margin_pct": round(scaled_margin, 4),
        "avg_discount": float(baseline_raw_totals.get("avg_discount", 0.0)),
    }

    limitations = list(plan.warnings)
    if baseline_days == 0 or observed_active_days == 0:
        limitations.append(
            f"Baseline period {plan.comparison_start_date}..{plan.comparison_end_date} contains zero observed transactions."
        )
    if zero_days > 0:
        limitations.append(
            f"Baseline calendar includes {zero_days} zero-transaction days out of {baseline_days} calendar days (preserved rather than omitted)."
        )
    if scale_factor != 1.0 and baseline_days > 0:
        limitations.append(
            f"Baseline totals normalized across {baseline_days} calendar days into a {target_days}-day comparable scale (factor={scale_factor:.4f})."
        )

    suitability_map = {
        "same_weekday_historical_average": (
            "Causal prior same-weekday calendar mean strictly before anomaly date; controls for strong Superstore weekday skew (e.g., Wednesday mean $423.35 vs Monday $2,062.20)."
        ),
        "trailing_28d_average": (
            "Causal 28-day trailing daily average strictly prior to target start; smooths single-day noise."
        ),
        "previous_year_same_period": (
            "Year-over-Year aligned calendar baseline controlling for recurring annual Q4 seasonality."
        ),
        "previous_month": (
            "Sequential prior month baseline; susceptible to seasonal MoM spikes around Q4/Q1 transitions."
        ),
        "previous_week": "Exactly 7 days earlier (matching day of week).",
        "previous_day": "Immediately preceding calendar day (sensitive to day-of-week effect).",
        "explicit": "Explicit user-selected baseline comparison window.",
    }

    return BaselinePeriodSummary(
        baseline_method=plan.baseline_method,
        baseline_start_date=plan.comparison_start_date,
        baseline_end_date=plan.comparison_end_date,
        target_days=target_days,
        baseline_days=baseline_days,
        observed_active_days=observed_active_days,
        zero_sales_days=zero_days,
        scale_factor=scale_factor,
        actual_baseline_raw_totals=dict(baseline_raw_totals),
        scaled_baseline_totals=scaled_totals,
        suitability_note=suitability_map.get(plan.baseline_method, "Historical comparison baseline."),
        limitations=limitations,
    )
