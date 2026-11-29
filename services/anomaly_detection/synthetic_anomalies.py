"""Reproducible synthetic anomaly injection for fair validation & test evaluation (Phase 11)."""

from typing import Any

import numpy as np
import pandas as pd

SYNTHETIC_ANOMALY_TYPES: tuple[str, ...] = (
    "positive_spike",
    "negative_drop",
    "upward_shift",
    "downward_shift",
    "abnormal_volatility",
)


def _select_non_overlapping_starts(
    rng: np.random.Generator,
    candidate_indices: list[int],
    duration: int,
    occupied: set[int],
    buffer_days: int = 5,
    max_attempts: int = 500,
) -> int | None:
    """Pick an event start index whose `[start, start + duration - 1]` stays outside occupied + buffer."""
    if not candidate_indices:
        return None
    pool = list(candidate_indices)
    for _ in range(max_attempts):
        start = int(rng.choice(pool))
        event_span = range(start, start + duration)
        guard_span = range(start - buffer_days, start + duration + buffer_days)
        if not any(i in occupied for i in guard_span):
            occupied.update(event_span)
            return start
    return None


def inject_synthetic_anomalies(
    base_df: pd.DataFrame,
    seed: int,
    scenario_name: str,
    target_start_date: str | None = None,
    target_end_date: str | None = None,
    min_lead_days: int = 21,
    n_positive_spikes: int = 4,
    n_negative_drops: int = 3,
    n_upward_shifts: int = 2,
    n_downward_shifts: int = 2,
    n_volatility_bursts: int = 2,
    date_col: str = "order_date",
    value_col: str = "sales",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inject independent, non-overlapping synthetic anomalies into a COPY of daily data.

    Guarantees:
    - Original `base_df` is never modified; `original_sales` column preserves untouched ground data.
    - Every injected row keeps non-negative sales (`>= 0.0`) and changes meaningfully so unchanged
      observations are never mistakenly labelled as injected anomalies.
    - Different anomaly types and two magnitude tiers (`moderate`, `strong`) are tested.
    """
    rng = np.random.default_rng(seed)
    df = base_df.copy().sort_values(date_col).reset_index(drop=True)
    df[date_col] = df[date_col].astype(str).str.slice(0, 10)

    df["original_sales"] = df[value_col].astype(float)
    df["is_synthetic_injected"] = 0
    df["anomaly_type"] = "normal"
    df["magnitude_tier"] = "none"
    df["event_id"] = ""

    start_pos = 0
    end_pos = len(df) - 1
    if target_start_date is not None:
        matches = df.index[df[date_col] >= target_start_date].tolist()
        if not matches:
            raise ValueError(f"No rows >= {target_start_date!r}.")
        start_pos = max(int(matches[0]), min_lead_days)
    else:
        start_pos = min_lead_days

    if target_end_date is not None:
        matches = df.index[df[date_col] <= target_end_date].tolist()
        if not matches:
            raise ValueError(f"No rows <= {target_end_date!r}.")
        end_pos = int(matches[-1])

    if end_pos - start_pos < 45:
        raise ValueError("Eligible target window too short for non-overlapping anomaly events.")

    # Use training-scale statistics from rows BEFORE start_pos if available to size additive shifts
    ref_slice = df.iloc[:start_pos]["original_sales"].to_numpy(dtype=float)
    if len(ref_slice) == 0:
        ref_slice = df["original_sales"].to_numpy(dtype=float)
    ref_std = float(np.std(ref_slice)) or 1500.0
    ref_med = float(np.median(ref_slice)) or 500.0

    occupied: set[int] = set()
    events: list[dict[str, Any]] = []
    event_counter = 0

    all_eligible = list(range(start_pos, end_pos - 7))
    # High-baseline single days allow meaningful negative drops (e.g. >= $1,500)
    high_single_eligible = [i for i in all_eligible if float(df.loc[i, "original_sales"]) >= 1500.0]

    # 1. Isolated positive spikes (mix of moderate and strong magnitudes)
    for k in range(n_positive_spikes):
        tier = "moderate" if k % 2 == 0 else "strong"
        pos = _select_non_overlapping_starts(rng, all_eligible, duration=1, occupied=occupied)
        if pos is None:
            continue
        orig = float(df.loc[pos, "original_sales"])
        delta = (
            float(rng.uniform(3.2, 4.2) * ref_std)
            if tier == "moderate"
            else float(rng.uniform(5.5, 7.5) * ref_std)
        )
        new_val = round(max(0.0, orig + delta), 2)
        if abs(new_val - orig) < 100.0:
            continue
        event_counter += 1
        eid = f"{scenario_name}_evt_{event_counter}"
        df.loc[pos, value_col] = new_val
        df.loc[pos, "is_synthetic_injected"] = 1
        df.loc[pos, "anomaly_type"] = "positive_spike"
        df.loc[pos, "magnitude_tier"] = tier
        df.loc[pos, "event_id"] = eid
        events.append(
            {
                "event_id": eid,
                "anomaly_type": "positive_spike",
                "magnitude_tier": tier,
                "start_date": str(df.loc[pos, date_col]),
                "end_date": str(df.loc[pos, date_col]),
                "length_days": 1,
            }
        )

    # 2. Isolated negative drops (on genuinely active days >= $1,500)
    for k in range(n_negative_drops):
        tier = "moderate" if k % 2 == 0 else "strong"
        pos = _select_non_overlapping_starts(rng, high_single_eligible, duration=1, occupied=occupied)
        if pos is None:
            continue
        orig = float(df.loc[pos, "original_sales"])
        factor = float(rng.uniform(0.12, 0.25)) if tier == "moderate" else float(rng.uniform(0.01, 0.06))
        new_val = round(max(0.0, orig * factor), 2)
        if orig - new_val < 500.0:
            continue
        event_counter += 1
        eid = f"{scenario_name}_evt_{event_counter}"
        df.loc[pos, value_col] = new_val
        df.loc[pos, "is_synthetic_injected"] = 1
        df.loc[pos, "anomaly_type"] = "negative_drop"
        df.loc[pos, "magnitude_tier"] = tier
        df.loc[pos, "event_id"] = eid
        events.append(
            {
                "event_id": eid,
                "anomaly_type": "negative_drop",
                "magnitude_tier": tier,
                "start_date": str(df.loc[pos, date_col]),
                "end_date": str(df.loc[pos, date_col]),
                "length_days": 1,
            }
        )

    # 3. Sustained upward level shifts (3 to 4 consecutive days)
    for k in range(n_upward_shifts):
        tier = "moderate" if k == 0 else "strong"
        dur = 3 if k == 0 else 4
        pos = _select_non_overlapping_starts(rng, all_eligible, duration=dur, occupied=occupied)
        if pos is None:
            continue
        add_shift = (
            float(rng.uniform(2.8, 3.6) * ref_std)
            if tier == "moderate"
            else float(rng.uniform(4.5, 5.8) * ref_std)
        )
        event_counter += 1
        eid = f"{scenario_name}_evt_{event_counter}"
        for offset in range(dur):
            idx = pos + offset
            df.loc[idx, value_col] = round(float(df.loc[idx, "original_sales"]) + add_shift, 2)
            df.loc[idx, "is_synthetic_injected"] = 1
            df.loc[idx, "anomaly_type"] = "upward_shift"
            df.loc[idx, "magnitude_tier"] = tier
            df.loc[idx, "event_id"] = eid
        events.append(
            {
                "event_id": eid,
                "anomaly_type": "upward_shift",
                "magnitude_tier": tier,
                "start_date": str(df.loc[pos, date_col]),
                "end_date": str(df.loc[pos + dur - 1, date_col]),
                "length_days": dur,
            }
        )

    # 4. Sustained downward level shifts (3 days where active baseline exists)
    down_candidates = [
        i
        for i in all_eligible
        if np.min(df.loc[i : i + 2, "original_sales"].to_numpy(dtype=float)) >= 400.0
    ]
    for k in range(n_downward_shifts):
        tier = "moderate" if k == 0 else "strong"
        dur = 3
        pos = _select_non_overlapping_starts(rng, down_candidates, duration=dur, occupied=occupied)
        if pos is None:
            continue
        scale = 0.22 if tier == "moderate" else 0.05
        event_counter += 1
        eid = f"{scenario_name}_evt_{event_counter}"
        injected_any = False
        for offset in range(dur):
            idx = pos + offset
            orig = float(df.loc[idx, "original_sales"])
            new_val = round(max(0.0, orig * scale), 2)
            if orig - new_val >= 100.0:
                df.loc[idx, value_col] = new_val
                df.loc[idx, "is_synthetic_injected"] = 1
                df.loc[idx, "anomaly_type"] = "downward_shift"
                df.loc[idx, "magnitude_tier"] = tier
                df.loc[idx, "event_id"] = eid
                injected_any = True
        if injected_any:
            events.append(
                {
                    "event_id": eid,
                    "anomaly_type": "downward_shift",
                    "magnitude_tier": tier,
                    "start_date": str(df.loc[pos, date_col]),
                    "end_date": str(df.loc[pos + dur - 1, date_col]),
                    "length_days": dur,
                }
            )

    # 5. Abnormal volatility bursts (5 days alternating extreme surge and suppression)
    for k in range(n_volatility_bursts):
        tier = "moderate" if k == 0 else "strong"
        dur = 5
        pos = _select_non_overlapping_starts(rng, all_eligible, duration=dur, occupied=occupied)
        if pos is None:
            continue
        event_counter += 1
        eid = f"{scenario_name}_evt_{event_counter}"
        high_mult = 2.6 if tier == "moderate" else 4.2
        for offset in range(dur):
            idx = pos + offset
            orig = float(df.loc[idx, "original_sales"])
            if offset % 2 == 0:
                new_val = round(max(orig, ref_med) + high_mult * ref_std, 2)
            else:
                new_val = round(max(0.0, orig * 0.05), 2)
            # Only label days that actually altered meaningfully from original_sales
            if abs(new_val - orig) >= 150.0:
                df.loc[idx, value_col] = new_val
                df.loc[idx, "is_synthetic_injected"] = 1
                df.loc[idx, "anomaly_type"] = "abnormal_volatility"
                df.loc[idx, "magnitude_tier"] = tier
                df.loc[idx, "event_id"] = eid
        events.append(
            {
                "event_id": eid,
                "anomaly_type": "abnormal_volatility",
                "magnitude_tier": tier,
                "start_date": str(df.loc[pos, date_col]),
                "end_date": str(df.loc[pos + dur - 1, date_col]),
                "length_days": dur,
            }
        )

    metadata = {
        "scenario_name": scenario_name,
        "seed": seed,
        "target_date_range": [
            str(df.loc[start_pos, date_col]),
            str(df.loc[end_pos, date_col]),
        ],
        "total_injected_days": int(df["is_synthetic_injected"].sum()),
        "counts_by_type": {
            t: int((df["anomaly_type"] == t).sum()) for t in SYNTHETIC_ANOMALY_TYPES
        },
        "events": events,
        "important_note": (
            "Synthetic labels mark known injected perturbations only; unlabelled (0) historical "
            "days may still contain unknown natural business anomalies."
        ),
    }
    return df, metadata
