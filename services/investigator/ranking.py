"""Transparent per-dimension contributor ranking & evidence builder (Phase 13)."""

import pandas as pd

from services.investigator.models import EvidenceRecord, RankedContributor


def rank_dimension_contributors(
    contrib_df: pd.DataFrame,
    dimension: str,
    metric: str,
    target_period: str,
    comparison_period: str,
    sql_reference: str,
    overall_diff: float,
    max_factors: int = 5,
    prioritize_negative: bool = False,
) -> tuple[list[RankedContributor], list[EvidenceRecord]]:
    """Rank contributors strictly within ONE dimension (never mixing dimensions together).

    Uses documented magnitude ranking (`abs(contribution_abs)` or negative profit sorting for
    loss audits) and assigns transparent observed contributor roles without claiming causation.
    """
    if contrib_df.empty:
        return [], []

    work = contrib_df.copy()
    if prioritize_negative and metric in ("profit", "profit_margin_pct"):
        work = work.sort_values(
            ["target_value", "contribution_abs", "group_id"], ascending=[True, True, True]
        ).reset_index(drop=True)
    else:
        work["abs_contrib"] = work["contribution_abs"].abs()
        work = work.sort_values(
            ["abs_contrib", "group_id"], ascending=[False, True]
        ).reset_index(drop=True)

    ranked_list: list[RankedContributor] = []
    evidence_list: list[EvidenceRecord] = []

    top_rows = work.head(max_factors)
    same_dir_count = 0

    for rank_idx, (_, row) in enumerate(top_rows.iterrows(), start=1):
        gid = str(row["group_id"])
        glabel = str(row["group_label"])
        t_val = float(row["target_value"])
        b_val = float(row["baseline_value"])
        diff = float(row["contribution_abs"])
        pct_raw = row["contribution_pct"]
        pct_val = float(pct_raw) if pd.notna(pct_raw) else None
        direction = str(row["direction"])

        if prioritize_negative and t_val < 0:
            role = (
                "Primary observed loss contributor"
                if rank_idx == 1
                else "Secondary observed loss contributor"
            )
        elif (overall_diff > 0 and diff < -1e-9) or (overall_diff < 0 and diff > 1e-9):
            role = "Offsetting factor"
        else:
            same_dir_count += 1
            role = (
                "Primary observed contributor"
                if same_dir_count == 1
                else "Secondary observed contributor"
            )

        pct_change = ((t_val - b_val) / abs(b_val) * 100.0) if abs(b_val) > 1e-9 else None
        ev_id = f"ev_{dimension}_{gid}".replace(" ", "_").replace("/", "-")[:48]

        evidence_list.append(
            EvidenceRecord(
                evidence_id=ev_id,
                metric=metric,
                target_period=target_period,
                comparison_period=comparison_period,
                dimension=dimension,
                group_id=gid,
                actual_value=round(t_val, 4),
                baseline_value=round(b_val, 4),
                difference=round(diff, 4),
                pct_change=round(pct_change, 2) if pct_change is not None else None,
                sql_reference=sql_reference,
                data_source="sqlite_read_only",
                validation_status="VALID",
            )
        )
        ranked_list.append(
            RankedContributor(
                rank=rank_idx,
                dimension=dimension,
                group_id=gid,
                group_label=glabel,
                metric=metric,
                target_value=round(t_val, 2),
                baseline_value=round(b_val, 2),
                contribution_abs=round(diff, 2),
                contribution_pct=round(pct_val, 2) if pct_val is not None else None,
                direction=direction,
                contributor_role=role,
                evidence_id=ev_id,
            )
        )

    return ranked_list, evidence_list
