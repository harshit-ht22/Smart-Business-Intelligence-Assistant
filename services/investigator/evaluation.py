"""Benchmark evaluation metrics for Phase 13 Root Cause Investigator."""

from typing import Any

import numpy as np

from services.investigator.models import InvestigationRequest


def evaluate_scenario_hits(
    expected_dimension: str,
    expected_top_groups: list[str],
    ranked_groups: list[str],
    k: int = 3,
) -> dict[str, Any]:
    """Evaluate Top-1 hit, Top-3 hit, and Top-K recall within one target dimension."""
    if not expected_top_groups:
        return {"top1_hit": None, "top3_hit": None, "topk_recall": None}
    expected_set = set(expected_top_groups)
    top1 = 1.0 if (ranked_groups and ranked_groups[0] in expected_set) else 0.0
    top3 = 1.0 if any(g in expected_set for g in ranked_groups[:3]) else 0.0
    hits_k = len(set(ranked_groups[:k]) & expected_set)
    recall_k = hits_k / len(expected_set)
    return {
        "dimension": expected_dimension,
        "top1_hit": top1,
        "top3_hit": top3,
        "topk_recall": recall_k,
        "expected": expected_top_groups,
        "predicted_top3": ranked_groups[:3],
    }


def evaluate_investigator_benchmark(
    investigator_service: Any,
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run all frozen benchmark scenarios and calculate aggregate & per-scenario metrics."""
    per_scenario: list[dict[str, Any]] = []
    top1_hits: list[float] = []
    top3_hits: list[float] = []
    topk_recalls: list[float] = []
    val_passes: list[float] = []
    reconcile_passes: list[float] = []
    completed_flags: list[float] = []
    latencies: list[float] = []
    query_counts: list[int] = []

    for sc in scenarios:
        req = InvestigationRequest(**sc["request"])
        expected_status = sc.get("expected_status", "COMPLETED")
        res = investigator_service.investigate(req)

        status_ok = res.status == expected_status
        val_ok = bool(res.evidence_validation_status.get("passed", False))
        # Check financial reconciliation checks specifically
        checks = res.evidence_validation_status.get("checks", [])
        rec_checks = [c for c in checks if str(c["check"]).startswith("reconcile_") or "decomposition" in str(c["check"])]
        rec_ok = all(c["passed"] for c in rec_checks) if rec_checks else val_ok

        latencies.append(res.duration_seconds)
        query_counts.append(len(res.executed_sql_references))
        val_passes.append(1.0 if val_ok else 0.0)
        reconcile_passes.append(1.0 if rec_ok else 0.0)
        completed_flags.append(1.0 if status_ok else 0.0)

        hit_info: dict[str, Any] = {}
        exp_dim = sc.get("expected_dimension")
        exp_groups = sc.get("expected_top_groups", [])
        if exp_dim and exp_groups and expected_status == "COMPLETED":
            ranked = [r["group_id"] for r in res.ranked_contributors.get(exp_dim, [])]
            hit_info = evaluate_scenario_hits(exp_dim, exp_groups, ranked, k=3)
            if hit_info["top1_hit"] is not None:
                top1_hits.append(float(hit_info["top1_hit"]))
                top3_hits.append(float(hit_info["top3_hit"]))
                topk_recalls.append(float(hit_info["topk_recall"]))

        per_scenario.append(
            {
                "scenario_id": sc["scenario_id"],
                "description": sc["description"],
                "expected_status": expected_status,
                "actual_status": res.status,
                "status_matched": status_ok,
                "validation_passed": val_ok,
                "reconciliation_passed": rec_ok,
                "actual_value": res.actual_value,
                "baseline_value": res.baseline_value,
                "duration_seconds": res.duration_seconds,
                "query_count": len(res.executed_sql_references),
                "hit_evaluation": hit_info,
            }
        )

    agg = {
        "total_scenarios": len(scenarios),
        "completion_rate": round(float(np.mean(completed_flags)), 4) if completed_flags else 0.0,
        "evidence_validation_pass_rate": round(float(np.mean(val_passes)), 4) if val_passes else 0.0,
        "financial_reconciliation_pass_rate": round(float(np.mean(reconcile_passes)), 4) if reconcile_passes else 0.0,
        "top1_contributor_hit_rate": round(float(np.mean(top1_hits)), 4) if top1_hits else None,
        "top3_contributor_hit_rate": round(float(np.mean(top3_hits)), 4) if top3_hits else None,
        "top3_contributor_recall": round(float(np.mean(topk_recalls)), 4) if topk_recalls else None,
        "avg_latency_seconds": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        "avg_query_count": round(float(np.mean(query_counts)), 2) if query_counts else 0.0,
    }
    return {
        "aggregate_metrics": agg,
        "per_scenario_results": per_scenario,
    }
