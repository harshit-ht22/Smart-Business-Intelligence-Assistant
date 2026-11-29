"""Reusable EvidenceValidator verifying numerical reconciliation & cross-service consistency (Phase 13)."""

from typing import Any

from services.analytics.filters import AnalyticsFilters
from services.analytics.service import AnalyticsService
from services.investigator.models import ADDITIVE_METRICS, EvidenceRecord, InvestigationPlan


class EvidenceValidator:
    """Builds structured EvidenceRecords and audits math, date bounds, joins, & reconciliation."""

    def __init__(self, analytics_service: AnalyticsService | None = None) -> None:
        self.analytics = analytics_service

    def validate_and_record(
        self,
        plan: InvestigationPlan,
        actual_totals: dict[str, float],
        baseline_scaled_totals: dict[str, float],
        contribution_summaries: list[dict[str, Any]],
        decomposition: dict[str, Any],
        truncation_flags: dict[str, bool],
        sql_refs: list[dict[str, Any]],
        records: list[EvidenceRecord],
    ) -> dict[str, Any]:
        """Run integrity assertions over computed evidence and flag inconsistencies cleanly."""
        checks: list[dict[str, Any]] = []
        failed_reasons: list[str] = []

        # 1. Zero SQL truncation across every dimension query
        truncated_dims = [dim for dim, is_trunc in truncation_flags.items() if is_trunc]
        trunc_ok = len(truncated_dims) == 0
        checks.append({"check": "zero_row_limit_truncation", "passed": trunc_ok, "truncated_dims": truncated_dims})
        if not trunc_ok:
            failed_reasons.append(f"Row-limit truncation occurred on dimensions: {truncated_dims}")

        # 2. Additive contribution reconciliation within each evaluated dimension
        if plan.target_metric in ADDITIVE_METRICS:
            for cs in contribution_summaries:
                ok = bool(cs.get("reconciled", False))
                checks.append(
                    {
                        "check": f"reconcile_{cs['dimension']}_{cs['metric']}",
                        "passed": ok,
                        "residual": cs.get("unreconciled_residual"),
                    }
                )
                if not ok:
                    failed_reasons.append(
                        f"Dimension {cs['dimension']} residual={cs.get('unreconciled_residual')} exceeded tolerance."
                    )

        # 3. Revenue = Orders * AOV decomposition reconciliation
        if decomposition:
            decomp_ok = bool(decomposition.get("reconciled", False))
            checks.append(
                {
                    "check": "order_aov_decomposition_reconciliation",
                    "passed": decomp_ok,
                    "residual": decomposition.get("residual"),
                }
            )
            if not decomp_ok:
                failed_reasons.append(
                    f"Order-AOV decomposition residual={decomposition.get('residual')} exceeded tolerance."
                )

        # 4. Internal KPI ratio consistency (profit margin & AOV)
        sales = float(actual_totals.get("sales", 0.0))
        profit = float(actual_totals.get("profit", 0.0))
        orders = float(actual_totals.get("unique_orders", 0.0))
        expected_margin = (profit / sales * 100.0) if abs(sales) > 1e-9 else 0.0
        margin_ok = abs(expected_margin - float(actual_totals.get("profit_margin_pct", 0.0))) <= 1e-3
        expected_aov = (sales / orders) if orders > 0 else 0.0
        aov_ok = abs(expected_aov - float(actual_totals.get("average_order_value", 0.0))) <= 1e-3
        checks.append({"check": "kpi_ratio_formulas", "passed": margin_ok and aov_ok})
        if not (margin_ok and aov_ok):
            failed_reasons.append("Computed profit_margin_pct or AOV diverges from verified formulas.")

        # 5. Cross-check against existing Phase 8 AnalyticsService for target period totals
        analytics_ok = True
        if self.analytics is not None:
            filters = AnalyticsFilters(
                start_date=plan.target_start_date,
                end_date=plan.target_end_date,
                category=plan.filters_applied.get("category"),
                sub_category=plan.filters_applied.get("sub_category"),
                region=plan.filters_applied.get("region"),
                segment=plan.filters_applied.get("segment"),
            )
            kpi = self.analytics.get_overview_kpis(filters=filters)
            analytics_ok = (
                abs(kpi.total_revenue - sales) <= 0.05
                and abs(kpi.total_profit - profit) <= 0.05
                and abs(kpi.total_orders - orders) < 1
            )
            checks.append(
                {
                    "check": "analytics_service_cross_check",
                    "passed": analytics_ok,
                    "analytics_revenue": round(kpi.total_revenue, 2),
                    "investigator_revenue": round(sales, 2),
                }
            )
            if not analytics_ok:
                failed_reasons.append(
                    f"Totals diverge from AnalyticsService ({kpi.total_revenue:.2f} vs {sales:.2f})."
                )

        # 6. Verify every EvidenceRecord has valid SQL reference
        valid_sql_tags = {ref["query_tag"] for ref in sql_refs}
        orphan_evidence = [e.evidence_id for e in records if e.sql_reference not in valid_sql_tags]
        attr_ok = len(orphan_evidence) == 0
        checks.append({"check": "evidence_sql_attribution", "passed": attr_ok})
        if not attr_ok:
            failed_reasons.append(f"Evidence records missing SQL references: {orphan_evidence}")

        all_passed = all(c["passed"] for c in checks)
        return {
            "passed": all_passed,
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["passed"]),
            "failed_reasons": failed_reasons,
            "checks": checks,
        }
