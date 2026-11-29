"""End-to-end offline demonstration of Phase 13 Root Cause Investigator."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from services.investigator import (  # noqa: E402
    InvestigationRequest,
    RootCauseInvestigatorService,
    generate_investigation_charts,
)


def _print_result(title: str, res: object) -> None:
    """Print structured investigation outcome concisely."""
    r = res  # type: ignore[assignment]
    pct_str = f"{r.pct_difference:+.2f}%" if r.pct_difference is not None else "N/A (zero baseline)"
    print(f"\n=== {title} ===")
    print(
        f"ID={r.investigation_id} | Status={r.status} | Type={r.investigation_type} | Metric={r.target_metric}\n"
        f"Target={r.target_period} (${r.actual_value:,.2f}) vs Baseline={r.comparison_period} (${r.baseline_value:,.2f})\n"
        f"Diff={r.absolute_difference:+,.2f} ({pct_str}) | Validated={r.evidence_validation_status['passed']} "
        f"| Queries={len(r.executed_sql_references)} | Time={r.duration_seconds:.3f}s"
    )
    if r.anomaly_context.get("applicable"):
        ac = r.anomaly_context
        print(
            f"Anomaly Meta : model={ac['detector_model']}, score={ac['anomaly_score']}, "
            f"severity={ac['severity']}, model_estimate=${ac.get('model_reconstructed_sales_estimate')}"
        )
    dec = r.decomposition
    print(
        f"Decomp (R=NxAOV): VolContrib=${dec.get('order_volume_contribution', 0):+,.2f}, "
        f"AOVContrib=${dec.get('aov_contribution', 0):+,.2f} (reconciled={dec.get('reconciled')})"
    )
    for dim in ("category", "sub_category", "region", "product"):
        top_items = r.ranked_contributors.get(dim, [])[:2]
        if top_items:
            summary_str = "; ".join(
                f"{x['group_label'][:24]}={x['contribution_abs']:+,.2f} ({x['contributor_role']}, {x['evidence_id']})"
                for x in top_items
            )
            print(f"  [{dim:12s}] {summary_str}")
    if r.retrieved_knowledge_sources:
        cites = ", ".join(f"{s['document_id']}({s['cosine_similarity']:.2f})" for s in r.retrieved_knowledge_sources[:3])
        print(f"  [RAG Cites   ] {cites}")


def main() -> None:
    """Execute all 12 Phase 13 demonstration scenarios, export examples/evidence JSON, & generate charts."""
    svc = RootCauseInvestigatorService()

    r_2014 = svc.investigate_anomaly("2014-03-18")
    _print_result("1. Historical Sales Anomaly: 2014-03-18", r_2014)

    r_2016 = svc.investigate_anomaly("2016-10-02")
    _print_result("2. Historical Sales Anomaly: 2016-10-02", r_2016)

    r_2017 = svc.investigate_anomaly("2017-03-23")
    _print_result("3. Historical Sales Anomaly: 2017-03-23", r_2017)

    r_furn = svc.investigate_category(category="Furniture", target_metric="profit")
    _print_result("4. Furniture Profitability Audit (2017 vs 2016)", r_furn)

    r_growth = svc.investigate_revenue_change("2017-11-01", "2017-11-30")
    _print_result("5. Monthly Revenue Growth: 2017-11 vs 2016-11", r_growth)

    r_reg = svc.investigate_region(target_metric="profit")
    _print_result("6. Regional Profitability Comparison (2017 vs 2016)", r_reg)

    r_disc = svc.investigate_discounts()
    _print_result("7. Discount & Profitability Investigation (2017 vs 2016)", r_disc)
    print(f"   Discount Bands: {r_disc.discount_analysis.get('bands', [])}")

    r_prod = svc.investigate(
        InvestigationRequest(
            investigation_type="loss_making_products",
            target_metric="profit",
            target_start_date="2017-01-01",
            target_end_date="2017-12-30",
        )
    )
    _print_result("8. Product-Level Loss Analysis (2017)", r_prod)

    print("\n=== 9 & 10. RAG METHODOLOGY CITATIONS & EVIDENCE VALIDATION CHECK ===")
    print(f"2014-03-18 RAG Sources : {[s['source_path'] for s in r_2014.retrieved_knowledge_sources]}")
    print(f"Evidence Validation    : {r_2014.evidence_validation_status}")

    r_insuff = svc.investigate(
        InvestigationRequest(
            investigation_type="revenue_growth",
            target_metric="sales",
            target_start_date="2025-01-01",
            target_end_date="2025-01-31",
            comparison_start_date="2017-01-01",
            comparison_end_date="2017-01-31",
        )
    )
    _print_result("11. Insufficient-Data Handling (2025 Future Slice)", r_insuff)

    print("\n=== 12. UNSUPPORTED REQUEST HANDLING ===")
    try:
        svc.create_investigation_plan(
            InvestigationRequest(investigation_type="hack_database", target_metric="sales")
        )
    except ValueError as exc:
        print(f"   Unsupported investigation rejected cleanly: {exc}")

    # Generate charts from actual verified database investigations
    charts_dir = settings.processed_data_dir / "charts"
    yoy_full = svc.investigate_revenue_change("2017-01-01", "2017-12-30")
    chart_paths = generate_investigation_charts(r_2014, yoy_full, charts_dir)
    print("\nCharts saved:", [str(p) for p in chart_paths])

    # Export clean artifact JSONs without customer names/PII
    examples_out = settings.processed_data_dir / "investigation_examples.json"
    evidence_out = settings.processed_data_dir / "investigation_evidence.json"
    examples_payload = {
        "anomaly_2014_03_18": r_2014.to_dict(),
        "anomaly_2016_10_02": r_2016.to_dict(),
        "anomaly_2017_03_23": r_2017.to_dict(),
        "furniture_profitability": r_furn.to_dict(),
        "monthly_growth_2017_11": r_growth.to_dict(),
        "regional_profit_2017": r_reg.to_dict(),
        "discount_audit_2017": r_disc.to_dict(),
        "product_losses_2017": r_prod.to_dict(),
    }
    examples_out.write_text(json.dumps(examples_payload, indent=2), encoding="utf-8")

    evidence_payload = {
        "anomaly_2014_03_18_evidence": r_2014.evidence_records,
        "anomaly_2014_03_18_sql_refs": r_2014.executed_sql_references,
        "yoy_2017_evidence": yoy_full.evidence_records,
        "yoy_2017_sql_refs": yoy_full.executed_sql_references,
    }
    evidence_out.write_text(json.dumps(evidence_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
