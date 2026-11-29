"""Benchmark evaluation runner for Phase 13 Root Cause Investigator."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from services.investigator import (  # noqa: E402
    RootCauseInvestigatorService,
    evaluate_investigator_benchmark,
)


def main() -> None:
    """Evaluate investigator accuracy, reconciliation, latency, and query efficiency."""
    bench_path = settings.processed_data_dir / "investigation_benchmark.json"
    out_path = settings.processed_data_dir / "investigation_evaluation_results.json"

    benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
    service = RootCauseInvestigatorService()
    results = evaluate_investigator_benchmark(service, benchmark["scenarios"])

    payload = {
        "benchmark_version": benchmark["benchmark_version"],
        "evaluation_notes": (
            "Contributors are evaluated strictly within each single target dimension against "
            "independently executed read-only SQLite reference answers."
        ),
        **results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    agg = payload["aggregate_metrics"]
    print("=== PHASE 13 ROOT CAUSE INVESTIGATOR BENCHMARK SUMMARY ===")
    print(f"Total scenarios                : {agg['total_scenarios']}")
    print(f"Status completion match rate   : {agg['completion_rate']:.4f}")
    print(f"Evidence validation pass rate  : {agg['evidence_validation_pass_rate']:.4f}")
    print(f"Financial reconciliation rate  : {agg['financial_reconciliation_pass_rate']:.4f}")
    print(f"Top-1 contributor hit rate     : {agg['top1_contributor_hit_rate']:.4f}")
    print(f"Top-3 contributor hit rate     : {agg['top3_contributor_hit_rate']:.4f}")
    print(f"Top-3 contributor recall       : {agg['top3_contributor_recall']:.4f}")
    print(f"Average investigation latency  : {agg['avg_latency_seconds']:.4f} s")
    print(f"Average SQL query count        : {agg['avg_query_count']:.2f}")

    failed = [
        r
        for r in payload["per_scenario_results"]
        if (not r["status_matched"])
        or (not r["reconciliation_passed"])
        or (r["hit_evaluation"] and r["hit_evaluation"].get("top3_hit") == 0.0)
    ]
    print(f"\nFailed / Mismatched Scenarios  : {len(failed)}")
    for f in failed:
        print(f"  - {f['scenario_id']}: {f}")


if __name__ == "__main__":
    main()
