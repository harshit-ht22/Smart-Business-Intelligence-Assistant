"""Evaluate Phase 14 Unified Business Assistant across 34 benchmark scenarios & adversarial claims."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings
from services.insights import BusinessAssistantService, evaluate_assistant_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 14 BusinessAssistantService.")
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Evaluation mode: 'offline' deterministic/fallback or 'live' Gemini API.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on scenario count (useful for live quota).")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated scenario IDs to run (e.g., ins_01,ins_05,ins_10,ins_14,ins_20,ins_22).",
    )
    parser.add_argument("--delay", type=float, default=4.5, help="Delay seconds between live Gemini calls (default 4.5s for 15 RPM Free Tier).")
    args = parser.parse_args()

    benchmark_path = PROJECT_ROOT / "tests" / "fixtures" / "insights_benchmark.json"
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    scenarios = payload["scenarios"]
    if args.scenarios:
        selected = {s.strip() for s in args.scenarios.split(",") if s.strip()}
        scenarios = [sc for sc in scenarios if sc["scenario_id"] in selected]
    elif args.mode == "live" and args.limit is None:
        # Default bounded representative live slice spanning SQL, Analytics, Forecast, Anomaly, Investigator, RAG, Recs, & Multi-step
        default_live = {"ins_01", "ins_05", "ins_10", "ins_12", "ins_14", "ins_20", "ins_22", "ins_24"}
        scenarios = [sc for sc in scenarios if sc["scenario_id"] in default_live]
    if args.limit is not None:
        scenarios = scenarios[: args.limit]

    use_gemini = args.mode == "live"
    svc = BusinessAssistantService(auto_init_gemini=use_gemini)
    report = evaluate_assistant_benchmark(
        svc,
        scenarios,
        use_gemini=use_gemini,
        delay_seconds=args.delay if use_gemini else 0.0,
    )

    agg = report["aggregate_metrics"]
    adv = report["adversarial_hallucination_suite"]

    eval_filename = "insights_live_evaluation_results.json" if use_gemini else "insights_evaluation_results.json"
    eval_out = settings.processed_data_dir / eval_filename
    perf_out = settings.processed_data_dir / "insights_performance_metrics.json"
    fail_out = settings.processed_data_dir / "insights_validation_failures.json"

    eval_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    existing_perf = json.loads(perf_out.read_text(encoding="utf-8")) if perf_out.is_file() else {}
    existing_perf[agg["mode"]] = {
        "gemini_model": svc.gemini_client.model if svc.gemini_client else "offline_deterministic",
        "scenarios_evaluated": agg["total_scenarios"],
        "avg_response_latency_ms": agg["avg_response_latency_ms"],
        "median_response_latency_ms": agg["median_response_latency_ms"],
        "p95_response_latency_ms": agg["p95_response_latency_ms"],
        "avg_gemini_calls_per_question": agg["avg_gemini_calls_per_question"],
        "per_scenario_latency": [
            {
                "scenario_id": r["scenario_id"],
                "intent": r["actual_intent"],
                "status": r["response_status"],
                "total_latency_ms": r["total_latency_ms"],
                "gemini_generation_ms": r["gemini_generation_ms"],
                "gemini_calls": r["gemini_calls"],
            }
            for r in report["per_scenario_results"]
        ],
    }
    perf_out.write_text(json.dumps(existing_perf, indent=2), encoding="utf-8")

    existing_fail = json.loads(fail_out.read_text(encoding="utf-8")) if fail_out.is_file() else {}
    failures = [r for r in report["per_scenario_results"] if not r["completed_ok"] or not r["intent_matched"] or not r["route_matched"]]
    existing_fail[agg["mode"]] = {
        "adversarial_hallucination_suite": adv,
        "benchmark_failures": failures,
    }
    fail_out.write_text(json.dumps(existing_fail, indent=2), encoding="utf-8")

    print("=== PHASE 14 UNIFIED ASSISTANT BENCHMARK SUMMARY ===")
    for k, v in agg.items():
        print(f"  {k:<35}: {v}")
    print(f"  adversarial_claims_caught          : {adv['caught_count']}/{adv['total_adversarial_cases']}")
    print(f"  failed_benchmark_scenarios         : {len(failures)}")
    if failures:
        for f in failures:
            print(f"    - {f['scenario_id']}: {f}")


if __name__ == "__main__":
    main()
