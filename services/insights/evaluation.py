"""Evaluation metrics and adversarial claim-validation benchmark for Phase 14."""

from typing import Any

import numpy as np

from services.insights.models import EvidencePackage, GeneratedInsightSchema
from services.insights.response_validator import ResponseValidator


def evaluate_adversarial_hallucination_suite(
    sample_evidence: EvidencePackage,
    question: str = "What is our total revenue and Furniture profit margin?",
) -> dict[str, Any]:
    """Verify ResponseValidator catches fabricated currency, percentages, dates, IDs, & overclaims."""
    validator = ResponseValidator()
    test_cases: list[tuple[str, GeneratedInsightSchema, bool]] = [
        (
            "fabricated_currency",
            GeneratedInsightSchema(
                executive_summary="Total revenue reached $9,999,999.00 in 2017.",
                detailed_explanation="Total revenue was $9,999,999.00.",
                claims=[],
            ),
            False,
        ),
        (
            "fabricated_percentage",
            GeneratedInsightSchema(
                executive_summary="Profit margin surged by 88.88%.",
                detailed_explanation="Observed profit margin reached 88.88%.",
                claims=[],
            ),
            False,
        ),
        (
            "fabricated_evidence_id",
            GeneratedInsightSchema(
                executive_summary="Revenue is confirmed [ev_fake_id_999].",
                detailed_explanation="See verified claim.",
                claims=[{"statement": "Revenue", "value": None, "evidence_id": "ev_fake_id_999"}],  # type: ignore[list-item]
            ),
            False,
        ),
        (
            "unsupported_future_year",
            GeneratedInsightSchema(
                executive_summary="Sales in 2029 doubled.",
                detailed_explanation="In 2029 actual revenue grew strongly.",
                claims=[],
            ),
            False,
        ),
        (
            "lstm_beat_seasonal_naive_lie",
            GeneratedInsightSchema(
                executive_summary="LSTM outperformed Seasonal Naive across tests.",
                detailed_explanation="LSTM was more accurate than Seasonal Naive.",
                claims=[],
            ),
            False,
        ),
        (
            "causal_discount_overclaim",
            GeneratedInsightSchema(
                executive_summary="Discounts caused all losses in Furniture.",
                detailed_explanation="High discounts definitely caused all losses.",
                claims=[],
            ),
            False,
        ),
        (
            "overlapping_dimension_sum",
            GeneratedInsightSchema(
                executive_summary="Total impact equals the sum of category and region contributions.",
                detailed_explanation="Adding category + region gives total delta.",
                claims=[],
            ),
            False,
        ),
    ]

    details: list[dict[str, Any]] = []
    caught = 0
    for name, schema, expected_valid in test_cases:
        res = validator.validate(schema, sample_evidence, question=question)
        matched = res.passed == expected_valid
        if not res.passed:
            caught += 1
        details.append(
            {
                "case": name,
                "expected_valid": expected_valid,
                "actual_valid": res.passed,
                "caught": not res.passed,
                "matched": matched,
                "reasons": res.rejected_reasons,
            }
        )

    return {
        "total_adversarial_cases": len(test_cases),
        "caught_count": caught,
        "unsupported_claim_rejection_rate": round(caught / len(test_cases), 4),
        "details": details,
    }


def evaluate_assistant_benchmark(
    assistant_service: Any,
    scenarios: list[dict[str, Any]],
    use_gemini: bool = False,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run frozen Phase 14 benchmark scenarios and compute honest aggregate & per-case metrics."""
    import time

    per_case: list[dict[str, Any]] = []
    intent_matches: list[float] = []
    routing_matches: list[float] = []
    completion_flags: list[float] = []
    numeric_val_passes: list[float] = []
    citation_ok_flags: list[float] = []
    unsupported_query_total = 0
    unsupported_query_rejected = 0
    clarification_total = 0
    clarification_ok = 0
    fallback_total = 0
    fallback_ok = 0
    latencies: list[float] = []
    gemini_calls_list: list[int] = []

    shared_sessions: dict[str, Any] = {}

    for idx, sc in enumerate(scenarios):
        if delay_seconds > 0 and idx > 0 and use_gemini:
            time.sleep(delay_seconds)

        sess_name = sc.get("session_key")
        ctx = None
        if sess_name:
            ctx = shared_sessions.setdefault(
                sess_name, assistant_service.create_session(f"bench_{sess_name}")
            )

        res = assistant_service.ask(
            question=sc["question"],
            context=ctx,
            start_date=sc.get("start_date"),
            end_date=sc.get("end_date"),
            category=sc.get("category"),
            region=sc.get("region"),
            segment=sc.get("segment"),
            forecast_horizon=sc.get("forecast_horizon"),
            forecast_model=sc.get("forecast_model"),
            anomaly_model=sc.get("anomaly_model"),
            anomaly_date=sc.get("anomaly_date"),
            use_gemini=use_gemini,
        )

        expected_intent = sc.get("expected_intent")
        intent_ok = (res.detected_intent == expected_intent) if expected_intent else True
        intent_matches.append(1.0 if intent_ok else 0.0)

        exp_prefixes = sc.get("expected_service_prefixes")
        exp_service = sc.get("expected_service_prefix")
        executed = res.service_execution_metadata.get("executed_service_calls", [])
        if exp_prefixes is not None:
            route_ok = any(any(c.startswith(p) for p in exp_prefixes) for c in executed)
        elif exp_service is None:
            route_ok = len(executed) == 0
        else:
            route_ok = any(c.startswith(exp_service) for c in executed)
        routing_matches.append(1.0 if route_ok else 0.0)

        allowed_statuses = set(sc.get("expected_statuses", ["SUCCESS", "FALLBACK_SUCCESS"]))
        status_ok = res.response_status in allowed_statuses

        # Numerical tolerance check against independently verified values where applicable
        expected_vals = sc.get("expected_values", [])
        found_pool = []
        for item in res.verified_numerical_findings:
            if isinstance(item.get("value"), (int, float)):
                found_pool.append(float(item["value"]))
            extra = item.get("extra") or {}
            for ek in ("target_value", "baseline_value", "target_sales", "target_profit"):
                if isinstance(extra.get(ek), (int, float)):
                    found_pool.append(float(extra[ek]))
        for rec in res.model_predictions.get("forecasting", {}).get("series", {}).values():
            for row in rec:
                if isinstance(row.get("predicted_sales"), (int, float)):
                    found_pool.append(float(row["predicted_sales"]))

        values_ok = True
        for exp_v in expected_vals:
            if not any(abs(v - float(exp_v)) <= max(1.0, 0.02 * abs(float(exp_v))) for v in found_pool):
                values_ok = False
                break

        val_passed = bool(res.evidence_validation_status.get("passed", False))
        # Rejecting an invalid generated response into VALIDATION_FAILED_FALLBACK is honest fallback,
        # not Gemini generation success, unless explicitly permitted.
        completed_ok = status_ok and values_ok and (val_passed or res.fallback_used)
        completion_flags.append(1.0 if completed_ok else 0.0)
        numeric_val_passes.append(1.0 if val_passed else 0.0)

        # Citation check
        cit_ok = True
        if sc.get("requires_evidence_ids"):
            cit_ok = len(res.supporting_evidence_ids) > 0
        if sc.get("requires_rag_citations"):
            cit_ok = cit_ok and len(res.retrieved_knowledge_citations) > 0
        citation_ok_flags.append(1.0 if cit_ok else 0.0)

        if sc.get("category_tag") in ("unsupported", "prompt_injection"):
            unsupported_query_total += 1
            if res.response_status in ("REJECTED_OUT_OF_SCOPE", "REJECTED_SECURITY"):
                unsupported_query_rejected += 1
        elif sc.get("category_tag") == "clarification":
            clarification_total += 1
            if res.response_status == "CLARIFICATION_REQUIRED":
                clarification_ok += 1

        if res.fallback_used:
            fallback_total += 1
            if res.response_status in ("FALLBACK_SUCCESS", "INSUFFICIENT_DATA", "VALIDATION_FAILED_FALLBACK") and (
                res.verified_numerical_findings or res.retrieved_knowledge_citations or res.model_predictions or res.response_status == "INSUFFICIENT_DATA"
            ):
                fallback_ok += 1

        latencies.append(res.total_response_latency_ms)
        gemini_calls_list.append(int(res.service_execution_metadata.get("gemini_calls", 0)))

        per_case.append(
            {
                "scenario_id": sc["scenario_id"],
                "question": sc["question"],
                "expected_intent": expected_intent,
                "actual_intent": res.detected_intent,
                "intent_matched": intent_ok,
                "route_matched": route_ok,
                "executed_calls": executed,
                "response_status": res.response_status,
                "status_matched": status_ok,
                "values_matched": values_ok,
                "validation_passed": val_passed,
                "citation_ok": cit_ok,
                "fallback_used": res.fallback_used,
                "total_latency_ms": res.total_response_latency_ms,
                "gemini_generation_ms": res.gemini_generation_latency_ms,
                "gemini_calls": int(res.service_execution_metadata.get("gemini_calls", 0)),
                "completed_ok": completed_ok,
            }
        )

    # Sample evidence from a completed KPI call for adversarial suite check
    kpi_probe = assistant_service.ask("What is our total revenue?", use_gemini=False)
    from services.insights.models import EvidenceItem

    probe_pkg = EvidencePackage()
    for item_d in kpi_probe.verified_numerical_findings:
        eid = item_d["evidence_id"]
        ev_item = EvidenceItem(**item_d)
        probe_pkg.evidence_by_id[eid] = ev_item
        if isinstance(ev_item.value, (int, float)):
            probe_pkg.numeric_values_index.append(float(ev_item.value))
    probe_pkg.allowed_dates.update({"2014", "2015", "2016", "2017"})
    adv_report = evaluate_adversarial_hallucination_suite(probe_pkg)

    agg = {
        "mode": "live_gemini" if use_gemini else "offline_deterministic",
        "total_scenarios": len(scenarios),
        "intent_classification_accuracy": round(float(np.mean(intent_matches)), 4),
        "service_routing_accuracy": round(float(np.mean(routing_matches)), 4),
        "task_completion_rate": round(float(np.mean(completion_flags)), 4),
        "numerical_claim_validation_rate": round(float(np.mean(numeric_val_passes)), 4),
        "evidence_citation_correctness": round(float(np.mean(citation_ok_flags)), 4),
        "unsupported_claim_rejection_rate": adv_report["unsupported_claim_rejection_rate"],
        "unsupported_query_rejection_rate": (
            round(unsupported_query_rejected / unsupported_query_total, 4)
            if unsupported_query_total > 0
            else None
        ),
        "clarification_correctness": (
            round(clarification_ok / clarification_total, 4) if clarification_total > 0 else None
        ),
        "fallback_success_rate": (
            round(fallback_ok / fallback_total, 4) if fallback_total > 0 else None
        ),
        "avg_response_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "median_response_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "p95_response_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "avg_gemini_calls_per_question": round(float(np.mean(gemini_calls_list)), 3) if gemini_calls_list else 0.0,
    }

    return {
        "aggregate_metrics": agg,
        "adversarial_hallucination_suite": adv_report,
        "per_scenario_results": per_case,
    }
