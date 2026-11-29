"""Evaluate TextToSQLService against the 30-question gold benchmark (Phase 7)."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.text_to_sql import TextToSQLService  # noqa: E402

DEFAULT_GOLD_PATH = PROJECT_ROOT / "tests" / "fixtures" / "text_to_sql_gold.json"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "text_to_sql_eval_results.json"


@dataclass
class CaseEvaluation:
    """Measured outcome for a single gold benchmark question."""

    id: str
    category: str
    question: str
    expected_status: str
    actual_status: str
    generated_sql: str | None
    validated_sql: str | None
    expected_rows: list[list[Any]]
    actual_rows: list[list[Any]]
    sql_generated: bool
    validation_passed: bool
    execution_succeeded: bool
    execution_accurate: bool
    gemini_latency_ms: float
    sql_latency_ms: float
    total_latency_ms: float
    failure_reason: str | None


def _normalize_cell(value: Any) -> Any:
    """Normalize numeric and string values for tolerant comparison."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return value.strip()
    return str(value)


def _cells_match(expected: Any, actual: Any, float_tol: float = 0.05) -> bool:
    """Compare two cell values with floating-point tolerance and string trimming."""
    exp_val = _normalize_cell(expected)
    act_val = _normalize_cell(actual)

    if isinstance(exp_val, float) and isinstance(act_val, float):
        if abs(exp_val - act_val) <= float_tol:
            return True
        # Also allow tiny relative tolerance for large totals
        if abs(exp_val) > 100 and abs(exp_val - act_val) / abs(exp_val) <= 1e-4:
            return True
        return False

    if isinstance(exp_val, str) and isinstance(act_val, str):
        return exp_val.casefold() == act_val.casefold()

    return exp_val == act_val


def _rows_match(
    expected_row: list[Any],
    actual_row: list[Any],
    float_tol: float = 0.05,
) -> bool:
    """Compare expected and actual rows, allowing extra ID/label columns if values align."""
    if len(expected_row) == len(actual_row):
        return all(_cells_match(e, a, float_tol) for e, a in zip(expected_row, actual_row))

    # If model included an extra column (e.g., product_id + product_name + sales)
    # or omitted an ID column when matching expected values, check ordered subsequence.
    if len(actual_row) > len(expected_row):
        idx = 0
        for act_cell in actual_row:
            if idx < len(expected_row) and _cells_match(expected_row[idx], act_cell, float_tol):
                idx += 1
        return idx == len(expected_row)

    return False


def compare_result_sets(
    expected_rows: list[list[Any]],
    actual_rows: list[list[Any]],
    ordered: bool,
    float_tol: float = 0.05,
) -> tuple[bool, str | None]:
    """Compare expected vs actual DB rows accounting for order and float tolerances."""
    if len(expected_rows) != len(actual_rows):
        return (
            False,
            f"Row count mismatch: expected {len(expected_rows)}, got {len(actual_rows)}",
        )

    if not expected_rows:
        return True, None

    if ordered:
        for idx, (exp_row, act_row) in enumerate(zip(expected_rows, actual_rows)):
            if not _rows_match(exp_row, act_row, float_tol):
                return (
                    False,
                    f"Row {idx} mismatch: expected {exp_row}, got {act_row}",
                )
        return True, None

    # Unordered comparison: match each expected row greedily to an unmatched actual row
    remaining = list(actual_rows)
    for exp_row in expected_rows:
        matched_idx = None
        for idx, act_row in enumerate(remaining):
            if _rows_match(exp_row, act_row, float_tol):
                matched_idx = idx
                break
        if matched_idx is None:
            return (
                False,
                f"Expected row not found in unordered results: {exp_row}",
            )
        remaining.pop(matched_idx)

    return True, None


def evaluate_gold_dataset(
    gold_path: Path = DEFAULT_GOLD_PATH,
    output_json_path: Path = DEFAULT_JSON_REPORT_PATH,
    delay_seconds: float = 4.5,
    max_cases: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run live sequential evaluation over gold questions and save detailed metrics."""
    payload = json.loads(gold_path.read_text(encoding="utf-8"))
    gold_cases = payload["gold_questions"]
    if max_cases is not None:
        gold_cases = gold_cases[:max_cases]

    existing_by_id: dict[str, CaseEvaluation] = {}
    if resume and output_json_path.is_file():
        prev = json.loads(output_json_path.read_text(encoding="utf-8"))
        for item in prev.get("cases", []):
            if not (
                item.get("actual_status") == "llm_error"
                and item.get("failure_reason")
                and ("429" in item["failure_reason"] or "rate limit" in item["failure_reason"].lower())
            ):
                existing_by_id[item["id"]] = CaseEvaluation(**item)

    service = TextToSQLService()
    results: list[CaseEvaluation] = []
    rate_limited_stop = False
    made_live_call = False

    for case in gold_cases:
        if case["id"] in existing_by_id:
            results.append(existing_by_id[case["id"]])
            continue

        if made_live_call and delay_seconds > 0:
            time.sleep(delay_seconds)
        made_live_call = True

        res = service.ask(case["question"])

        # Stop cleanly if live Gemini API hits a hard rate limit after retries
        if res.status == "llm_error" and res.error_message and (
            "429" in res.error_message or "rate limit" in res.error_message.lower()
        ):
            rate_limited_stop = True
            results.append(
                CaseEvaluation(
                    id=case["id"],
                    category=case["category"],
                    question=case["question"],
                    expected_status="success",
                    actual_status=res.status,
                    generated_sql=res.generated_sql,
                    validated_sql=res.validated_sql,
                    expected_rows=case["expected_rows"],
                    actual_rows=[list(r) for r in res.rows],
                    sql_generated=False,
                    validation_passed=False,
                    execution_succeeded=False,
                    execution_accurate=False,
                    gemini_latency_ms=res.gemini_generation_time_ms,
                    sql_latency_ms=res.sql_execution_time_ms,
                    total_latency_ms=res.total_processing_time_ms,
                    failure_reason=res.error_message,
                )
            )
            break

        sql_generated = bool(res.generated_sql)
        validation_passed = res.validated_sql is not None and res.status != "validation_error"
        execution_succeeded = res.is_success
        actual_rows_list = [list(r) for r in res.rows]

        accurate = False
        failure_reason = res.error_message
        if execution_succeeded:
            accurate, cmp_err = compare_result_sets(
                expected_rows=case["expected_rows"],
                actual_rows=actual_rows_list,
                ordered=bool(case.get("ordered", False)),
            )
            if not accurate:
                failure_reason = cmp_err

        results.append(
            CaseEvaluation(
                id=case["id"],
                category=case["category"],
                question=case["question"],
                expected_status="success",
                actual_status=res.status,
                generated_sql=res.generated_sql,
                validated_sql=res.validated_sql,
                expected_rows=case["expected_rows"],
                actual_rows=actual_rows_list,
                sql_generated=sql_generated,
                validation_passed=validation_passed,
                execution_succeeded=execution_succeeded,
                execution_accurate=accurate,
                gemini_latency_ms=res.gemini_generation_time_ms,
                sql_latency_ms=res.sql_execution_time_ms,
                total_latency_ms=res.total_processing_time_ms,
                failure_reason=failure_reason,
            )
        )

    evaluated_count = len(results)
    total_gold = len(gold_cases)
    unevaluated_count = total_gold - evaluated_count

    gen_ok = sum(1 for r in results if r.sql_generated)
    val_ok = sum(1 for r in results if r.validation_passed)
    exec_ok = sum(1 for r in results if r.execution_succeeded)
    acc_ok = sum(1 for r in results if r.execution_accurate)

    summary = {
        "total_gold_questions": total_gold,
        "evaluated_count": evaluated_count,
        "unevaluated_count": unevaluated_count,
        "rate_limited_stop": rate_limited_stop,
        "sql_generation_success_rate_pct": round((gen_ok / evaluated_count) * 100, 2) if evaluated_count else 0.0,
        "sql_validation_pass_rate_pct": round((val_ok / evaluated_count) * 100, 2) if evaluated_count else 0.0,
        "sql_execution_success_rate_pct": round((exec_ok / evaluated_count) * 100, 2) if evaluated_count else 0.0,
        "execution_accuracy_pct": round((acc_ok / evaluated_count) * 100, 2) if evaluated_count else 0.0,
        "avg_gemini_latency_ms": round(
            sum(r.gemini_latency_ms for r in results) / evaluated_count, 2
        ) if evaluated_count else 0.0,
        "avg_sql_latency_ms": round(
            sum(r.sql_latency_ms for r in results) / evaluated_count, 2
        ) if evaluated_count else 0.0,
        "avg_end_to_end_latency_ms": round(
            sum(r.total_latency_ms for r in results) / evaluated_count, 2
        ) if evaluated_count else 0.0,
        "counts": {
            "sql_generated": gen_ok,
            "validation_passed": val_ok,
            "execution_succeeded": exec_ok,
            "execution_accurate": acc_ok,
        },
        "cases": [asdict(r) for r in results],
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """CLI entry point for running the 30-question Text-to-SQL gold evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL gold dataset.")
    parser.add_argument("--delay", type=float, default=4.5, help="Delay between live API calls.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap for partial runs.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse previously completed non-rate-limited cases from output JSON.",
    )
    args = parser.parse_args()

    summary = evaluate_gold_dataset(
        delay_seconds=args.delay,
        max_cases=args.max_cases,
        resume=args.resume,
    )
    print("=== TEXT-TO-SQL GOLD EVALUATION SUMMARY ===")
    print(f"Evaluated questions      : {summary['evaluated_count']} / {summary['total_gold_questions']}")
    print(f"SQL generation rate      : {summary['sql_generation_success_rate_pct']:.2f}% ({summary['counts']['sql_generated']}/{summary['evaluated_count']})")
    print(f"SQL validation pass rate : {summary['sql_validation_pass_rate_pct']:.2f}% ({summary['counts']['validation_passed']}/{summary['evaluated_count']})")
    print(f"SQL execution success    : {summary['sql_execution_success_rate_pct']:.2f}% ({summary['counts']['execution_succeeded']}/{summary['evaluated_count']})")
    print(f"Execution accuracy       : {summary['execution_accuracy_pct']:.2f}% ({summary['counts']['execution_accurate']}/{summary['evaluated_count']})")
    print(f"Avg Gemini latency       : {summary['avg_gemini_latency_ms']:.2f} ms")
    print(f"Avg SQL latency          : {summary['avg_sql_latency_ms']:.2f} ms")
    print(f"Avg end-to-end latency   : {summary['avg_end_to_end_latency_ms']:.2f} ms")
    print(f"Saved detailed JSON      : {DEFAULT_JSON_REPORT_PATH}")

    failures = [c for c in summary["cases"] if not c["execution_accurate"]]
    if failures:
        print("\n=== FAILURE CASES ===")
        for fail in failures:
            print(f"  [{fail['id']}] {fail['question']} -> {fail['failure_reason']}")

    return 0 if summary["unevaluated_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
