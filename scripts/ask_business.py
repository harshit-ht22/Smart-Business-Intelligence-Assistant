"""Interactive CLI demo for asking natural-language business questions (Phase 7)."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.text_to_sql import TextToSQLResult, TextToSQLService  # noqa: E402


def print_result(result: TextToSQLResult) -> None:
    """Display generated SQL, validated SQL, result table, timings, and errors."""
    print("\n" + "=" * 70)
    print(f"Question         : {result.question}")
    print(f"Status           : {result.status}")
    print(f"Generated SQL    : {result.generated_sql}")
    print(f"Validated SQL    : {result.validated_sql}")
    print(
        f"Timings (ms)     : gemini={result.gemini_generation_time_ms:.1f}ms, "
        f"sql={result.sql_execution_time_ms:.1f}ms, "
        f"total={result.total_processing_time_ms:.1f}ms"
    )
    if result.error_message:
        print(f"Message / Error  : {result.error_message}")
    if result.is_success:
        print(f"Rows returned    : {result.row_count} (limit={result.applied_limit}, truncated={result.truncated})")
        if result.row_count > 0:
            df = result.to_dataframe()
            print("\n" + df.to_string(index=False))
        else:
            print("\n(No matching rows found.)")
    print("=" * 70)


def main() -> int:
    """Run one-shot or interactive Business Intelligence CLI session."""
    parser = argparse.ArgumentParser(
        description="Ask business questions in natural language (Phase 7 CLI)."
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Optional single question to run non-interactively.",
    )
    args = parser.parse_args()

    service = TextToSQLService()

    if args.question is not None:
        result = service.ask(args.question)
        print_result(result)
        return 0 if result.is_success else 1

    print("Smart Business Intelligence Assistant - Text-to-SQL CLI (Phase 7)")
    print("Type your business question, or 'exit' / 'quit' to stop.\n")

    while True:
        try:
            question = input("Ask BI > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if question.lower() in ("exit", "quit", ":q"):
            print("Goodbye.")
            break

        if not question:
            print("Please enter a non-empty business question.")
            continue

        result = service.ask(question)
        print_result(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
