"""Mocked unit tests for the Phase 7 Text-to-SQL pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from database import DatabaseService
from services.gemini_client import GeminiRateLimitError
from services.sql_safety import SQLSafetyValidator
from services.text_to_sql import (
    LLMGeneratedSQL,
    TextToSQLResult,
    TextToSQLService,
    build_text_to_sql_prompt,
    get_schema_context,
    parse_llm_sql_response,
)


class FakeGeminiClient:
    """Programmable mock GeminiClient returning queued text outputs or raising errors."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def generate_text(self, *, prompt: str, **kwargs: object) -> str:
        self.prompts.append(prompt)
        self.calls.append({"prompt": prompt, **kwargs})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return str(item)


def test_schema_context_contains_required_tables_rules_and_no_raw_rows() -> None:
    """Verify schema context documents all 5 tables, rules, and date range cleanly."""
    ctx = get_schema_context()
    for table in ("customers", "locations", "products", "orders", "order_items"):
        assert table in ctx
    assert "SUM(order_items.sales)" in ctx
    assert "SUM(order_items.profit)" in ctx
    assert "COUNT(DISTINCT" in ctx
    assert "2014-01-03" in ctx
    assert "2017-12-30" in ctx
    assert "orders.location_id = locations.location_id" in ctx
    # Confirm raw personal records are not embedded
    assert "Claire Gute" not in ctx


def test_prompt_construction_wraps_question_as_untrusted() -> None:
    """Verify prompt includes schema, examples, and untrusted question tags."""
    prompt = build_text_to_sql_prompt("What is total revenue?")
    assert "order_items" in prompt
    assert "<question>" in prompt
    assert "What is total revenue?" in prompt
    assert "untrusted" in prompt.lower()


def test_parse_llm_sql_response_handles_valid_json_and_fences() -> None:
    """Verify JSON parsing works for raw JSON and fenced JSON blocks."""
    raw = '```json\n{"status": "ok", "sql": "SELECT COUNT(*) FROM orders", "reason": null}\n```'
    parsed = parse_llm_sql_response(raw)
    assert isinstance(parsed, LLMGeneratedSQL)
    assert parsed.status == "ok"
    assert parsed.sql == "SELECT COUNT(*) FROM orders"

    with pytest.raises(ValueError):
        parse_llm_sql_response("not json at all")


def test_valid_question_executes_against_real_readonly_db() -> None:
    """Verify full valid flow: prompt -> Gemini mock -> validator -> DatabaseService -> DataFrame."""
    fake_gemini = FakeGeminiClient(
        [
            '{"status": "ok", "sql": "SELECT ROUND(SUM(sales), 2) AS total_sales FROM order_items", "reason": null}'
        ]
    )
    service = TextToSQLService(
        gemini_client=fake_gemini,
        db_service=DatabaseService(),
        validator=SQLSafetyValidator(),
    )

    result = service.ask("What is the total revenue?")
    assert isinstance(result, TextToSQLResult)
    assert result.status == "success"
    assert result.is_success
    assert result.columns == ["total_sales"]
    assert result.rows == [(2297200.86,)]
    assert result.row_count == 1
    assert result.validated_sql is not None
    assert "LIMIT" in result.validated_sql
    assert result.gemini_generation_time_ms >= 0.0
    assert result.sql_execution_time_ms >= 0.0
    assert result.total_processing_time_ms >= 0.0
    assert result.truncated is False

    df = result.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert float(df.iloc[0]["total_sales"]) == pytest.approx(2297200.86, abs=0.01)


def test_security_rejected_sql_never_reaches_database_and_is_not_retried() -> None:
    """Verify dangerous SQL is rejected before DB execution with zero retries."""
    class SpyDB:
        def __init__(self) -> None:
            self.executed = False

        def execute_query(self, sql: str) -> object:
            self.executed = True
            raise AssertionError(f"Database should never be called for unsafe SQL: {sql}")

    fake_gemini = FakeGeminiClient(
        ['{"status": "ok", "sql": "DROP TABLE orders", "reason": null}']
    )
    spy_db = SpyDB()
    service = TextToSQLService(
        gemini_client=fake_gemini,
        db_service=spy_db,
        validator=SQLSafetyValidator(),
    )

    result = service.ask("Delete everything")
    assert result.status == "validation_error"
    assert not result.is_success
    assert spy_db.executed is False
    assert len(fake_gemini.calls) == 1
    assert result.validated_sql is None


def test_empty_question_rejected_without_calling_gemini() -> None:
    """Verify empty or whitespace questions fail cleanly before calling Gemini."""
    fake_gemini = FakeGeminiClient([])
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    result = service.ask("   ")
    assert result.status == "invalid_question"
    assert fake_gemini.calls == []


def test_unsupported_and_ambiguous_responses_handled_cleanly() -> None:
    """Verify unsupported and ambiguous model statuses do not touch the database."""
    fake_gemini = FakeGeminiClient(
        [
            '{"status": "unsupported", "sql": null, "reason": "No forecasting data in SQLite."}',
            '{"status": "ambiguous", "sql": null, "reason": "Specify metric and grouping."}',
        ]
    )
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    unsupported = service.ask("What will sales be in 2028?")
    assert unsupported.status == "unsupported"
    assert "forecasting" in (unsupported.error_message or "").lower()

    ambiguous = service.ask("Show best")
    assert ambiguous.status == "ambiguous"
    assert "metric" in (ambiguous.error_message or "").lower()


def test_invalid_model_json_returns_llm_error() -> None:
    """Verify malformed model output produces llm_error cleanly."""
    fake_gemini = FakeGeminiClient(["Here is SQL: SELECT * FROM orders"])
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    result = service.ask("Show orders")
    assert result.status == "llm_error"
    assert result.error_message


def test_empty_database_result_sets_empty_result_status() -> None:
    """Verify valid SQL matching 0 rows returns empty_result cleanly."""
    fake_gemini = FakeGeminiClient(
        [
            '{"status": "ok", "sql": "SELECT order_id FROM orders WHERE order_date = \'1999-01-01\'", "reason": null}'
        ]
    )
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    result = service.ask("Orders in 1999")
    assert result.status == "empty_result"
    assert result.is_success
    assert result.row_count == 0
    assert result.to_dataframe().empty


def test_single_syntax_correction_succeeds_and_caps_at_one_retry() -> None:
    """Verify syntax errors trigger at most one correction retry and pass validator."""
    fake_gemini = FakeGeminiClient(
        [
            '{"status": "ok", "sql": "SELECT non_existent_col FROM orders", "reason": null}',
            '{"status": "ok", "sql": "SELECT COUNT(DISTINCT order_id) AS cnt FROM orders", "reason": null}',
        ]
    )
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    result = service.ask("How many orders?")
    assert result.status == "success"
    assert result.correction_attempted is True
    assert result.rows == [(5009,)]
    assert len(fake_gemini.calls) == 2

    # If correction produces unsafe SQL, validator still blocks it without retrying
    unsafe_fix_gemini = FakeGeminiClient(
        [
            '{"status": "ok", "sql": "SELECT bad_col FROM orders", "reason": null}',
            '{"status": "ok", "sql": "SELECT * FROM sqlite_master", "reason": null}',
        ]
    )
    service2 = TextToSQLService(gemini_client=unsafe_fix_gemini, db_service=DatabaseService())
    blocked = service2.ask("How many orders?")
    assert blocked.status == "validation_error"
    assert blocked.correction_attempted is True


def test_gemini_api_failure_redacts_secrets() -> None:
    """Verify GeminiClientError does not leak API keys in TextToSQLResult."""
    secret = "AIzaTestSecretKeyShouldStayHidden123"
    fake_gemini = FakeGeminiClient(
        [GeminiRateLimitError(f"Rate limit hit for key={secret}")]
    )
    service = TextToSQLService(gemini_client=fake_gemini, db_service=DatabaseService())

    result = service.ask("Total sales?")
    assert result.status == "llm_error"
    assert result.error_message is not None
    assert secret not in result.error_message
