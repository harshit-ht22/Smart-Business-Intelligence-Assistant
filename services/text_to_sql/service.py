"""End-to-end Text-to-SQL orchestration service (Phase 7)."""

import json
import re
import time

from pydantic import ValidationError

from database.db_service import (
    DatabaseService,
    DatabaseServiceError,
    QueryExecutionError,
    QueryTimeoutError,
    SQLValidationError,
)
from services.gemini_client import GeminiClient, GeminiClientError, sanitize_error_message
from services.sql_safety.validator import SQLSafetyValidator
from services.text_to_sql.models import LLMGeneratedSQL, TextToSQLResult
from services.text_to_sql.prompts import (
    TEXT_TO_SQL_SYSTEM_INSTRUCTION,
    build_sql_correction_prompt,
    build_text_to_sql_prompt,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_llm_sql_response(raw_text: str) -> LLMGeneratedSQL:
    """Parse Gemini's JSON text output into LLMGeneratedSQL."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Model returned an empty response.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model response is not valid JSON: {exc}") from exc

    try:
        return LLMGeneratedSQL.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Model JSON failed schema validation: {exc}") from exc


class TextToSQLService:
    """Converts natural-language business questions into validated, read-only SQL results."""

    def __init__(
        self,
        gemini_client: GeminiClient | None = None,
        db_service: DatabaseService | None = None,
        validator: SQLSafetyValidator | None = None,
        allow_syntax_correction: bool = True,
        max_question_length: int = 1000,
    ) -> None:
        """Initialize service dependencies (supports mock injection for unit tests)."""
        self.gemini_client = gemini_client or GeminiClient()
        self.validator = validator or SQLSafetyValidator()
        self.db_service = db_service or DatabaseService(validator=self.validator)
        self.allow_syntax_correction = allow_syntax_correction
        self.max_question_length = max_question_length

    def ask(self, question: str) -> TextToSQLResult:
        """Run question -> Gemini SQL -> SQLSafetyValidator -> DatabaseService -> result."""
        total_start = time.perf_counter()

        if not isinstance(question, str) or not question.strip():
            return TextToSQLResult(
                question=question if isinstance(question, str) else "",
                status="invalid_question",
                error_message="Question must be a non-empty string.",
                total_processing_time_ms=self._elapsed_ms(total_start),
            )

        cleaned_question = question.strip()
        if len(cleaned_question) > self.max_question_length:
            return TextToSQLResult(
                question=cleaned_question,
                status="invalid_question",
                error_message=(
                    f"Question exceeds maximum length of {self.max_question_length} characters."
                ),
                total_processing_time_ms=self._elapsed_ms(total_start),
            )

        prompt = build_text_to_sql_prompt(cleaned_question)
        parsed_response, gen_ms, llm_error = self._request_sql_from_gemini(prompt)
        if llm_error is not None or parsed_response is None:
            return TextToSQLResult(
                question=cleaned_question,
                status="llm_error",
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=llm_error or "Failed to generate SQL from Gemini.",
            )

        if parsed_response.status in ("ambiguous", "unsupported"):
            return TextToSQLResult(
                question=cleaned_question,
                status=parsed_response.status,
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=parsed_response.reason
                or f"Question marked as {parsed_response.status} by model.",
            )

        generated_sql = (parsed_response.sql or "").strip()
        if not generated_sql:
            return TextToSQLResult(
                question=cleaned_question,
                status="llm_error",
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message="Model returned status='ok' without a SQL query.",
            )

        return self._validate_and_execute(
            question=cleaned_question,
            generated_sql=generated_sql,
            gen_ms=gen_ms,
            total_start=total_start,
            correction_attempted=False,
        )

    def _request_sql_from_gemini(
        self,
        prompt: str,
    ) -> tuple[LLMGeneratedSQL | None, float, str | None]:
        """Call GeminiClient with structured output and parse JSON defensively."""
        gen_start = time.perf_counter()
        try:
            raw_text = self.gemini_client.generate_text(
                prompt=prompt,
                system_instruction=TEXT_TO_SQL_SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=LLMGeneratedSQL,
            )
            gen_ms = self._elapsed_ms(gen_start)
        except GeminiClientError as exc:
            gen_ms = self._elapsed_ms(gen_start)
            return None, gen_ms, sanitize_error_message(str(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            gen_ms = self._elapsed_ms(gen_start)
            return None, gen_ms, f"Unexpected Gemini client error: {sanitize_error_message(str(exc))}"

        try:
            parsed = parse_llm_sql_response(raw_text)
        except ValueError as exc:
            return None, gen_ms, str(exc)

        return parsed, gen_ms, None

    def _validate_and_execute(
        self,
        question: str,
        generated_sql: str,
        gen_ms: float,
        total_start: float,
        correction_attempted: bool,
    ) -> TextToSQLResult:
        """Validate SQL with SQLSafetyValidator, execute safely, and allow at most 1 syntax fix."""
        validation = self.validator.validate(generated_sql)
        if not validation.is_valid or validation.validated_sql is None:
            # Never retry or weaken validation on security-rejected queries.
            return TextToSQLResult(
                question=question,
                status="validation_error",
                generated_sql=generated_sql,
                validated_sql=None,
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=validation.reason or "Generated SQL failed safety validation.",
                correction_attempted=correction_attempted,
            )

        validated_sql = validation.validated_sql
        try:
            query_result = self.db_service.execute_query(validated_sql)
        except SQLValidationError as exc:
            return TextToSQLResult(
                question=question,
                status="validation_error",
                generated_sql=generated_sql,
                validated_sql=validated_sql,
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=str(exc),
                correction_attempted=correction_attempted,
            )
        except QueryExecutionError as exc:
            if self.allow_syntax_correction and not correction_attempted:
                correction_prompt = build_sql_correction_prompt(
                    question=question,
                    failed_sql=generated_sql,
                    execution_error=str(exc),
                )
                corrected, retry_gen_ms, llm_err = self._request_sql_from_gemini(
                    correction_prompt
                )
                total_gen_ms = round(gen_ms + retry_gen_ms, 3)
                if (
                    llm_err is None
                    and corrected is not None
                    and corrected.status == "ok"
                    and corrected.sql
                    and corrected.sql.strip()
                ):
                    return self._validate_and_execute(
                        question=question,
                        generated_sql=corrected.sql.strip(),
                        gen_ms=total_gen_ms,
                        total_start=total_start,
                        correction_attempted=True,
                    )
                return TextToSQLResult(
                    question=question,
                    status="execution_error",
                    generated_sql=generated_sql,
                    validated_sql=validated_sql,
                    gemini_generation_time_ms=total_gen_ms,
                    total_processing_time_ms=self._elapsed_ms(total_start),
                    error_message=llm_err or str(exc),
                    correction_attempted=True,
                )

            return TextToSQLResult(
                question=question,
                status="execution_error",
                generated_sql=generated_sql,
                validated_sql=validated_sql,
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=str(exc),
                correction_attempted=correction_attempted,
            )
        except (QueryTimeoutError, DatabaseServiceError) as exc:
            return TextToSQLResult(
                question=question,
                status="execution_error",
                generated_sql=generated_sql,
                validated_sql=validated_sql,
                gemini_generation_time_ms=gen_ms,
                total_processing_time_ms=self._elapsed_ms(total_start),
                error_message=str(exc),
                correction_attempted=correction_attempted,
            )

        status = "empty_result" if query_result.row_count == 0 else "success"
        truncated = query_result.row_count >= query_result.applied_limit

        return TextToSQLResult(
            question=question,
            status=status,
            generated_sql=generated_sql,
            validated_sql=query_result.validated_sql,
            columns=query_result.columns,
            rows=query_result.rows,
            row_count=query_result.row_count,
            sql_execution_time_ms=query_result.execution_time_ms,
            gemini_generation_time_ms=gen_ms,
            total_processing_time_ms=self._elapsed_ms(total_start),
            applied_limit=query_result.applied_limit,
            truncated=truncated,
            error_message=None,
            correction_attempted=correction_attempted,
        )

    @staticmethod
    def _elapsed_ms(start_perf: float) -> float:
        """Compute rounded elapsed milliseconds from a perf_counter timestamp."""
        return round((time.perf_counter() - start_perf) * 1000, 3)
