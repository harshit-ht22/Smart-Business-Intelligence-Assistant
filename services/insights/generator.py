"""Grounded Gemini structured insight generator (Phase 14)."""

from dataclasses import dataclass
import json
import re
import time
from typing import Any

from pydantic import ValidationError

from services.gemini_client import GeminiClient, GeminiClientError, sanitize_error_message
from services.insights.models import (
    ConversationContext,
    EvidencePackage,
    ExecutionLimits,
    GeneratedInsightSchema,
)
from services.insights.prompts import (
    INSIGHT_GENERATION_SYSTEM_INSTRUCTION,
    build_corrective_insight_prompt,
    build_insight_prompt,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_generated_insight(raw_text: str) -> GeneratedInsightSchema:
    """Parse Gemini structured JSON response into GeneratedInsightSchema cleanly."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Gemini returned empty insight response.")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Generated insight is not valid JSON: {exc}") from exc
    try:
        return GeneratedInsightSchema.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Generated insight failed schema validation: {exc}") from exc


@dataclass
class GenerationAttemptResult:
    """Structured result of one Gemini insight generation call."""

    success: bool
    insight: GeneratedInsightSchema | None = None
    prompt_used: str = ""
    latency_ms: float = 0.0
    error_message: str | None = None


class InsightGenerator:
    """Calls GeminiClient with structured schema and strict evidence constraints."""

    def __init__(self, gemini_client: GeminiClient | None = None) -> None:
        self.gemini_client = gemini_client

    def generate(
        self,
        question: str,
        intent: str,
        evidence: EvidencePackage,
        recommendations: list[dict[str, Any]],
        limits: ExecutionLimits,
        context: ConversationContext | None = None,
        correction_reasons: list[str] | None = None,
        previous_prompt: str | None = None,
    ) -> GenerationAttemptResult:
        """Generate structured JSON insight from verified evidence package."""
        if self.gemini_client is None:
            return GenerationAttemptResult(
                success=False,
                error_message="GeminiClient unavailable (missing or invalid credentials).",
            )

        evidence_payload = evidence.to_prompt_payload(max_chars=limits.max_context_chars)
        prompt = (
            build_corrective_insight_prompt(previous_prompt, correction_reasons)
            if correction_reasons and previous_prompt
            else build_insight_prompt(
                question=question,
                intent=intent,
                evidence_payload=evidence_payload,
                recommendations=recommendations,
                context=context,
            )
        )

        t0 = time.perf_counter()
        try:
            raw_text = self.gemini_client.generate_text(
                prompt=prompt,
                system_instruction=INSIGHT_GENERATION_SYSTEM_INSTRUCTION,
                temperature=0.0,
                max_output_tokens=limits.max_output_tokens,
                response_mime_type="application/json",
                response_schema=GeneratedInsightSchema,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            parsed = parse_generated_insight(raw_text)
            return GenerationAttemptResult(
                success=True,
                insight=parsed,
                prompt_used=prompt,
                latency_ms=latency_ms,
            )
        except GeminiClientError as exc:
            return GenerationAttemptResult(
                success=False,
                prompt_used=prompt,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error_message=sanitize_error_message(str(exc)),
            )
        except Exception as exc:
            return GenerationAttemptResult(
                success=False,
                prompt_used=prompt,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error_message=f"Insight generation error: {sanitize_error_message(str(exc))}",
            )
