"""Bounded BusinessAssistantOrchestrator connecting scope, routing, Gemini, validation, & fallback."""

import re
import time
import uuid

from services.insights.evidence_builder import EvidenceBuilder
from services.insights.fallback import DeterministicFallbackBuilder
from services.insights.generator import InsightGenerator
from services.insights.intent_classifier import IntentClassifier
from services.insights.models import (
    AssistantRequest,
    AssistantResponse,
    ConversationContext,
    ConversationTurn,
    EvidencePackage,
)
from services.insights.recommendations import RecommendationEngine
from services.insights.response_validator import ResponseValidationResult, ResponseValidator
from services.insights.router import RoutedServiceOutputs, ServiceRouter
from services.insights.scope_validator import ScopeValidator


class BusinessAssistantOrchestrator:
    """Executes the deterministic + Gemini-grounded Phase 14 orchestration workflow cleanly."""

    def __init__(
        self,
        scope_validator: ScopeValidator,
        intent_classifier: IntentClassifier,
        router: ServiceRouter,
        evidence_builder: EvidenceBuilder,
        recommendation_engine: RecommendationEngine,
        insight_generator: InsightGenerator,
        response_validator: ResponseValidator,
        fallback_builder: DeterministicFallbackBuilder,
    ) -> None:
        self.scope_validator = scope_validator
        self.intent_classifier = intent_classifier
        self.router = router
        self.evidence_builder = evidence_builder
        self.recommendation_engine = recommendation_engine
        self.insight_generator = insight_generator
        self.response_validator = response_validator
        self.fallback_builder = fallback_builder

    def handle(self, request: AssistantRequest) -> AssistantResponse:
        """Run end-to-end bounded workflow returning consistent AssistantResponse."""
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:10]}"
        context = request.conversation_context

        # Step 1: Validate explicit input parameters cleanly
        try:
            self.scope_validator.validate_request_inputs(request)
        except ValueError as exc:
            return self._early_response(
                request_id=request_id,
                request=request,
                intent="CLARIFICATION_REQUIRED",
                status="CLARIFICATION_REQUIRED",
                summary=f"Invalid request parameter: {exc}",
                explanation=str(exc),
                clarification=str(exc),
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                context=context,
            )

        # Step 2: Pre-classification security, injection & off-topic scope guard
        pre_decision = self.scope_validator.check_pre_classification_scope(
            request.question, context=context
        )
        if not pre_decision.allowed:
            return self._early_response(
                request_id=request_id,
                request=request,
                intent="CLARIFICATION_REQUIRED" if pre_decision.status == "CLARIFICATION_REQUIRED" else "UNSUPPORTED",
                status=pre_decision.status,
                summary=pre_decision.reason,
                explanation=pre_decision.clarification_question or pre_decision.reason,
                clarification=pre_decision.clarification_question,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                context=context,
            )

        # Step 3: Intent classification & parameter extraction
        cls_out = self.intent_classifier.classify(
            request,
            allow_gemini=request.use_gemini_generation and request.limits.max_gemini_calls > 0,
        )
        gemini_calls = cls_out.gemini_calls

        # Step 4: Post-classification business scope verification
        post_decision = self.scope_validator.validate_post_classification(
            intent=cls_out.intent,
            question=request.question,
            clarification_question=cls_out.clarification_question,
            context=context,
        )
        if not post_decision.allowed:
            return self._early_response(
                request_id=request_id,
                request=request,
                intent=cls_out.intent,
                status=post_decision.status,
                summary=post_decision.reason,
                explanation=post_decision.clarification_question or post_decision.reason,
                clarification=post_decision.clarification_question,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                context=context,
                intent_ms=cls_out.latency_ms,
                gemini_calls=gemini_calls,
            )

        # Step 5: Allowlisted service routing & execution
        routed: RoutedServiceOutputs = self.router.route_and_execute(request, cls_out)
        gemini_calls += routed.gemini_calls_used

        # Check whether target slice had insufficient data (e.g. Phase 13 INSUFFICIENT_DATA)
        inv_res = routed.investigation_result
        insufficient_data = inv_res is not None and inv_res.status == "INSUFFICIENT_DATA"

        # Step 6: Aggregate provenance-separated EvidencePackage
        question_dates = [d for d in (cls_out.start_date, cls_out.end_date, cls_out.comparison_start_date, cls_out.comparison_end_date, cls_out.anomaly_date) if d]
        evidence: EvidencePackage = self.evidence_builder.build(
            routed, extra_context_dates=question_dates
        )

        # Step 7: Generate grounded qualitative recommendations
        recommendations = self.recommendation_engine.generate(
            intent=cls_out.intent,
            evidence=evidence,
            question=request.question,
        )
        rec_dicts = [r.to_dict() for r in recommendations]

        # Step 8: Grounded Gemini insight generation + ResponseValidator (max 1 corrective retry)
        gemini_gen_ms = 0.0
        validation_t0 = time.perf_counter()
        validation_result = ResponseValidationResult(passed=True)
        retry_attempted = False
        fallback_used = False
        fallback_reason = ""
        executive_summary = ""
        detailed_explanation = ""
        response_status = "INSUFFICIENT_DATA" if insufficient_data else "SUCCESS"

        can_call_gemini = (
            request.use_gemini_generation
            and self.insight_generator.gemini_client is not None
            and gemini_calls < request.limits.max_gemini_calls
        )

        if can_call_gemini:
            attempt1 = self.insight_generator.generate(
                question=request.question,
                intent=cls_out.intent,
                evidence=evidence,
                recommendations=rec_dicts,
                limits=request.limits,
                context=context,
            )
            gemini_calls += 1
            gemini_gen_ms += attempt1.latency_ms

            if attempt1.success and attempt1.insight is not None:
                validation_result = self.response_validator.validate(
                    attempt1.insight, evidence, question=request.question
                )
                if validation_result.passed:
                    executive_summary = attempt1.insight.executive_summary
                    detailed_explanation = attempt1.insight.detailed_explanation
                elif request.limits.max_validation_retries > 0 and gemini_calls < request.limits.max_gemini_calls:
                    retry_attempted = True
                    attempt2 = self.insight_generator.generate(
                        question=request.question,
                        intent=cls_out.intent,
                        evidence=evidence,
                        recommendations=rec_dicts,
                        limits=request.limits,
                        context=context,
                        correction_reasons=validation_result.rejected_reasons,
                        previous_prompt=attempt1.prompt_used,
                    )
                    gemini_calls += 1
                    gemini_gen_ms += attempt2.latency_ms
                    if attempt2.success and attempt2.insight is not None:
                        validation_result = self.response_validator.validate(
                            attempt2.insight, evidence, question=request.question
                        )
                        if validation_result.passed:
                            executive_summary = attempt2.insight.executive_summary
                            detailed_explanation = attempt2.insight.detailed_explanation
                        else:
                            fallback_used = True
                            fallback_reason = (
                                f"Gemini draft failed {len(validation_result.rejected_reasons)} "
                                "automated evidence validation check(s); discarded unvalidated narrative."
                            )
                            response_status = "VALIDATION_FAILED_FALLBACK"
                    else:
                        fallback_used = True
                        fallback_reason = attempt2.error_message or "Corrective Gemini call failed."
                        response_status = "VALIDATION_FAILED_FALLBACK"
                else:
                    fallback_used = True
                    fallback_reason = (
                        f"Gemini draft failed {len(validation_result.rejected_reasons)} "
                        "automated evidence validation check(s); discarded unvalidated narrative."
                    )
                    response_status = "VALIDATION_FAILED_FALLBACK"
            else:
                fallback_used = True
                fallback_reason = attempt1.error_message or "Gemini generation failed."
                if not insufficient_data:
                    response_status = "FALLBACK_SUCCESS"
        else:
            fallback_used = True
            fallback_reason = (
                "Gemini generation disabled (offline/deterministic mode)."
                if not request.use_gemini_generation
                else "Gemini API credentials unavailable or request call budget reached."
            )
            if not insufficient_data:
                response_status = "FALLBACK_SUCCESS"

        if fallback_used:
            executive_summary, detailed_explanation = self.fallback_builder.build_explanation(
                question=request.question,
                intent=cls_out.intent,
                evidence=evidence,
                recommendations=recommendations,
                fallback_reason=fallback_reason,
            )

        validation_ms = round((time.perf_counter() - validation_t0) * 1000.0 - gemini_gen_ms, 3)

        # Step 9: Update bounded per-session ConversationContext cleanly
        if context is not None:
            context.record_turn(
                ConversationTurn(
                    question=request.question,
                    intent=cls_out.intent,
                    response_status=response_status,
                    start_date=cls_out.start_date,
                    end_date=cls_out.end_date,
                    category=cls_out.category,
                    sub_category=cls_out.sub_category,
                    region=cls_out.region,
                    segment=cls_out.segment,
                    metric=cls_out.metric,
                    dimension=cls_out.dimension,
                )
            )

        verified_findings = (
            evidence.database_evidence[:35]
            + evidence.investigation_evidence[:35]
        )
        raw_val_dict = validation_result.to_dict()
        # Strip quoted unverified numbers/values from serialized rejection reasons so rejected prose
        # values cannot leak into UI evidence panels or API metadata after fallback.
        sanitized_reasons = [
            re.sub(r"'[^']*'", "'[REDACTED_UNVERIFIED_CLAIM]'", r)
            for r in raw_val_dict.get("rejected_reasons", [])
        ]
        val_status_dict = {
            **raw_val_dict,
            "rejected_reasons": sanitized_reasons,
            "retry_attempted": retry_attempted,
            "used_fallback": fallback_used,
            "fallback_reason": fallback_reason if fallback_used else None,
        }

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return AssistantResponse(
            request_id=request_id,
            original_question=request.question,
            detected_intent=cls_out.intent,
            response_status=response_status,
            executive_summary=executive_summary,
            detailed_explanation=detailed_explanation,
            verified_numerical_findings=verified_findings,
            supporting_evidence_ids=evidence.all_evidence_ids,
            retrieved_knowledge_citations=evidence.retrieved_knowledge,
            model_predictions=evidence.model_predictions,
            ranked_business_contributors=evidence.ranked_contributors,
            recommendations=rec_dicts,
            limitations=evidence.limitations,
            chart_ready_data=evidence.chart_data,
            sql_references=evidence.sql_references,
            service_execution_metadata={
                "classifier_mode": cls_out.classifier_mode,
                "inherited_from_context": cls_out.inherited_from_context,
                "executed_service_calls": routed.executed_calls,
                "sql_query_count": routed.sql_query_count,
                "gemini_calls": gemini_calls,
                "intent_classification_ms": cls_out.latency_ms,
                "service_execution_ms": routed.service_latency_ms,
                "retrieval_ms": routed.retrieval_latency_ms,
                "validation_ms": max(0.0, validation_ms),
                "extracted_parameters": cls_out.to_dict(),
            },
            gemini_generation_latency_ms=round(gemini_gen_ms, 3),
            total_response_latency_ms=total_ms,
            evidence_validation_status=val_status_dict,
            fallback_used=fallback_used,
            session_state=context.to_dict() if context is not None else None,
        )

    @staticmethod
    def _early_response(
        request_id: str,
        request: AssistantRequest,
        intent: str,
        status: str,
        summary: str,
        explanation: str,
        clarification: str | None,
        total_ms: float,
        context: ConversationContext | None,
        intent_ms: float = 0.0,
        gemini_calls: int = 0,
    ) -> AssistantResponse:
        """Build clean structured response for rejected or ambiguous inputs without querying BI services."""
        return AssistantResponse(
            request_id=request_id,
            original_question=request.question,
            detected_intent=intent,
            response_status=status,
            executive_summary=summary,
            detailed_explanation=explanation,
            verified_numerical_findings=[],
            supporting_evidence_ids=[],
            retrieved_knowledge_citations=[],
            model_predictions={},
            ranked_business_contributors={},
            recommendations=[],
            limitations=["Query halted by business scope/clarification validator before executing analytics or database queries."],
            chart_ready_data={},
            sql_references=[],
            service_execution_metadata={
                "executed_service_calls": [],
                "sql_query_count": 0,
                "gemini_calls": gemini_calls,
                "intent_classification_ms": intent_ms,
                "service_execution_ms": 0.0,
                "retrieval_ms": 0.0,
                "validation_ms": 0.0,
            },
            gemini_generation_latency_ms=0.0,
            total_response_latency_ms=total_ms,
            evidence_validation_status={"passed": True, "used_fallback": False, "rejected_reasons": []},
            fallback_used=False,
            clarification_question=clarification,
            session_state=context.to_dict() if context is not None else None,
        )
