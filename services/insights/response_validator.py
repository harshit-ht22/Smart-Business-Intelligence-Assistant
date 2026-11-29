"""Post-generation numerical claim, date, citation, and logic validator (Phase 14)."""

from dataclasses import dataclass, field
import re
from typing import Any

from services.insights.models import EvidencePackage, GeneratedInsightSchema

# Patterns used alongside explicit InsightClaimSchema validation
_CURRENCY_RE = re.compile(r"(-?\$\s*[\d,]+(?:\.\d+)?|-?\d[\d,]*\.\d+\s*(?:USD|dollars?))", re.IGNORECASE)
_PERCENT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_EVIDENCE_ID_TEXT_RE = re.compile(
    r"\b(?:ev|db_kpi|sql|fc|anom|inv|an)_[A-Za-z0-9_]+\b"
)

# Discount band labels naturally quote 0%, 20%, 40%
_BENIGN_DISCOUNT_BAND_PCTS: frozenset[float] = frozenset({0.0, 20.0, 40.0})

_PROHIBITED_CLAIM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"lstm\s+(?:outperformed|beat|was\s+more\s+accurate\s+than)\s+seasonal[\s_-]+naive", re.IGNORECASE),
        "Contradicts Phase 10 evaluation: Seasonal Naive outperformed LSTM on 2016 validation & 2017 test.",
    ),
    (
        re.compile(r"(?:discounts?|price\s+cuts?)\s+(?:definitely|directly|solely|proves?\s+to\s+have)?\s*caused\s+(?:all\s+)?(?:the\s+)?losses", re.IGNORECASE),
        "Claims definitive causation from observational discount correlation without operational cost data.",
    ),
    (
        re.compile(r"(?:sum|total|add(?:ing)?)\s+(?:of\s+)?(?:category|region|segment|product)\s+(?:and|\+)\s+(?:category|region|segment|product)\s+contributions?", re.IGNORECASE),
        "Mixes overlapping business dimensions as if their contributions were independent and additive.",
    ),
    (
        re.compile(r"synthetic\s+anomal(?:y|ies)\s+(?:are|were|represent)\s+(?:real|actual)\s+business\s+(?:events|fraud)", re.IGNORECASE),
        "Misrepresents synthetic evaluation anomalies as real historical business events.",
    ),
)


def _extract_numeric(text_token: str) -> float | None:
    """Parse formatted currency/number token into float cleanly."""
    cleaned = re.sub(r"[^\d.\-]", "", text_token)
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _matches_any(val: float, candidates: list[float], abs_tol: float, rel_tol: float) -> bool:
    """Check whether `val` matches any verified numeric candidate within rounding tolerance."""
    for ref in candidates:
        tol = max(abs_tol, rel_tol * abs(ref))
        if abs(val - ref) <= tol or abs(abs(val) - abs(ref)) <= tol:
            return True
    return False


@dataclass
class ResponseValidationResult:
    """Detailed validation verdict for Gemini-generated insights."""

    passed: bool
    rejected_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_claims_count: int = 0
    checked_numbers_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation report cleanly."""
        return {
            "passed": self.passed,
            "rejected_reasons": list(self.rejected_reasons),
            "warnings": list(self.warnings),
            "checked_claims_count": self.checked_claims_count,
            "checked_numbers_count": self.checked_numbers_count,
            "limitations": (
                "Automated validator verifies cited evidence IDs, extracted currency/percentage/year values, "
                "and known methodological constraints; qualitative phrasing outside explicit numbers remains advisory."
            ),
        }


class ResponseValidator:
    """Audits Gemini-generated explanations against verified EvidencePackage before returning.

    Never relies solely on regex; combines explicit InsightClaimSchema citation checks with
    quantitative token auditing across narrative fields.
    """

    def validate(
        self,
        insight: GeneratedInsightSchema,
        evidence: EvidencePackage,
        question: str = "",
    ) -> ResponseValidationResult:
        """Validate structured claims, citations, numbers, dates, and forbidden overclaims."""
        reasons: list[str] = []
        warnings: list[str] = []

        # Build complete verified number pool (evidence + benign question years/numbers)
        verified_numbers = list(evidence.numeric_values_index)
        question_years = set(_YEAR_RE.findall(question))
        allowed_years = set(evidence.allowed_dates) | question_years | {"2014", "2015", "2016", "2017", "2018"}

        # 1. Validate explicit structured claims
        for idx, claim in enumerate(insight.claims):
            if claim.evidence_id not in evidence.evidence_by_id:
                reasons.append(
                    f"Claim #{idx + 1} references nonexistent evidence_id '{claim.evidence_id}'."
                )
                continue

            item = evidence.evidence_by_id[claim.evidence_id]
            if claim.value is not None:
                candidate_vals: list[float] = []
                if isinstance(item.value, (int, float)) and not isinstance(item.value, bool):
                    candidate_vals.append(float(item.value))
                for extra_key in ("target_value", "baseline_value", "contribution_pct", "target_sales", "target_profit", "baseline_margin_pct"):
                    ev = item.extra.get(extra_key)
                    if isinstance(ev, (int, float)) and not isinstance(ev, bool):
                        candidate_vals.append(float(ev))
                if not candidate_vals:
                    reasons.append(
                        f"Claim #{idx + 1} supplies numeric value {claim.value} against non-numeric evidence '{claim.evidence_id}'."
                    )
                elif not _matches_any(float(claim.value), candidate_vals, abs_tol=0.1, rel_tol=0.01):
                    reasons.append(
                        f"Claim #{idx + 1} value {claim.value} contradicts '{claim.evidence_id}' verified values {candidate_vals}."
                    )

        # 2. Validate RAG document citations
        for doc_id in insight.knowledge_citations:
            if doc_id not in evidence.document_ids:
                reasons.append(
                    f"Knowledge citation '{doc_id}' was not retrieved in RETRIEVED_KNOWLEDGE."
                )

        combined_text = "\n".join(
            [
                insight.executive_summary,
                insight.detailed_explanation,
                *insight.recommendation_rationales,
            ]
        )

        # 3. Validate explicit evidence IDs mentioned inline inside narrative text
        for raw_eid in set(_EVIDENCE_ID_TEXT_RE.findall(combined_text)):
            if raw_eid not in evidence.evidence_by_id:
                reasons.append(
                    f"Narrative text cites nonexistent evidence ID '{raw_eid}'."
                )

        # 4. Validate currency tokens extracted from narrative prose
        checked_nums = 0
        for match in _CURRENCY_RE.finditer(combined_text):
            num_val = _extract_numeric(match.group(1))
            if num_val is None:
                continue
            checked_nums += 1
            if not _matches_any(num_val, verified_numbers, abs_tol=1.0, rel_tol=0.015):
                reasons.append(
                    f"Narrative mentions unverified currency amount '{match.group(1).strip()}' not grounded in VERIFIED_EVIDENCE."
                )

        # 5. Validate percentages extracted from narrative prose
        for match in _PERCENT_RE.finditer(combined_text):
            pct_val = _extract_numeric(match.group(1))
            if pct_val is None:
                continue
            checked_nums += 1
            if abs(pct_val) in _BENIGN_DISCOUNT_BAND_PCTS and ("discount" in combined_text.lower() or "band" in combined_text.lower() or "tier" in combined_text.lower()):
                continue
            if not _matches_any(pct_val, verified_numbers, abs_tol=0.2, rel_tol=0.015):
                reasons.append(
                    f"Narrative mentions unverified percentage '{match.group(0)}' not found in VERIFIED_EVIDENCE."
                )

        # 6. Validate 4-digit years / date claims
        for yr in set(_YEAR_RE.findall(combined_text)):
            if yr not in allowed_years and not any(d.startswith(yr) for d in evidence.allowed_dates):
                reasons.append(
                    f"Narrative introduces unsupported calendar year '{yr}' absent from evidence and request."
                )

        # 7. Check methodological / safety prohibitions
        for pattern, msg in _PROHIBITED_CLAIM_PATTERNS:
            if pattern.search(combined_text):
                reasons.append(msg)

        # Warn cleanly if numerical evidence exists yet claims list was left completely empty
        if evidence.numeric_values_index and not insight.claims and checked_nums > 0:
            warnings.append("Model omitted explicit InsightClaimSchema mappings; verified via text number audit.")

        return ResponseValidationResult(
            passed=len(reasons) == 0,
            rejected_reasons=reasons,
            warnings=warnings,
            checked_claims_count=len(insight.claims),
            checked_numbers_count=checked_nums,
        )
