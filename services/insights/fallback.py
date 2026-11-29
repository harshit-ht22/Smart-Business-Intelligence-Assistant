"""Deterministic evidence-backed fallback response builder (Phase 14)."""

from services.insights.models import EvidencePackage, RecommendationItem


class DeterministicFallbackBuilder:
    """Builds clear, accurate responses directly from verified evidence when Gemini is unavailable or rejected."""

    def build_explanation(
        self,
        question: str,
        intent: str,
        evidence: EvidencePackage,
        recommendations: list[RecommendationItem],
        fallback_reason: str,
    ) -> tuple[str, str]:
        """Return `(executive_summary, detailed_explanation)` cleanly separated by evidence section."""
        db_items = evidence.database_evidence
        inv_items = evidence.investigation_evidence
        model_items = evidence.model_estimates
        rag_items = evidence.retrieved_knowledge

        summary_parts: list[str] = []
        if inv_items:
            top = inv_items[:3]
            summary_parts.append(
                "; ".join(f"{it['label']}: {self._fmt(it['value'], it['unit'])} [{it['evidence_id']}]" for it in top)
            )
        elif db_items:
            top = db_items[:4]
            summary_parts.append(
                "; ".join(f"{it['label']}: {self._fmt(it['value'], it['unit'])} [{it['evidence_id']}]" for it in top)
            )
        elif model_items:
            top = model_items[:3]
            summary_parts.append(
                "; ".join(f"{it['label']}: {self._fmt(it['value'], it['unit'])} [{it['evidence_id']}]" for it in top)
            )
        elif rag_items:
            top_doc = rag_items[0]
            summary_parts.append(
                f"Retrieved reference documentation from '{top_doc['label']}' ({top_doc['extra'].get('document_id')}, similarity={top_doc['value']})."
            )
        else:
            summary_parts.append("No quantitative records matched the requested filters.")

        executive_summary = (
            f"Deterministic Verified Result ({intent}): " + " | ".join(summary_parts)
        )

        sections: list[str] = [
            f"Mode Note: Generated using verified deterministic fallback ({fallback_reason}).\n"
        ]

        if db_items:
            sections.append("### 1. Verified Database Facts (SQLite)")
            for it in db_items[:8]:
                sections.append(
                    f"- {it['label']}: {self._fmt(it['value'], it['unit'])} "
                    f"(period: {it.get('period') or 'full dataset'}, id: `{it['evidence_id']}`)"
                )

        if inv_items:
            sections.append("\n### 2. Verified Root-Cause Investigation Findings")
            for it in inv_items[:10]:
                sections.append(
                    f"- {it['label']}: {self._fmt(it['value'], it['unit'])} (id: `{it['evidence_id']}`)"
                )

        if rag_items:
            sections.append("\n### 3. Retrieved Business Knowledge (Reference Only)")
            for it in rag_items[:4]:
                doc_id = it.get("extra", {}).get("document_id", "")
                snippet = it.get("extra", {}).get("snippet", "")
                sections.append(
                    f"- `{doc_id}` — {it['label']} (similarity={it['value']}): {snippet}"
                )

        if model_items:
            sections.append("\n### 4. Model Estimates & Performance Caveats")
            for it in model_items[:8]:
                sections.append(
                    f"- {it['label']}: {self._fmt(it['value'], it['unit'])} (id: `{it['evidence_id']}`)"
                )

        if recommendations:
            sections.append("\n### 5. Evidence-Backed Recommendations")
            for rec in recommendations[:4]:
                sections.append(
                    f"- [{rec.priority}] {rec.action} (evidence: {', '.join(rec.supporting_evidence_ids)})"
                )

        if evidence.limitations:
            sections.append("\n### 6. Limitations")
            for lim in evidence.limitations[:5]:
                sections.append(f"- {lim}")

        return executive_summary, "\n".join(sections)

    @staticmethod
    def _fmt(val: object, unit: str | None) -> str:
        """Render numeric values cleanly with matching currency or percentage units."""
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return str(val)
        if unit == "USD":
            return f"${val:,.2f}"
        if unit == "pct":
            return f"{val:.2f}%"
        if unit == "count":
            return f"{int(round(val)):,}"
        return f"{val:.4f}" if abs(val) < 10 else f"{val:,.2f}"
