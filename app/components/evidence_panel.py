"""Reusable provenance-separated Evidence & Citation renderers for SmartBI."""

import pandas as pd
import streamlit as st

from app.theme import status_badge_html


def render_assistant_evidence_tabs(res_dict: dict) -> None:
    """Render Copilot AssistantResponse details cleanly with strict fact/estimate separation."""
    val_status = res_dict.get("evidence_validation_status", {})
    passed = bool(val_status.get("passed", False))
    fallback = bool(res_dict.get("fallback_used", False))

    status_label = (
        "Verified Grounded Response"
        if (passed and not fallback)
        else ("Verified Deterministic Fallback" if (passed and fallback) else "Validation Guardrail Fallback")
    )
    tone = "ok" if (passed and not fallback) else ("info" if fallback else "warn")
    st.markdown(
        f"{status_badge_html(status_label, tone=tone)} "
        f"&nbsp;<span class='smartbi-muted-note'>Intent: <b>{res_dict.get('detected_intent')}</b> | "
        f"Total Latency: {res_dict.get('total_response_latency_ms', 0):.1f} ms | "
        f"Gemini Latency: {res_dict.get('gemini_generation_latency_ms', 0):.1f} ms</span>",
        unsafe_allow_html=True,
    )

    with st.expander("Supporting Evidence, Citations, SQL & Limitations", expanded=False):
        tabs = st.tabs(
            [
                "Database & Investigation Facts",
                "Recommendations",
                "Knowledge Citations",
                "SQL & Validation Audit",
                "Limitations",
            ]
        )

        with tabs[0]:
            findings = res_dict.get("verified_numerical_findings", [])
            if findings:
                rows = [
                    {
                        "Evidence ID": f.get("evidence_id"),
                        "Section": f.get("section"),
                        "Label": f.get("label"),
                        "Value": f.get("value"),
                        "Unit": f.get("unit"),
                        "Period": f.get("period"),
                    }
                    for f in findings
                ]
                st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            else:
                st.caption("No scalar numerical evidence records attached.")

            contributors = res_dict.get("ranked_business_contributors", {})
            if contributors:
                st.markdown("**Ranked Observed Contributors (Single-Dimension Partitioned)**")
                for dim, items in contributors.items():
                    if items:
                        st.caption(f"Dimension: `{dim}`")
                        st.dataframe(pd.DataFrame(items[:5]), width='stretch', hide_index=True)

        with tabs[1]:
            recs = res_dict.get("recommendations", [])
            if recs:
                for rec in recs:
                    st.markdown(
                        f"- **[{rec.get('priority')}] {rec.get('action')}**  \n"
                        f"  *Rationale:* {rec.get('rationale')}  \n"
                        f"  *Evidence IDs:* `{', '.join(rec.get('supporting_evidence_ids', []))}`"
                    )
            else:
                st.caption("No recommendations generated for this query type.")

        with tabs[2]:
            cites = res_dict.get("retrieved_knowledge_citations", [])
            if cites:
                for c in cites:
                    extra = c.get("extra", {})
                    st.markdown(
                        f"- **`{extra.get('document_id')}` — {c.get('label')}** "
                        f"(similarity: `{c.get('value')}`, source: `{c.get('source')}`)"
                    )
                    if extra.get("snippet"):
                        st.caption(extra["snippet"])
            else:
                st.caption("No RAG knowledge citations required.")

        with tabs[3]:
            st.json(val_status)
            sql_refs = res_dict.get("sql_references", [])
            if sql_refs:
                for ref in sql_refs[:6]:
                    st.markdown(f"**SQL `{ref.get('query_tag')}`** (`rows={ref.get('row_count')}`)")
                    if ref.get("validated_sql"):
                        st.code(ref["validated_sql"], language="sql")

        with tabs[4]:
            lims = res_dict.get("limitations", [])
            for lim in lims:
                st.markdown(f"- {lim}")
