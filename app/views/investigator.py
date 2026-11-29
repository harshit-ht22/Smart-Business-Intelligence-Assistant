"""Root Cause Investigator page backed by Phase 13 & optional Copilot explanation."""

from datetime import date
import pandas as pd
import streamlit as st

from app.charts import (
    build_grouped_bar_chart,
    build_horizontal_bar_chart,
    build_waterfall_chart,
)
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_pct
from app.service_registry import (
    get_assistant_service,
    get_cached_filter_options,
    get_investigator_service,
)
from services.investigator import (
    BASELINE_METHODS,
    INVESTIGATION_TYPES,
    SUPPORTED_METRICS,
    InvestigationRequest,
)


def render_investigator_page() -> None:
    """Render structured workflow form, reconciled charts, SQL evidence, & optional AI summary."""
    render_page_header(
        title="Root Cause Investigator",
        subtitle="Validated read-only SQL drill-downs, causal baselines, Bennet Orders x AOV decomposition, and RAG methodology citations.",
        badge_text="Evidence Reconciled",
        badge_tone="ok",
    )

    inv_svc = get_investigator_service()
    opts = get_cached_filter_options()
    prefill_date = st.session_state.get("investigator_anomaly_date", "2014-03-18")
    prefill_wf = st.session_state.get("investigator_workflow", "historical_anomaly")

    with st.form("investigator_form"):
        c1, c2, c3 = st.columns(3)
        wf_idx = INVESTIGATION_TYPES.index(prefill_wf) if prefill_wf in INVESTIGATION_TYPES else 0
        workflow = c1.selectbox("Investigation Workflow", options=list(INVESTIGATION_TYPES), index=wf_idx)
        metric = c2.selectbox("Target Metric", options=list(SUPPORTED_METRICS), index=0)
        baseline_choice = c3.selectbox(
            "Comparison Baseline",
            options=["auto"] + list(BASELINE_METHODS),
            index=0,
        )

        d1, d2, d3, d4 = st.columns(4)
        anomaly_date_str = d1.text_input("Anomaly Date (YYYY-MM-DD, for spikes/drops)", value=str(prefill_date))
        t_start = d2.text_input("Target Start Date (range workflows)", value="2017-01-01")
        t_end = d3.text_input("Target End Date (range workflows)", value="2017-12-30")
        cat_opts = ["All"] + list(opts.get("categories", []))
        sel_cat = d4.selectbox("Category Filter", options=cat_opts, index=0)

        f1, f2, f3 = st.columns(3)
        reg_opts = ["All"] + list(opts.get("regions", []))
        sel_reg = f1.selectbox("Region Filter", options=reg_opts, index=0)
        comp_start = f2.text_input("Explicit Comparison Start (optional)", value="")
        comp_end = f3.text_input("Explicit Comparison End (optional)", value="")

        run_btn = st.form_submit_button("Run Root Cause Investigation", type="primary")

    if run_btn:
        try:
            is_single_day = workflow in ("historical_anomaly", "sales_spike", "sales_drop")
            req = InvestigationRequest(
                investigation_type=workflow,
                target_metric=metric,
                anomaly_date=anomaly_date_str.strip() if is_single_day else None,
                target_start_date=None if is_single_day else t_start.strip(),
                target_end_date=None if is_single_day else t_end.strip(),
                comparison_start_date=comp_start.strip() or None,
                comparison_end_date=comp_end.strip() or None,
                baseline_method=None if baseline_choice == "auto" else baseline_choice,
                category=None if sel_cat == "All" else sel_cat,
                region=None if sel_reg == "All" else sel_reg,
            )
            with st.spinner("Running read-only SQL drill-downs & EvidenceValidator..."):
                st.session_state["last_investigation_result"] = inv_svc.investigate(req)
                st.session_state["last_investigation_ai_explanation"] = None
        except Exception as exc:
            st.error(f"Invalid investigation request: {exc}")

    # Auto-run default 2014-03-18 only if no result loaded yet so page opens populated deterministically
    if st.session_state["last_investigation_result"] is None:
        with st.spinner("Loading default verified investigation (2014-03-18 anomaly)..."):
            st.session_state["last_investigation_result"] = inv_svc.investigate_anomaly(str(prefill_date))

    res = st.session_state["last_investigation_result"]
    if res is None:
        return

    val_ok = bool(res.evidence_validation_status.get("passed", False))
    render_kpi_cards(
        [
            {"label": f"Target ({res.target_period})", "value": fmt_currency(res.actual_value) if res.target_metric in ("sales", "profit") else str(res.actual_value), "sub": f"Status: {res.status}"},
            {"label": f"Causal Baseline ({res.baseline_metadata.get('baseline_method')})", "value": fmt_currency(res.baseline_value) if res.target_metric in ("sales", "profit") else str(res.baseline_value), "sub": f"Comparison: {res.comparison_period}"},
            {"label": "Difference & Validation", "value": f"{res.absolute_difference:+,.2f} ({fmt_pct(res.pct_difference, signed=True)})", "sub": f"Validation: {'PASSED' if val_ok else 'PARTIAL'} | Queries: {len(res.executed_sql_references)} ({res.duration_seconds:.2f}s)"},
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Category Waterfall (strictly single dimension) + Regional Driver Comparison
    col_a, col_b = st.columns(2)
    with col_a:
        cat_rows = res.chart_tables.get("category", [])
        if cat_rows and res.target_metric in ("sales", "profit"):
            labels = ["Baseline"] + [str(r["group_label"]) for r in cat_rows] + ["Actual Total"]
            values = [float(res.baseline_value)] + [float(r["contribution_abs"]) for r in cat_rows] + [0.0]
            measures = ["absolute"] + ["relative"] * len(cat_rows) + ["total"]
            st.plotly_chart(
                build_waterfall_chart(labels, values, measures, title="Category Contribution Bridge (Non-Overlapping Single Dimension)"),
                width='stretch',
            )
    with col_b:
        reg_rows = res.chart_tables.get("region", [])
        if reg_rows:
            reg_df = pd.DataFrame(reg_rows).sort_values("contribution_abs", ascending=False)
            st.plotly_chart(
                build_horizontal_bar_chart(
                    reg_df,
                    y_col="group_label",
                    x_col="contribution_abs",
                    title="Regional Contribution vs Causal Baseline",
                ),
                width='stretch',
            )

    # Product Drivers & Orders x AOV / Discount Bands
    col_c, col_d = st.columns(2)
    with col_c:
        prod_rows = res.ranked_contributors.get("product", [])
        if prod_rows:
            p_df = pd.DataFrame(prod_rows).sort_values("contribution_abs", ascending=False)
            st.plotly_chart(
                build_horizontal_bar_chart(
                    p_df,
                    y_col="group_label",
                    x_col="contribution_abs",
                    title="Top Ranked Product Contributors (Single Dimension)",
                ),
                width='stretch',
            )
    with col_d:
        disc_bands = res.discount_analysis.get("bands", [])
        if disc_bands:
            d_df = pd.DataFrame(disc_bands)
            st.plotly_chart(
                build_horizontal_bar_chart(
                    d_df,
                    y_col="discount_band",
                    x_col="target_margin_pct",
                    title="Profit Margin (%) by Discount Band (Descriptive Association)",
                    x_label="Profit Margin (%)",
                    is_currency=False,
                    is_pct=True,
                ),
                width='stretch',
            )

    dec = res.decomposition or {}
    if dec:
        dec_df = pd.DataFrame(
            [
                {"Component": "Order Volume Effect", "USD Impact": dec.get("order_volume_contribution", 0.0)},
                {"Component": "Avg Order Value (AOV) Effect", "USD Impact": dec.get("aov_contribution", 0.0)},
                {"Component": "Net Revenue Change", "USD Impact": dec.get("revenue_change", 0.0)},
            ]
        )
        st.plotly_chart(
            build_grouped_bar_chart(
                dec_df,
                x_col="Component",
                y_cols=[("USD Impact", "Bennet Exact Decomposition (USD)")],
                title=f"Revenue = Orders × AOV Decomposition (Reconciled={dec.get('reconciled')}, Residual={dec.get('residual')})",
            ),
            width='stretch',
        )

    # Explicit opt-in Explain with AI button (never calls Gemini automatically!)
    asst = get_assistant_service()
    if st.button("Explain This Investigation with AI (Gemini)", disabled=(asst.gemini_client is None)):
        with st.spinner("Generating validated AI narrative..."):
            ai_res = asst.explain_investigation(
                question=f"Explain the root causes for {res.investigation_type} ({res.target_period}).",
                start_date=res.plan.get("target_start_date"),
                end_date=res.plan.get("target_end_date"),
                anomaly_date=res.plan.get("target_start_date") if res.investigation_type in ("historical_anomaly", "sales_spike", "sales_drop") else None,
                use_gemini=True,
            )
            st.session_state["last_investigation_ai_explanation"] = ai_res.to_dict()

    if st.session_state.get("last_investigation_ai_explanation"):
        ai_d = st.session_state["last_investigation_ai_explanation"]
        st.success(ai_d.get("executive_summary", ""))
        st.markdown(ai_d.get("detailed_explanation", ""))

    with st.expander("Supporting SQL Evidence, RAG Citations, & Data Limitations", expanded=False):
        st.warning("Never sum contributors across different dimensions (category + region + product); each partitions 100% of the same delta.")
        st.json(res.evidence_validation_status)
        if res.retrieved_knowledge_sources:
            st.markdown("**RAG Methodology Citations**")
            rag_df = pd.DataFrame(res.retrieved_knowledge_sources)
            rag_cols = [c for c in ("document_id", "document_title", "category", "cosine_similarity", "source_path") if c in rag_df.columns]
            st.dataframe(rag_df[rag_cols], width='stretch', hide_index=True)
        if res.executed_sql_references:
            for ref in res.executed_sql_references[:8]:
                st.caption(f"`{ref['query_tag']}` (`rows={ref['row_count']}`)")
                st.code(ref["validated_sql"], language="sql")
        for lim in res.data_limitations:
            st.markdown(f"- {lim}")
