"""AI Business Copilot conversational workspace powered by BusinessAssistantService."""

import pandas as pd
import streamlit as st

from app.charts import (
    build_anomaly_sales_chart,
    build_forecast_chart,
    build_horizontal_bar_chart,
)
from app.components.evidence_panel import render_assistant_evidence_tabs
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_int, fmt_pct
from app.service_registry import get_assistant_service, get_forecasting_service
from app.state import reset_copilot_session

STARTER_QUESTIONS: tuple[str, ...] = (
    "What is our total revenue?",
    "Which region is most profitable?",
    "Why did revenue increase in November 2017?",
    "How can Furniture profitability improve?",
    "Predict sales for the next three months.",
    "Find unusual sales spikes in 2017.",
)


def _render_inline_visuals(res_dict: dict) -> None:
    """Render compact chart-ready insights cleanly inside assistant turns."""
    chart_data = res_dict.get("chart_ready_data", {})
    preds = res_dict.get("model_predictions", {})

    # Forecast inline chart
    if "forecasting" in preds and preds["forecasting"].get("series"):
        fc_bundle = preds["forecasting"]["series"]
        rec_model = preds["forecasting"].get("recommended_model", "seasonal_naive")
        show_model = rec_model if rec_model in fc_bundle else next(iter(fc_bundle.keys()))
        fc_df = pd.DataFrame(fc_bundle[show_model])
        hist_df = get_forecasting_service().get_historical_sales()
        st.plotly_chart(
            build_forecast_chart(
                hist_df=hist_df.tail(24),
                test_pred_df=None,
                future_df=fc_df,
                selected_model=show_model,
                title=f"Hypothetical Projection ({show_model})",
            ),
            width='stretch',
        )
        return

    # Anomaly inline chart
    anom_cands = chart_data.get("anomaly_candidates")
    if anom_cands:
        cand_df = pd.DataFrame(anom_cands)
        if not cand_df.empty and "order_date" in cand_df.columns:
            st.dataframe(
                cand_df[["order_date", "actual_sales", "anomaly_score", "severity", "model_name"]].head(8),
                width='stretch',
                hide_index=True,
            )
        return

    # Root-cause category or region contribution bar
    contributors = res_dict.get("ranked_business_contributors", {})
    if contributors.get("category"):
        cat_df = pd.DataFrame(contributors["category"][:6])
        if "group_label" in cat_df.columns and "contribution_abs" in cat_df.columns:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    cat_df,
                    y_col="group_label",
                    x_col="contribution_abs",
                    title="Observed Category Contributions vs Baseline",
                    height=260,
                ),
                width='stretch',
            )
    elif chart_data.get("regional_performance_regions"):
        reg_df = pd.DataFrame(chart_data["regional_performance_regions"])
        if "region" in reg_df.columns and "profit" in reg_df.columns:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    reg_df.sort_values("profit", ascending=False),
                    y_col="region",
                    x_col="profit",
                    title="Regional Profit Comparison (USD)",
                    height=260,
                ),
                width='stretch',
            )


def _submit_copilot_question(question: str, use_gemini: bool) -> None:
    """Execute BusinessAssistantService.ask() cleanly once per user submission."""
    svc = get_assistant_service()
    ctx = st.session_state["copilot_context"]
    st.session_state["copilot_messages"].append({"role": "user", "content": question})

    with st.spinner("Running verified BI services & validating evidence..."):
        response = svc.ask(
            question=question,
            context=ctx,
            use_gemini=use_gemini,
        )
    st.session_state["copilot_messages"].append(
        {"role": "assistant", "response": response.to_dict()}
    )


def render_copilot_page() -> None:
    """Render interactive SmartBI Copilot chat workspace without duplicate reruns."""
    render_page_header(
        title="AI Business Copilot",
        subtitle="Ask natural-language questions across SQLite, Analytics, LSTM/Naive Forecasting, CNN Anomalies, Root-Cause Investigator, and RAG.",
        badge_text=f"Session {st.session_state['copilot_session_id']}",
        badge_tone="info",
    )

    svc = get_assistant_service()
    gemini_available = svc.gemini_client is not None

    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
    with ctrl1:
        default_gem = gemini_available if st.session_state.get("copilot_use_gemini") is None else bool(st.session_state["copilot_use_gemini"] and gemini_available)
        use_gemini = st.toggle(
            "Enable Gemini Grounded Narrative Synthesis",
            value=default_gem,
            disabled=not gemini_available,
            help="When off or when Gemini is unavailable/rejected, verified deterministic evidence responses are rendered.",
        )
        st.session_state["copilot_use_gemini"] = use_gemini
        if not gemini_available:
            st.caption("Gemini API key not configured; Copilot runs seamlessly in verified deterministic fallback mode.")
    with ctrl2:
        if st.button("New Conversation", width='stretch'):
            reset_copilot_session()
            st.rerun()
    with ctrl3:
        if st.button("Clear History", width='stretch'):
            reset_copilot_session()
            st.rerun()

    # Suggested starter buttons
    st.markdown('<div class="smartbi-section-title">Starter Questions</div>', unsafe_allow_html=True)
    btn_cols = st.columns(3)
    for idx, q_text in enumerate(STARTER_QUESTIONS):
        if btn_cols[idx % 3].button(q_text, key=f"starter_{idx}", width='stretch'):
            st.session_state["copilot_pending_question"] = q_text

    # Render existing chat history cleanly WITHOUT re-calling Gemini on reruns
    for turn_idx, msg in enumerate(st.session_state["copilot_messages"]):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            res_dict = msg["response"]
            with st.chat_message("assistant"):
                st.markdown(f"**{res_dict.get('executive_summary', '')}**")
                if res_dict.get("clarification_question"):
                    st.info(res_dict["clarification_question"])
                else:
                    st.markdown(res_dict.get("detailed_explanation", ""))
                _render_inline_visuals(res_dict)
                render_assistant_evidence_tabs(res_dict)

    # Accept chat input or starter prompt trigger
    typed_q = st.chat_input("Ask about Superstore revenue, profitability, forecasts, anomalies, or KPI definitions...")
    pending_q = st.session_state.pop("copilot_pending_question", None)
    active_q = typed_q or pending_q
    if active_q:
        _submit_copilot_question(active_q, use_gemini=use_gemini)
        st.rerun()
