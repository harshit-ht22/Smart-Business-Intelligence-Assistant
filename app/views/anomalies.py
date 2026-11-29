"""Anomaly Monitor page backed by Phase 11 AnomalyDetectionService."""

import pandas as pd
import streamlit as st

from app.charts import (
    build_anomaly_sales_chart,
    build_anomaly_score_chart,
    build_horizontal_bar_chart,
)
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_int
from app.service_registry import get_anomaly_service
from app.state import navigate_to


def render_anomalies_page() -> None:
    """Render daily anomaly scoring, threshold chart, severity table, and Investigator handoff."""
    render_page_header(
        title="Anomaly Monitor",
        subtitle="Causal 1D-CNN Autoencoder and statistical baselines identifying potential historical daily sales anomalies (2014–2017).",
        badge_text="Unverified Statistical Candidates",
        badge_tone="warn",
    )

    anom_svc = get_anomaly_service()
    available = anom_svc.get_available_models()
    rec_model, rationale = anom_svc.get_recommended_model()

    if not available:
        st.error("No anomaly detection models available.")
        return

    c1, c2 = st.columns([2, 3])
    with c1:
        def_idx = available.index(rec_model) if rec_model in available else 0
        selected_model = st.selectbox("Detection Model", options=available, index=def_idx)
    with c2:
        st.info(
            f"Validation-Selected Model: **{rec_model}** ({rationale or 'Highest 2016 synthetic Val F1'}).  \n"
            "Note: Historical flags are unverified statistical candidates requiring SQL Root Cause Investigation, NOT confirmed fraud or errors."
        )

    s_date = st.session_state["filter_start_date"]
    e_date = st.session_state["filter_end_date"]
    if s_date > e_date:
        st.warning("Fix date ordering in the sidebar filters first.")
        return

    try:
        scored_df = anom_svc.detect_anomalies(
            model_name=selected_model,
            start_date=s_date,
            end_date=e_date,
        )
        summary = anom_svc.get_anomaly_summary(
            model_name=selected_model,
            start_date=s_date,
            end_date=e_date,
        )
    except FileNotFoundError as exc:
        st.error(f"Missing anomaly model artifact: {exc}")
        return
    except Exception as exc:
        st.error(f"Anomaly scoring failed: {exc}")
        return

    if scored_df.empty or summary.get("empty"):
        st.warning("No daily observations fall inside the selected date window.")
        return

    thr = float(summary.get("threshold", 0.0))
    sev_counts = summary.get("severity_counts", {})
    render_kpi_cards(
        [
            {"label": "Flagged Potential Anomalies", "value": fmt_int(summary["n_potential_anomalies"]), "sub": f"Out of {fmt_int(summary['n_scored_days'])} scored days"},
            {"label": "Selected Detector", "value": selected_model, "sub": f"Frozen threshold: {thr:.6f}"},
            {"label": "Severity Breakdown", "value": f"High: {sev_counts.get('high', 0)} | Med: {sev_counts.get('medium', 0)}", "sub": f"Low: {sev_counts.get('low', 0)} (score-ratio tiers)"},
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.plotly_chart(build_anomaly_sales_chart(scored_df), width='stretch')
    st.plotly_chart(build_anomaly_score_chart(scored_df, threshold=thr), width='stretch')

    flagged = scored_df[scored_df["is_anomaly"] == True].sort_values("anomaly_score", ascending=False).reset_index(drop=True)  # noqa: E712

    st.markdown('<div class="smartbi-section-title">Inspect & Investigate Candidate Date</div>', unsafe_allow_html=True)
    if flagged.empty:
        st.info("Zero days exceeded the frozen threshold within the selected period.")
    else:
        cand_dates = flagged["order_date"].astype(str).tolist()
        sel_col1, sel_col2 = st.columns([2, 1])
        with sel_col1:
            chosen_date = st.selectbox("Select Candidate Anomaly Date", options=cand_dates, index=0)
        cand_row = flagged[flagged["order_date"].astype(str) == chosen_date].iloc[0]
        with sel_col2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button("Investigate in Root Cause Investigator", type="primary", width='stretch'):
                navigate_to(
                    "Root Cause Investigator",
                    investigator_anomaly_date=chosen_date,
                    investigator_workflow="historical_anomaly",
                )
                st.rerun()

        y_col = "actual_sales" if "actual_sales" in cand_row.index else "sales"
        recon = cand_row.get("reconstructed_sales")
        render_kpi_cards(
            [
                {"label": "Candidate Date", "value": str(cand_row["order_date"]), "sub": f"Direction: {cand_row.get('direction', 'N/A')}"},
                {"label": "Actual SQLite Sales", "value": fmt_currency(cand_row[y_col]), "sub": f"Severity tier: {cand_row.get('severity', 'N/A')}"},
                {"label": "Anomaly Score vs Threshold", "value": f"{float(cand_row['anomaly_score']):.5f}", "sub": f"Threshold: {thr:.5f} | Model est: {fmt_currency(recon) if pd.notna(recon) else 'N/A'}"},
            ],
            columns_per_row=3,
        )

        st.markdown("**All Flagged Candidates (Current Range)**")
        show_cols = [c for c in ("order_date", y_col, "reconstructed_sales", "anomaly_score", "threshold", "severity", "direction", "model_name") if c in flagged.columns]
        st.dataframe(flagged[show_cols], width='stretch', hide_index=True)

    st.warning(
        "Known Limitation: Univariate daily detectors exhibit strong spike recall but weak sales-drop detection amidst 221 zero-sales days. "
        "Synthetic 2017 benchmark F1 (CNN 0.4337 vs Robust Z-score 0.6800) measures injected artificial anomalies, not real-world fraud accuracy."
    )
