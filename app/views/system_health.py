"""System Health & Diagnostics view without exposing secrets or .env values."""

import pandas as pd
import streamlit as st

from config.settings import load_settings
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.service_registry import (
    get_anomaly_service,
    get_assistant_service,
    get_database_service,
    get_forecasting_service,
    get_rag_service,
    load_all_evaluation_artifacts,
    run_explicit_live_gemini_probe,
)


def render_system_health_page() -> None:
    """Render dependency, model artifact, RAG index, and Gemini readiness diagnostics."""
    render_page_header(
        title="System Health",
        subtitle="Live inspection of database readiness, saved ML artifacts, ChromaDB vector store, and Gemini configuration.",
        badge_text="Diagnostics",
        badge_tone="info",
    )

    cfg = load_settings()
    db = get_database_service()
    fc = get_forecasting_service()
    anom = get_anomaly_service()
    rag = get_rag_service()
    asst = get_assistant_service()

    rag_health = rag.check_index_health() if rag is not None else {"healthy": False, "chunk_count": 0}
    has_key = cfg.has_gemini_api_key()
    probe = st.session_state.get("live_gemini_probe")

    gemini_state = (
        f"Verified ({probe['latency_ms']} ms)"
        if isinstance(probe, dict) and probe.get("status") == "CONNECTED"
        else ("Configured (Not Live-Verified)" if has_key else "Not Configured")
    )

    render_kpi_cards(
        [
            {"label": "SQLite Read-Only DB", "value": "READY" if db.db_path.is_file() else "MISSING", "sub": "PRAGMA query_only + URI ?mode=ro"},
            {"label": "Gemini Configuration", "value": gemini_state, "sub": f"Model: {cfg.gemini_model} (key redacted)"},
            {"label": "ChromaDB Vector Index", "value": f"{rag_health.get('chunk_count', 0)} Chunks" if rag_health.get("healthy") else "UNAVAILABLE", "sub": "all-MiniLM-L6-v2 (CPU)"},
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    rows = [
        {"Component": "SQLite Database (`data/business_intelligence.db`)", "Available": db.db_path.is_file(), "Notes": "5 tables, 9,994 line items (2014-01-03..2017-12-30)"},
        {"Component": "SQL Safety Validator (SQLGlot AST)", "Available": True, "Notes": f"Max rows cap={cfg.sql_max_rows}, timeout={cfg.sql_query_timeout_seconds}s"},
        {"Component": "Forecasting LSTM (`lstm_sales.keras`)", "Available": fc.lstm_model_path.is_file(), "Notes": f"Available models: {', '.join(fc.get_available_models())}"},
        {"Component": "Anomaly CNN (`cnn_autoencoder.keras`)", "Available": anom.cnn_model_path.is_file(), "Notes": f"Available detectors: {', '.join(anom.get_available_models())}"},
        {"Component": "ChromaDB + SentenceTransformer", "Available": bool(rag_health.get("healthy")), "Notes": f"36 docs / {rag_health.get('chunk_count', 0)} chunks"},
        {"Component": "Unified BusinessAssistantService", "Available": True, "Notes": f"Capabilities: {len(asst.get_supported_capabilities()['supported_intents'])} intents"},
    ]
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("Test Live Gemini Connection", type="primary", disabled=not has_key):
            with st.spinner("Sending minimal verification ping to Gemini..."):
                st.session_state["live_gemini_probe"] = run_explicit_live_gemini_probe()
            st.rerun()
    with c2:
        if probe:
            if probe.get("status") == "CONNECTED":
                st.success(f"Live Gemini API verified: model `{probe.get('model')}` responded `{probe.get('reply')}` in {probe.get('latency_ms')} ms.")
            else:
                st.error(f"Live Gemini connectivity check failed: {probe.get('error')}")
        else:
            st.caption("Live Gemini connectivity is tested ONLY when you click the button (prevents API quota consumption on reruns).")

    with st.expander("Saved Evaluation Artifact Status", expanded=False):
        arts = load_all_evaluation_artifacts()
        art_rows = [{"Artifact": k, "Present": v is not None} for k, v in arts.items()]
        st.dataframe(pd.DataFrame(art_rows), width='stretch', hide_index=True)

    st.caption("Security Notice: `.env` values and `GEMINI_API_KEY` are never displayed in System Health. SmartBI is an academic prototype with defense-in-depth protections.")
