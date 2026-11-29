"""SmartBI — Smart Business Intelligence Assistant (Phase 15 Streamlit Application)."""

import streamlit as st

from app.components.filters import render_sidebar_shell
from app.state import init_session_state
from app.theme import inject_smartbi_theme
from app.views.anomalies import render_anomalies_page
from app.views.analytics import render_analytics_page
from app.views.copilot import render_copilot_page
from app.views.data_explorer import render_data_explorer_page
from app.views.evaluation import render_evaluation_page
from app.views.forecasting import render_forecasting_page
from app.views.investigator import render_investigator_page
from app.views.knowledge import render_knowledge_page
from app.views.overview import render_overview_page
from app.views.system_health import render_system_health_page

PAGE_RENDERERS = {
    "Executive Overview": render_overview_page,
    "AI Business Copilot": render_copilot_page,
    "Business Analytics": render_analytics_page,
    "Sales Forecasting": render_forecasting_page,
    "Anomaly Monitor": render_anomalies_page,
    "Root Cause Investigator": render_investigator_page,
    "Knowledge Explorer": render_knowledge_page,
    "Model Performance": render_evaluation_page,
    "Data Explorer": render_data_explorer_page,
    "System Health": render_system_health_page,
}


def main() -> None:
    """Configure SmartBI page shell and dispatch strictly the active view."""
    st.set_page_config(
        page_title="SmartBI — Smart Business Intelligence Assistant",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_smartbi_theme()
    active_page = render_sidebar_shell()
    renderer = PAGE_RENDERERS.get(active_page, render_overview_page)
    renderer()


if __name__ == "__main__":
    main()
