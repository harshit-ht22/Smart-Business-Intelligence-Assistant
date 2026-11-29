"""Session state management and isolated per-session copilot history for SmartBI."""

import uuid
import streamlit as st

from app.navigation import ALL_PAGE_NAMES
from services.insights.models import ConversationContext

DEFAULT_START_DATE = "2014-01-03"
DEFAULT_END_DATE = "2017-12-30"


def init_session_state() -> None:
    """Initialize all expected Streamlit session keys safely if missing."""
    defaults: dict[str, object] = {
        "smartbi_page": "Executive Overview",
        "filter_year": "All",
        "filter_start_date": DEFAULT_START_DATE,
        "filter_end_date": DEFAULT_END_DATE,
        "filter_category": "All",
        "filter_sub_category": "All",
        "filter_region": "All",
        "filter_state": "All",
        "filter_segment": "All",
        # Copilot isolated per-user session state (never shared globally via cache_resource)
        "copilot_session_id": f"ui_{uuid.uuid4().hex[:8]}",
        "copilot_messages": [],
        "copilot_context": ConversationContext(session_id=f"ui_{uuid.uuid4().hex[:8]}"),
        "copilot_use_gemini": None,
        "copilot_pending_question": None,
        # Cross-page Anomaly -> Investigator state
        "investigator_anomaly_date": "2014-03-18",
        "investigator_workflow": "historical_anomaly",
        "last_investigation_result": None,
        "last_investigation_ai_explanation": None,
        # Live connectivity optional check result
        "live_gemini_probe": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_global_filters() -> None:
    """Reset shared analytical filters back to full-dataset defaults."""
    st.session_state["filter_year"] = "All"
    st.session_state["filter_start_date"] = DEFAULT_START_DATE
    st.session_state["filter_end_date"] = DEFAULT_END_DATE
    st.session_state["filter_category"] = "All"
    st.session_state["filter_sub_category"] = "All"
    st.session_state["filter_region"] = "All"
    st.session_state["filter_state"] = "All"
    st.session_state["filter_segment"] = "All"


def navigate_to(page_name: str, **updates: object) -> None:
    """Programmatically navigate to an approved page with optional prefill state."""
    if page_name not in ALL_PAGE_NAMES:
        raise ValueError(f"Unknown page {page_name!r}.")
    st.session_state["smartbi_page"] = page_name
    for k, v in updates.items():
        st.session_state[k] = v


def reset_copilot_session() -> None:
    """Start a fresh bounded Copilot conversation session cleanly."""
    new_id = f"ui_{uuid.uuid4().hex[:8]}"
    st.session_state["copilot_session_id"] = new_id
    st.session_state["copilot_messages"] = []
    st.session_state["copilot_context"] = ConversationContext(session_id=new_id)
    st.session_state["copilot_pending_question"] = None
