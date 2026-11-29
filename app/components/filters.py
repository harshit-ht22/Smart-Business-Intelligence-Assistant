"""Sidebar navigation shell and context-aware Global Filters for SmartBI."""

from datetime import date, datetime
from typing import Any

import streamlit as st

from app.formatters import safe_text
from app.navigation import ALL_PAGE_NAMES, NAV_GROUPS, PAGES
from app.service_registry import get_cached_filter_options, get_system_startup_health
from app.state import reset_global_filters
from app.theme import status_badge_html


def _to_date(val: str, fallback: date) -> date:
    """Parse ISO string to date safely."""
    try:
        return datetime.strptime(val, "%Y-%m-%d").date()
    except Exception:
        return fallback


def render_sidebar_shell() -> str:
    """Render SmartBI branding, grouped navigation, system indicator, & page-appropriate filters."""
    with st.sidebar:
        st.markdown(
            """
            <div class="smartbi-sidebar-brand">
                <div style="font-size:1.15rem; font-weight:700; color:#172033;">SmartBI</div>
                <div style="font-size:0.78rem; color:#64748B;">Smart Business Intelligence Assistant</div>
                <div style="font-size:0.74rem; color:#244BDB; font-weight:600; margin-top:4px;">Superstore History: 2014-01-03 to 2017-12-30</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation grouped clearly by workflow category without clutter
        current_page = st.session_state.get("smartbi_page", "Executive Overview")
        if current_page not in ALL_PAGE_NAMES:
            current_page = "Executive Overview"

        for group_label, page_names in NAV_GROUPS:
            st.markdown(f'<div class="smartbi-sidebar-group">{safe_text(group_label)}</div>', unsafe_allow_html=True)
            for p_name in page_names:
                btn_type = "primary" if p_name == current_page else "secondary"
                if st.button(p_name, key=f"nav_{p_name}", width='stretch', type=btn_type):
                    st.session_state["smartbi_page"] = p_name
                    st.rerun()

        page_spec = PAGES[current_page]

        # Context-aware global filters shown ONLY when relevant page supports them
        if page_spec.supports_date_filters or page_spec.supports_global_filters:
            st.divider()
            st.markdown('<div class="smartbi-sidebar-group">Global Filters</div>', unsafe_allow_html=True)
            opts = get_cached_filter_options()
            min_d = _to_date(str(opts.get("min_date", "2014-01-03")), date(2014, 1, 3))
            max_d = _to_date(str(opts.get("max_date", "2017-12-30")), date(2017, 12, 30))

            if page_spec.supports_date_filters:
                year_choices = ["All"] + [str(y) for y in opts.get("years", ["2014", "2015", "2016", "2017"])]
                sel_year = st.selectbox(
                    "Year Shortcut",
                    options=year_choices,
                    index=year_choices.index(st.session_state["filter_year"])
                    if st.session_state["filter_year"] in year_choices
                    else 0,
                    key="sb_year_select",
                )
                if sel_year != st.session_state["filter_year"]:
                    st.session_state["filter_year"] = sel_year
                    if sel_year == "All":
                        st.session_state["filter_start_date"] = min_d.isoformat()
                        st.session_state["filter_end_date"] = max_d.isoformat()
                    else:
                        y_start = max(min_d, date(int(sel_year), 1, 1))
                        y_end = min(max_d, date(int(sel_year), 12, 31))
                        st.session_state["filter_start_date"] = y_start.isoformat()
                        st.session_state["filter_end_date"] = y_end.isoformat()

                cur_s = _to_date(st.session_state["filter_start_date"], min_d)
                cur_e = _to_date(st.session_state["filter_end_date"], max_d)
                d_start = st.date_input("Start Date", value=cur_s, min_value=min_d, max_value=max_d, key="sb_start_date")
                d_end = st.date_input("End Date", value=cur_e, min_value=min_d, max_value=max_d, key="sb_end_date")
                if d_start > d_end:
                    st.error("Start Date cannot be after End Date.")
                else:
                    st.session_state["filter_start_date"] = d_start.isoformat()
                    st.session_state["filter_end_date"] = d_end.isoformat()

            if page_spec.supports_global_filters:
                cat_opts = ["All"] + list(opts.get("categories", []))
                sub_opts = ["All"] + list(opts.get("sub_categories", []))
                reg_opts = ["All"] + list(opts.get("regions", []))
                state_opts = ["All"] + list(opts.get("states", []))
                seg_opts = ["All"] + list(opts.get("segments", []))

                st.session_state["filter_category"] = st.selectbox(
                    "Category",
                    cat_opts,
                    index=cat_opts.index(st.session_state["filter_category"])
                    if st.session_state["filter_category"] in cat_opts
                    else 0,
                )
                st.session_state["filter_sub_category"] = st.selectbox(
                    "Sub-Category",
                    sub_opts,
                    index=sub_opts.index(st.session_state["filter_sub_category"])
                    if st.session_state["filter_sub_category"] in sub_opts
                    else 0,
                )
                st.session_state["filter_region"] = st.selectbox(
                    "Region",
                    reg_opts,
                    index=reg_opts.index(st.session_state["filter_region"])
                    if st.session_state["filter_region"] in reg_opts
                    else 0,
                )
                st.session_state["filter_state"] = st.selectbox(
                    "State",
                    state_opts,
                    index=state_opts.index(st.session_state["filter_state"])
                    if st.session_state["filter_state"] in state_opts
                    else 0,
                )
                st.session_state["filter_segment"] = st.selectbox(
                    "Customer Segment",
                    seg_opts,
                    index=seg_opts.index(st.session_state["filter_segment"])
                    if st.session_state["filter_segment"] in seg_opts
                    else 0,
                )

            if st.button("Reset Filters", width='stretch', key="sb_reset_filters"):
                reset_global_filters()
                st.rerun()

        # Compact service status strip
        st.divider()
        health = get_system_startup_health()
        st.markdown('<div class="smartbi-sidebar-group">Service Status</div>', unsafe_allow_html=True)
        db_badge = status_badge_html("DB Ready" if health["database_ok"] else "DB Missing", "ok" if health["database_ok"] else "err")
        ml_badge = status_badge_html("Models Ready" if (health["lstm_artifact_ok"] and health["cnn_artifact_ok"]) else "Models Partial", "ok" if (health["lstm_artifact_ok"] and health["cnn_artifact_ok"]) else "warn")
        rag_badge = status_badge_html(f"RAG {health['rag_chunks']} Chunks" if health["rag_ok"] else "RAG Offline", "ok" if health["rag_ok"] else "warn")
        gem_badge = status_badge_html("Gemini Configured" if health["gemini_configured"] else "Gemini Offline", "info" if health["gemini_configured"] else "warn")
        st.markdown(f"{db_badge} {ml_badge}<br/><div style='margin-top:6px;'>{rag_badge} {gem_badge}</div>", unsafe_allow_html=True)

    return current_page


def render_active_filters_banner() -> None:
    """Display compact bar showing currently applied dataset filters."""
    parts = [f"Dates: {st.session_state['filter_start_date']} to {st.session_state['filter_end_date']}"]
    for label, key in (
        ("Category", "filter_category"),
        ("Sub-Category", "filter_sub_category"),
        ("Region", "filter_region"),
        ("State", "filter_state"),
        ("Segment", "filter_segment"),
    ):
        val = st.session_state.get(key, "All")
        if val != "All":
            parts.append(f"{label}: {val}")
    st.info("Active Filters — " + " | ".join(parts))
