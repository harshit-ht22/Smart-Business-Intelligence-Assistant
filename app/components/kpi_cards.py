"""Compact SaaS KPI card grid and status badges for SmartBI."""

import html
from typing import Any

import streamlit as st

from app.theme import status_badge_html


def render_kpi_cards(items: list[dict[str, Any]], columns_per_row: int = 3) -> None:
    """Render clean metric cards with escaped labels, formatted values, and optional delta notes."""
    if not items:
        return
    for start in range(0, len(items), columns_per_row):
        row_items = items[start : start + columns_per_row]
        cols = st.columns(len(row_items))
        for col, item in zip(cols, row_items):
            label = html.escape(str(item.get("label", "")))
            value = html.escape(str(item.get("value", "N/A")))
            sub = html.escape(str(item.get("sub", ""))) if item.get("sub") else ""
            sub_color = item.get("sub_color", "#64748B")
            sub_html = (
                f'<div class="smartbi-kpi-sub" style="color:{sub_color};">{sub}</div>'
                if sub
                else ""
            )
            col.markdown(
                f"""
                <div class="smartbi-kpi-card">
                    <div class="smartbi-kpi-label">{label}</div>
                    <div class="smartbi-kpi-value">{value}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_page_header(title: str, subtitle: str, badge_text: str | None = None, badge_tone: str = "info") -> None:
    """Render clean header banner with page title and dataset/mode indicator."""
    badge = status_badge_html(badge_text, tone=badge_tone) if badge_text else ""
    st.markdown(
        f"""
        <div class="smartbi-header-bar">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:1.35rem; font-weight:700; color:#172033;">{html.escape(title)}</div>
                    <div class="smartbi-muted-note">{html.escape(subtitle)}</div>
                </div>
                <div>{badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
