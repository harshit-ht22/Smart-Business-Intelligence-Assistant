"""Light SaaS design tokens and minimal custom CSS for SmartBI."""

import html
import streamlit as st

COLORS: dict[str, str] = {
    "bg": "#F6F8FC",
    "card": "#FFFFFF",
    "primary": "#244BDB",
    "primary_soft": "#EEF2FF",
    "text": "#172033",
    "secondary_text": "#64748B",
    "border": "#E2E8F0",
    "positive": "#15803D",
    "positive_soft": "#DCFCE7",
    "negative": "#DC2626",
    "negative_soft": "#FEE2E2",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "info_sky": "#0284C7",
    "slate": "#475569",
}

CHART_SEQUENCE: list[str] = [
    "#244BDB",
    "#0284C7",
    "#15803D",
    "#D97706",
    "#64748B",
    "#DC2626",
]


def inject_smartbi_theme() -> None:
    """Apply clean SaaS light-theme styling across cards, sidebar, tables, and badges."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F6F8FC;
            color: #172033;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .smartbi-header-bar {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 16px;
        }
        .smartbi-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            height: 100%;
        }
        .smartbi-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 4px;
        }
        .smartbi-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #172033;
            line-height: 1.25;
        }
        .smartbi-kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 4px;
        }
        .smartbi-badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            border: 1px solid #E2E8F0;
        }
        .smartbi-badge-ok {
            background: #DCFCE7;
            color: #15803D;
            border-color: #BBF7D0;
        }
        .smartbi-badge-warn {
            background: #FEF3C7;
            color: #92400E;
            border-color: #FDE68A;
        }
        .smartbi-badge-err {
            background: #FEE2E2;
            color: #DC2626;
            border-color: #FECACA;
        }
        .smartbi-badge-info {
            background: #EEF2FF;
            color: #244BDB;
            border-color: #C7D2FE;
        }
        .smartbi-section-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #172033;
            margin: 6px 0 10px 0;
        }
        .smartbi-muted-note {
            font-size: 0.84rem;
            color: #64748B;
        }
        .smartbi-sidebar-brand {
            padding: 4px 0 10px 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 10px;
        }
        .smartbi-sidebar-group {
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #64748B;
            text-transform: uppercase;
            margin: 12px 0 4px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(label: str, tone: str = "info") -> str:
    """Render an escaped semantic status pill combining text and color."""
    tone_cls = {
        "ok": "smartbi-badge-ok",
        "warn": "smartbi-badge-warn",
        "err": "smartbi-badge-err",
        "info": "smartbi-badge-info",
    }.get(tone, "smartbi-badge-info")
    return f'<span class="smartbi-badge {tone_cls}">{html.escape(label)}</span>'
