"""Navigation metadata and cross-page routing helpers for SmartBI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    """Metadata describing a single dashboard page and its filter capabilities."""

    title: str
    group: str
    short_desc: str
    supports_global_filters: bool = False
    supports_date_filters: bool = False


NAV_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("WORKSPACE", ("Executive Overview", "AI Business Copilot", "Business Analytics")),
    ("PREDICTIVE INTELLIGENCE", ("Sales Forecasting", "Anomaly Monitor", "Root Cause Investigator")),
    ("KNOWLEDGE AND SYSTEM", ("Knowledge Explorer", "Model Performance", "Data Explorer", "System Health")),
)

PAGES: dict[str, PageSpec] = {
    "Executive Overview": PageSpec(
        title="Executive Overview",
        group="WORKSPACE",
        short_desc="Verified KPI summary, revenue & profit trends, and category/regional drivers.",
        supports_global_filters=True,
        supports_date_filters=True,
    ),
    "AI Business Copilot": PageSpec(
        title="AI Business Copilot",
        group="WORKSPACE",
        short_desc="Evidence-grounded conversational assistant unifying SQL, Analytics, ML, RAG, and Investigator.",
    ),
    "Business Analytics": PageSpec(
        title="Business Analytics",
        group="WORKSPACE",
        short_desc="Multi-tab deep dive across Sales Trends, Products, Regions, Customers, and Discounts.",
        supports_global_filters=True,
        supports_date_filters=True,
    ),
    "Sales Forecasting": PageSpec(
        title="Sales Forecasting",
        group="PREDICTIVE INTELLIGENCE",
        short_desc="Historical sales, 2017 backtest comparison (Seasonal Naive vs LSTM), and hypothetical projections.",
    ),
    "Anomaly Monitor": PageSpec(
        title="Anomaly Monitor",
        group="PREDICTIVE INTELLIGENCE",
        short_desc="1D-CNN Autoencoder and statistical rolling baselines for potential historical anomalies.",
        supports_date_filters=True,
    ),
    "Root Cause Investigator": PageSpec(
        title="Root Cause Investigator",
        group="PREDICTIVE INTELLIGENCE",
        short_desc="Validated read-only SQL drill-downs, Bennet Orders x AOV decomposition, and RAG citations.",
    ),
    "Knowledge Explorer": PageSpec(
        title="Knowledge Explorer",
        group="KNOWLEDGE AND SYSTEM",
        short_desc="Semantic search across the 36-document ChromaDB business knowledge base.",
    ),
    "Model Performance": PageSpec(
        title="Model Performance",
        group="KNOWLEDGE AND SYSTEM",
        short_desc="Transparent benchmark metrics across Text-to-SQL, Forecasting, Anomaly, RAG, Investigator, and Assistant.",
    ),
    "Data Explorer": PageSpec(
        title="Data Explorer",
        group="KNOWLEDGE AND SYSTEM",
        short_desc="Read-only inspection of the normalized 5-table SQLite schema and validated SQL queries.",
    ),
    "System Health": PageSpec(
        title="System Health",
        group="KNOWLEDGE AND SYSTEM",
        short_desc="Readiness diagnostics across database, trained models, ChromaDB index, and Gemini config.",
    ),
}

ALL_PAGE_NAMES: tuple[str, ...] = tuple(PAGES.keys())
