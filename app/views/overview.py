"""Executive Overview page driven strictly by AnalyticsService."""

import pandas as pd
import streamlit as st

from app.charts import (
    build_donut_chart,
    build_dual_trend_chart,
    build_grouped_bar_chart,
    build_horizontal_bar_chart,
)
from app.components.filters import render_active_filters_banner
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_int, fmt_pct
from app.service_registry import get_cached_overview_bundle


def render_overview_page() -> None:
    """Render dynamic verified Superstore KPIs, interactive trends, and highlights."""
    render_page_header(
        title="Executive Overview",
        subtitle="Deterministic KPIs, sales trends, category mix, and profitability highlights from read-only SQLite.",
        badge_text="SQLite Verified",
        badge_tone="ok",
    )
    render_active_filters_banner()

    if st.session_state["filter_start_date"] > st.session_state["filter_end_date"]:
        st.warning("Fix date ordering in the sidebar filters to load Overview metrics.")
        return

    with st.spinner("Loading verified business KPIs..."):
        bundle = get_cached_overview_bundle(
            start_date=st.session_state["filter_start_date"],
            end_date=st.session_state["filter_end_date"],
            category=st.session_state["filter_category"],
            sub_category=st.session_state["filter_sub_category"],
            region=st.session_state["filter_region"],
            state=st.session_state["filter_state"],
            segment=st.session_state["filter_segment"],
        )

    kpis = bundle["kpis"]
    if kpis.get("empty") or int(kpis.get("total_orders", 0)) == 0:
        st.warning("No historical Superstore transactions match the current filters. Try clicking 'Reset Filters' in the sidebar.")
        return

    rev_growth = fmt_pct(kpis.get("revenue_growth_pct"), signed=True) if kpis.get("revenue_growth_pct") is not None else "Full Range"
    prof_growth = fmt_pct(kpis.get("profit_growth_pct"), signed=True) if kpis.get("profit_growth_pct") is not None else "Full Range"

    render_kpi_cards(
        [
            {
                "label": "Total Revenue",
                "value": fmt_currency(kpis["total_revenue"]),
                "sub": f"Period comparison: {rev_growth}",
                "sub_color": "#15803D" if (kpis.get("revenue_growth_pct") or 0) >= 0 else "#DC2626",
            },
            {
                "label": "Total Profit",
                "value": fmt_currency(kpis["total_profit"]),
                "sub": f"Profit change: {prof_growth}",
                "sub_color": "#15803D" if (kpis.get("profit_growth_pct") or 0) >= 0 else "#DC2626",
            },
            {
                "label": "Profit Margin",
                "value": fmt_pct(kpis["profit_margin_pct"]),
                "sub": f"Avg line discount: {kpis['average_line_item_discount']:.4f}",
            },
            {
                "label": "Total Orders",
                "value": fmt_int(kpis["total_orders"]),
                "sub": f"Units sold: {fmt_int(kpis['total_quantity'])}",
            },
            {
                "label": "Total Customers",
                "value": fmt_int(kpis["total_customers"]),
                "sub": f"Distinct SKUs sold: {fmt_int(kpis['total_products_sold'])}",
            },
            {
                "label": "Average Order Value",
                "value": fmt_currency(kpis["average_order_value"]),
                "sub": "Revenue / distinct orders",
            },
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Row 1 Charts: Monthly Trend & Annual Comparison
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(
            build_dual_trend_chart(
                bundle["monthly_df"], x_col="year_month", title="Monthly Revenue & Profit Trend (USD)"
            ),
            width='stretch',
        )
    with c2:
        yearly_df: pd.DataFrame = bundle["yearly_df"]
        st.plotly_chart(
            build_grouped_bar_chart(
                yearly_df,
                x_col="year",
                y_cols=[("revenue", "Revenue"), ("profit", "Profit")],
                title="Annual Revenue & Profit Performance (USD)",
            ),
            width='stretch',
        )

    # Row 2 Charts: Category Mix & Regional Profitability
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            build_donut_chart(
                bundle["categories_df"],
                names_col="category",
                values_col="revenue",
                title="Category Revenue Contribution",
            ),
            width='stretch',
        )
    with c4:
        st.plotly_chart(
            build_horizontal_bar_chart(
                bundle["regions_df"].sort_values("profit", ascending=False),
                y_col="region",
                x_col="profit",
                title="Regional Profitability (Total Profit USD)",
            ),
            width='stretch',
        )

    # Row 3 Charts: Top Products & Loss-Making Sub-Categories
    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(
            build_horizontal_bar_chart(
                bundle["top_products_df"],
                y_col="product_name",
                x_col="revenue",
                title="Top Products by Revenue (USD)",
            ),
            width='stretch',
        )
    with c6:
        loss_subs = bundle["loss_sub_categories_df"]
        if loss_subs is not None and not loss_subs.empty:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    loss_subs,
                    y_col="sub_category",
                    x_col="profit",
                    title="Loss-Making Sub-Categories (Net Profit USD)",
                ),
                width='stretch',
            )
        else:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    bundle["sub_categories_df"].sort_values("profit").head(8),
                    y_col="sub_category",
                    x_col="profit",
                    title="Lowest-Profit Sub-Categories (USD)",
                ),
                width='stretch',
            )

    # Deterministic Business Highlights
    st.markdown('<div class="smartbi-section-title">Deterministic Business Highlights</div>', unsafe_allow_html=True)
    highlights: list[str] = []
    cats_df = bundle["categories_df"]
    if not cats_df.empty:
        top_cat = cats_df.sort_values("revenue", ascending=False).iloc[0]
        highlights.append(
            f"**Top Category:** `{top_cat['category']}` leads with {fmt_currency(top_cat['revenue'])} revenue and {fmt_currency(top_cat['profit'])} profit ({fmt_pct(top_cat['profit_margin_pct'])} margin)."
        )
    regs_df = bundle["regions_df"]
    if not regs_df.empty:
        top_reg = regs_df.sort_values("profit", ascending=False).iloc[0]
        low_reg = regs_df.sort_values("profit", ascending=True).iloc[0]
        highlights.append(
            f"**Regional Spread:** `{top_reg['region']}` generated highest profit ({fmt_currency(top_reg['profit'])}), while `{low_reg['region']}` recorded lowest ({fmt_currency(low_reg['profit'])})."
        )
    extremes = bundle["extremes"]
    if not extremes.get("empty") and extremes.get("highest_revenue"):
        hr = extremes["highest_revenue"]
        highlights.append(
            f"**Peak Month:** `{hr['period']}` recorded highest monthly revenue at {fmt_currency(hr['revenue'])}."
        )
    if bundle["loss_sub_categories_df"] is not None and not bundle["loss_sub_categories_df"].empty:
        worst_sub = bundle["loss_sub_categories_df"].iloc[0]
        highlights.append(
            f"**Margin Drag:** Sub-category `{worst_sub['sub_category']}` recorded cumulative net loss of {fmt_currency(worst_sub['profit'])}."
        )
    for h in highlights:
        st.markdown(f"- {h}")
