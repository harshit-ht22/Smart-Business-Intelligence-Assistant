"""Business Analytics multi-tab workspace backed by AnalyticsService."""

import streamlit as st

from app.charts import (
    build_discount_scatter_chart,
    build_dual_trend_chart,
    build_grouped_bar_chart,
    build_horizontal_bar_chart,
)
from app.components.filters import render_active_filters_banner
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_int, fmt_pct
from app.service_registry import build_analytics_filters, get_analytics_service


def render_analytics_page() -> None:
    """Render 5 structured analytics tabs with sorting, top-N controls, and zero customer PII leaks."""
    render_page_header(
        title="Business Analytics",
        subtitle="Multi-dimensional performance exploration across trends, products, geography, segments, and discount tiers.",
        badge_text="Deterministic Engine",
        badge_tone="ok",
    )
    render_active_filters_banner()

    if st.session_state["filter_start_date"] > st.session_state["filter_end_date"]:
        st.warning("Fix date range in the sidebar filters first.")
        return

    analytics = get_analytics_service()
    filters = build_analytics_filters(
        start_date=st.session_state["filter_start_date"],
        end_date=st.session_state["filter_end_date"],
        category=st.session_state["filter_category"],
        sub_category=st.session_state["filter_sub_category"],
        region=st.session_state["filter_region"],
        state=st.session_state["filter_state"],
        segment=st.session_state["filter_segment"],
    )

    top_n = st.slider("Top / Bottom Ranking Size (N)", min_value=5, max_value=25, value=10, step=5)

    tabs = st.tabs(
        [
            "Sales Performance",
            "Product Analysis",
            "Regional Analysis",
            "Customer Analysis",
            "Profitability & Discounts",
        ]
    )

    with tabs[0]:
        trends = analytics.get_sales_trends(filters=filters)
        gran = st.radio("Trend Granularity", ["Monthly", "Quarterly", "Yearly"], horizontal=True)
        key_map = {"Monthly": ("monthly", "year_month"), "Quarterly": ("quarterly", "year_quarter"), "Yearly": ("yearly", "year")}
        t_key, x_col = key_map[gran]
        df = trends[t_key].data
        if df.empty:
            st.warning("No trend observations match current filters.")
        else:
            st.plotly_chart(build_dual_trend_chart(df, x_col=x_col, title=f"{gran} Revenue & Profit Trend"), width='stretch')
            ext = trends["extremes"]
            if not ext.get("empty"):
                render_kpi_cards(
                    [
                        {"label": "Peak Revenue Month", "value": ext["highest_revenue"]["period"], "sub": fmt_currency(ext["highest_revenue"]["revenue"])},
                        {"label": "Lowest Revenue Month", "value": ext["lowest_revenue"]["period"], "sub": fmt_currency(ext["lowest_revenue"]["revenue"])},
                        {"label": "Peak Profit Month", "value": ext["highest_profit"]["period"], "sub": fmt_currency(ext["highest_profit"]["profit"])},
                    ],
                    columns_per_row=3,
                )
            st.dataframe(df, width='stretch', hide_index=True)

    with tabs[1]:
        cats = analytics.get_category_performance(filters=filters)
        prods = analytics.get_product_performance(limit=top_n, filters=filters)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                build_grouped_bar_chart(
                    cats["categories"].data,
                    x_col="category",
                    y_cols=[("revenue", "Revenue"), ("profit", "Profit")],
                    title="Category Revenue vs Profit (USD)",
                ),
                width='stretch',
            )
        with c2:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    cats["sub_categories"].data.sort_values("profit", ascending=False),
                    y_col="sub_category",
                    x_col="profit",
                    title="Sub-Category Profit Ranking (USD)",
                ),
                width='stretch',
            )
        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    prods["top_by_profit"].data,
                    y_col="product_name",
                    x_col="profit",
                    title=f"Top {top_n} Products by Profit (USD)",
                ),
                width='stretch',
            )
        with p2:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    prods["bottom_by_profit"].data,
                    y_col="product_name",
                    x_col="profit",
                    title=f"Bottom {top_n} Products by Profit (USD)",
                ),
                width='stretch',
            )
        with st.expander("Loss-Making Products & Margin Table", expanded=False):
            st.dataframe(prods["loss_making"].data.head(top_n * 2), width='stretch', hide_index=True)

    with tabs[2]:
        regs = analytics.get_regional_performance(limit=top_n, filters=filters)
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(
                build_grouped_bar_chart(
                    regs["regions"].data,
                    x_col="region",
                    y_cols=[("revenue", "Revenue"), ("profit", "Profit")],
                    title="Regional Revenue & Profit Comparison",
                ),
                width='stretch',
            )
        with r2:
            st.plotly_chart(
                build_horizontal_bar_chart(
                    regs["states"].data.sort_values("profit", ascending=False).head(top_n),
                    y_col="state",
                    x_col="profit",
                    title=f"Top {top_n} States by Profit (USD)",
                ),
                width='stretch',
            )
        st.markdown("**City-Level Performance (Disambiguated by State & Region)**")
        st.dataframe(regs["cities"].data, width='stretch', hide_index=True)

    with tabs[3]:
        cust = analytics.get_customer_performance(limit=top_n, filters=filters)
        ret = cust["retention"]
        if not ret.get("empty"):
            render_kpi_cards(
                [
                    {"label": "Distinct Customers", "value": fmt_int(ret["unique_customers"])},
                    {"label": "Repeat Customers (2+ Orders)", "value": fmt_int(ret["repeat_customers"]), "sub": fmt_pct(ret["repeat_customer_pct"])},
                    {"label": "Avg Revenue / Customer", "value": fmt_currency(ret["avg_revenue_per_customer"]), "sub": f"Avg orders: {ret['avg_orders_per_customer']:.2f}"},
                ],
                columns_per_row=3,
            )
        st.plotly_chart(
            build_grouped_bar_chart(
                cust["segments"].data,
                x_col="segment",
                y_cols=[("revenue", "Revenue"), ("profit", "Profit")],
                title="Customer Segment Revenue & Profit (USD)",
            ),
            width='stretch',
        )
        st.info("Individual customer names are omitted from default analytics views to avoid unnecessary PII exposure.")

    with tabs[4]:
        prof = analytics.get_profitability_analysis(filters=filters)
        cats = analytics.get_category_performance(filters=filters)
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                build_grouped_bar_chart(
                    prof["discount_tiers"].data,
                    x_col="discount_tier",
                    y_cols=[("revenue", "Revenue"), ("profit", "Profit")],
                    title="Revenue & Profit by Discount Band (USD)",
                ),
                width='stretch',
            )
        with d2:
            st.plotly_chart(
                build_discount_scatter_chart(cats["sub_categories"].data),
                width='stretch',
            )
        st.warning("Methodology Note: Discount-tier profitability summarizes historical descriptive associations only and does NOT prove causal price elasticity.")
        st.dataframe(prof["discount_tiers"].data, width='stretch', hide_index=True)
