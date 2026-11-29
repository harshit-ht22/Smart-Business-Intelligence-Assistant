"""Read-only SQLite Data Explorer & Validated SQL Sandbox for SmartBI."""

import pandas as pd
import streamlit as st

from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_int
from app.service_registry import get_database_service
from database.db_service import DatabaseServiceError, SQLValidationError

TABLE_CATALOG: dict[str, dict] = {
    "orders": {
        "desc": "Order headers (`order_id` PK) linking calendar dates, shipping modes, customers, and locations.",
        "pk": "order_id",
        "columns": ["order_id", "order_date", "ship_date", "ship_mode", "customer_id", "location_id"],
    },
    "order_items": {
        "desc": "Transaction line items (`row_id` PK) containing sales, quantity, discount, profit, and transaction product name.",
        "pk": "row_id",
        "columns": ["row_id", "order_id", "product_id", "product_name", "sales", "quantity", "discount", "profit"],
    },
    "products": {
        "desc": "Normalized product catalog (`product_id` PK) mapped to Category, Sub-Category, and canonical product name.",
        "pk": "product_id",
        "columns": ["product_id", "category", "sub_category", "product_name"],
    },
    "customers": {
        "desc": "Customer master (`customer_id` PK) with Business Segment (customer names masked by default for PII safety).",
        "pk": "customer_id",
        "columns": ["customer_id", "customer_name", "segment"],
    },
    "locations": {
        "desc": "Geographic master (`location_id` PK) covering Country, City, State, Postal Code (TEXT), and Region.",
        "pk": "location_id",
        "columns": ["location_id", "country", "city", "state", "postal_code", "region"],
    },
}


def render_data_explorer_page() -> None:
    """Render read-only table explorer, paginated preview, CSV download, and validated SQL sandbox."""
    render_page_header(
        title="Data Explorer",
        subtitle="Explore the normalized 5-table SQLite schema using read-only DatabaseService and AST SQLSafetyValidator.",
        badge_text="Read-Only + Validator",
        badge_tone="ok",
    )

    db = get_database_service()
    if not db.db_path.is_file():
        st.error(f"SQLite database missing: {db.db_path}")
        return

    # Fetch real row counts across the 5 approved tables via DatabaseService
    counts: dict[str, int] = {}
    for tbl in TABLE_CATALOG:
        try:
            r = db.execute_query(f"SELECT COUNT(*) AS cnt FROM {tbl}")
            counts[tbl] = int(r.rows[0][0]) if r.rows else 0
        except Exception:
            counts[tbl] = 0

    render_kpi_cards(
        [{"label": f"Table: {t}", "value": fmt_int(c), "sub": f"PK: {TABLE_CATALOG[t]['pk']}"} for t, c in counts.items()],
        columns_per_row=5,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    tabs = st.tabs(["Table Preview & Export", "Validated Read-Only SQL Playground"])

    with tabs[0]:
        c1, c2, c3 = st.columns([2, 1, 1])
        sel_table = c1.selectbox("Select Approved Table", options=list(TABLE_CATALOG.keys()), index=0)
        page_size = c2.selectbox("Rows Per Page", options=[25, 50, 100], index=0)
        total_rows = counts.get(sel_table, 0)
        max_pages = max(1, (total_rows + page_size - 1) // page_size)
        page_num = int(c3.number_input("Page", min_value=1, max_value=max_pages, value=1, step=1))

        info = TABLE_CATALOG[sel_table]
        st.caption(f"**{sel_table}**: {info['desc']} | Columns: `{', '.join(info['columns'])}`")

        # Keyset/rowid pagination within SQLSafetyValidator bounds (no LIMIT+OFFSET needed)
        pk = info["pk"]
        offset = (page_num - 1) * page_size
        # Select bounded slice using subquery or rowid window safely inside allowed LIMIT
        if sel_table == "customers":
            # Explicitly exclude customer_name PII from default preview & CSV export
            sql = (
                "SELECT customer_id, segment FROM customers "
                "WHERE rowid > ? ORDER BY rowid ASC LIMIT ?"
            )
        else:
            cols_sql = ", ".join(info["columns"])
            sql = f"SELECT {cols_sql} FROM {sel_table} WHERE rowid > ? ORDER BY rowid ASC LIMIT ?"

        # SQLSafetyValidator requires integer literal LIMIT, so interpolate validated int literals strictly
        safe_sql = (
            f"SELECT {'customer_id, segment' if sel_table == 'customers' else ', '.join(info['columns'])} "
            f"FROM {sel_table} WHERE rowid > ? ORDER BY rowid ASC LIMIT {int(page_size)}"
        )
        try:
            q_res = db.execute_query(safe_sql, params=[int(offset)])
            df = q_res.to_dataframe()
            st.dataframe(df, width='stretch', hide_index=True)
            st.caption(f"Showing rows ~{offset + 1}..{offset + len(df)} of {total_rows:,} (`SQL_MAX_ROWS={db.max_rows}`).")
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download Page {page_num} CSV ({sel_table})",
                data=csv_bytes,
                file_name=f"superstore_{sel_table}_p{page_num}.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Failed to load table preview: {exc}")

    with tabs[1]:
        st.markdown("Run custom read-only `SELECT` or `WITH ... SELECT` analytical queries (all SQL passes `SQLSafetyValidator`).")
        default_sql = (
            "SELECT p.category, ROUND(SUM(oi.sales), 2) AS total_sales, "
            "ROUND(SUM(oi.profit), 2) AS total_profit "
            "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
            "GROUP BY p.category ORDER BY total_sales DESC LIMIT 10"
        )
        user_sql = st.text_area("Read-Only SQLite Query", value=default_sql, height=130)
        if st.button("Validate & Run SQL", type="primary"):
            try:
                res = db.execute_query(user_sql)
                df_q = res.to_dataframe()
                # Scrub customer_name column if accidentally selected
                if "customer_name" in df_q.columns:
                    df_q = df_q.drop(columns=["customer_name"])
                    st.info("`customer_name` column was masked from preview for PII protection.")
                st.success(f"Validated & executed in {res.execution_time_ms:.2f} ms ({res.row_count} rows, limit={res.applied_limit}).")
                st.dataframe(df_q, width='stretch', hide_index=True)
            except SQLValidationError as exc:
                st.error(f"Blocked by SQLSafetyValidator: {exc}")
            except DatabaseServiceError as exc:
                st.error(f"Database execution error: {exc}")
