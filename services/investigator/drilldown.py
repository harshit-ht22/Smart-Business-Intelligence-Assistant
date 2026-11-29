"""Parameterized, non-truncating read-only SQL drill-down engine (Phase 13)."""

from typing import Any

import pandas as pd

from database.db_service import DatabaseService, QueryResult
from services.analytics.filters import STANDARD_JOIN_FROM, AnalyticsFilters, build_where_clause

_DISCOUNT_BAND_CASE = """
CASE
    WHEN oi.discount = 0 THEN 'No Discount (0%)'
    WHEN oi.discount <= 0.20 THEN 'Low (0%-20%]'
    WHEN oi.discount <= 0.40 THEN 'Moderate (20%-40%]'
    ELSE 'Deep (>40%)'
END
""".strip()


class DrillDownService:
    """Executes validated, parameterized multi-dimension SQL queries via DatabaseService."""

    def __init__(self, db_service: DatabaseService | None = None) -> None:
        self.db = db_service or DatabaseService()

    def _run_sql(
        self,
        tag: str,
        sql: str,
        params: list[Any],
        executed_refs: list[dict[str, Any]],
        max_queries: int | None = None,
    ) -> QueryResult:
        """Enforce query budget, run via read-only DatabaseService, and record SQL reference."""
        if max_queries is not None and len(executed_refs) >= max_queries:
            raise RuntimeError(
                f"Investigation query budget exceeded (max_queries={max_queries})."
            )
        result = self.db.execute_query(sql, params=params)
        executed_refs.append(
            {
                "query_tag": tag,
                "row_count": result.row_count,
                "execution_time_ms": round(result.execution_time_ms, 3),
                "applied_limit": result.applied_limit,
                "validated_sql": result.validated_sql,
            }
        )
        return result

    @staticmethod
    def _build_scoped_where(
        filters: AnalyticsFilters,
        sqlite_dow: int | None = None,
    ) -> tuple[str, list[Any]]:
        """Build WHERE clause plus optional weekday restriction (SQLite %w: 0=Sun..6=Sat)."""
        where_sql, params = build_where_clause(filters)
        if sqlite_dow is not None:
            where_sql = f"{where_sql} AND CAST(strftime('%w', o.order_date) AS INTEGER) = ?"
            params.append(int(sqlite_dow))
        return where_sql, params

    def fetch_period_totals(
        self,
        filters: AnalyticsFilters,
        executed_refs: list[dict[str, Any]],
        tag: str,
        sqlite_dow: int | None = None,
        max_queries: int | None = None,
    ) -> dict[str, float]:
        """Compute verified scalar KPIs and order volume for a filtered period."""
        where_sql, params = self._build_scoped_where(filters, sqlite_dow=sqlite_dow)
        sql = f"""
        SELECT
            COALESCE(SUM(oi.sales), 0.0) AS sales,
            COALESCE(SUM(oi.profit), 0.0) AS profit,
            COALESCE(SUM(oi.quantity), 0) AS quantity,
            COUNT(DISTINCT o.order_id) AS unique_orders,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            COUNT(DISTINCT o.order_date) AS active_days,
            COUNT(oi.row_id) AS line_items,
            COALESCE(AVG(oi.discount), 0.0) AS avg_discount,
            SUM(CASE WHEN oi.profit < 0 THEN 1 ELSE 0 END) AS loss_line_items
        {STANDARD_JOIN_FROM}
        {where_sql}
        """.strip()
        res = self._run_sql(tag, sql, params, executed_refs, max_queries=max_queries)
        if not res.rows:
            return {
                "sales": 0.0,
                "profit": 0.0,
                "quantity": 0.0,
                "unique_orders": 0.0,
                "unique_customers": 0.0,
                "active_days": 0.0,
                "line_items": 0.0,
                "avg_discount": 0.0,
                "loss_line_items": 0.0,
                "profit_margin_pct": 0.0,
                "average_order_value": 0.0,
            }
        r = res.rows[0]
        sales = float(r[0] or 0.0)
        profit = float(r[1] or 0.0)
        quantity = float(r[2] or 0.0)
        orders = float(r[3] or 0.0)
        return {
            "sales": sales,
            "profit": profit,
            "quantity": quantity,
            "unique_orders": orders,
            "unique_customers": float(r[4] or 0.0),
            "active_days": float(r[5] or 0.0),
            "line_items": float(r[6] or 0.0),
            "avg_discount": float(r[7] or 0.0),
            "loss_line_items": float(r[8] or 0.0),
            "profit_margin_pct": (profit / sales * 100.0) if abs(sales) > 1e-9 else 0.0,
            "average_order_value": (sales / orders) if orders > 0 else 0.0,
        }

    def fetch_dimension_breakdown(
        self,
        dimension: str,
        filters: AnalyticsFilters,
        executed_refs: list[dict[str, Any]],
        tag: str,
        sqlite_dow: int | None = None,
        max_queries: int | None = None,
    ) -> tuple[pd.DataFrame, bool]:
        """Query exact aggregated group metrics along one dimension without silent truncation.

        Returns `(df, truncated_flag)` where `product` automatically partitions by sub_category
        if a single query hits `SQL_MAX_ROWS`.
        """
        dim_specs: dict[str, tuple[str, str, str]] = {
            "category": ("p.category", "p.category", "p.category"),
            "sub_category": ("p.sub_category", "p.sub_category", "p.sub_category"),
            "region": ("l.region", "l.region", "l.region"),
            "state": ("l.state", "l.state", "l.state"),
            "segment": ("c.segment", "c.segment", "c.segment"),
            "discount_band": (_DISCOUNT_BAND_CASE, _DISCOUNT_BAND_CASE, _DISCOUNT_BAND_CASE),
            "product": ("p.product_id", "p.product_name", "p.product_id, p.product_name"),
            "product_line_item": ("p.product_id", "oi.product_name", "p.product_id, oi.product_name"),
        }
        if dimension not in dim_specs:
            raise ValueError(f"Unsupported drill-down dimension: {dimension!r}.")

        id_expr, label_expr, group_by_expr = dim_specs[dimension]
        where_sql, params = self._build_scoped_where(filters, sqlite_dow=sqlite_dow)

        is_keyset_dim = dimension in ("product", "product_line_item")
        order_by_expr = (
            "p.product_id ASC, oi.product_name ASC"
            if dimension == "product_line_item"
            else ("p.product_id ASC" if dimension == "product" else "sales DESC, group_id ASC")
        )

        def _build_query(cursor_condition: str = "") -> str:
            if cursor_condition:
                scoped_where = (
                    f"{where_sql} AND {cursor_condition}" if where_sql else f"WHERE {cursor_condition}"
                )
            else:
                scoped_where = where_sql
            return f"""
            SELECT
                {id_expr} AS group_id,
                {label_expr} AS group_label,
                COALESCE(SUM(oi.sales), 0.0) AS sales,
                COALESCE(SUM(oi.profit), 0.0) AS profit,
                COALESCE(SUM(oi.quantity), 0) AS quantity,
                COUNT(DISTINCT o.order_id) AS unique_orders,
                COUNT(oi.row_id) AS line_items,
                COALESCE(AVG(oi.discount), 0.0) AS avg_discount,
                SUM(CASE WHEN oi.profit < 0 THEN 1 ELSE 0 END) AS loss_line_items
            {STANDARD_JOIN_FROM}
            {scoped_where}
            GROUP BY {group_by_expr}
            ORDER BY {order_by_expr}
            """.strip()

        res = self._run_sql(tag, _build_query(), params, executed_refs, max_queries=max_queries)
        parts: list[pd.DataFrame] = [res.to_dataframe()]
        truncated = res.row_count >= res.applied_limit

        # Keyset pagination guarantees zero silent row truncation for high-cardinality SKUs (> max_rows)
        if truncated and is_keyset_dim:
            page_idx = 1
            while res.row_count >= res.applied_limit and res.rows:
                last_row = res.rows[-1]
                last_id = str(last_row[0])
                last_label = str(last_row[1])
                if dimension == "product_line_item":
                    cursor_sql = "(p.product_id > ? OR (p.product_id = ? AND oi.product_name > ?))"
                    page_params = [*params, last_id, last_id, last_label]
                else:
                    cursor_sql = "p.product_id > ?"
                    page_params = [*params, last_id]
                page_idx += 1
                res = self._run_sql(
                    f"{tag}_p{page_idx}",
                    _build_query(cursor_sql),
                    page_params,
                    executed_refs,
                    max_queries=max_queries,
                )
                if not res.rows:
                    break
                parts.append(res.to_dataframe())
            truncated = False

        df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]

        if not df.empty:
            for col in ("sales", "profit", "quantity", "unique_orders", "line_items", "avg_discount", "loss_line_items"):
                df[col] = df[col].astype(float)
            df = df.sort_values(by=["sales", "group_id"], ascending=[False, True]).reset_index(drop=True)
            df["profit_margin_pct"] = df.apply(
                lambda row: (row["profit"] / row["sales"] * 100.0) if abs(row["sales"]) > 1e-9 else 0.0,
                axis=1,
            )
            df["average_order_value"] = df.apply(
                lambda row: (row["sales"] / row["unique_orders"]) if row["unique_orders"] > 0 else 0.0,
                axis=1,
            )
        return df, truncated
