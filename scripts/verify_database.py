"""Verify the normalized SQLite database against the raw Superstore CSV (Phase 4)."""

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import sys

import pandas as pd

# Allow running directly via `python scripts/verify_database.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from scripts.inspect_dataset import (  # noqa: E402
    EXPECTED_METRICS,
    find_superstore_csv,
    load_superstore_dataframe,
)

REQUIRED_INDEXES = (
    "idx_orders_order_date",
    "idx_orders_customer_id",
    "idx_orders_location_id",
    "idx_order_items_order_id",
    "idx_order_items_product_id",
    "idx_products_category_sub",
    "idx_locations_region_state",
    "idx_customers_segment",
)


@dataclass(frozen=True)
class VerificationReport:
    """Structured summary of SQLite database verification results."""

    table_counts: dict[str, int]
    total_sales: float
    total_profit: float
    total_quantity: int
    profit_margin_pct: float
    category_sales: dict[str, float]
    joined_row_count: int
    joined_sales: float
    joined_profit: float
    integrity_check: str
    foreign_key_violations: int
    orphan_counts: dict[str, int]
    missing_indexes: list[str]
    csv_mismatches: list[str]
    failures: list[str]

    @property
    def passed(self) -> bool:
        """Return True when zero verification failures were found."""
        return len(self.failures) == 0


def verify_database(
    db_path: Path | None = None,
    csv_path: Path | None = None,
) -> VerificationReport:
    """Run integrity, foreign-key, financial, JOIN, and CSV parity checks."""
    target_db = db_path or settings.database_path
    target_csv = csv_path or find_superstore_csv()

    if not target_db.is_file():
        raise FileNotFoundError(f"SQLite database not found: {target_db}")

    df, _ = load_superstore_dataframe(target_csv)
    expected_locations = int(
        len(df[["Country", "City", "State", "Postal Code", "Region"]].drop_duplicates())
    )
    expected_quantity = int(df["Quantity"].sum())

    conn = sqlite3.connect(f"file:{target_db}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        failures: list[str] = []

        table_names = ("customers", "locations", "products", "orders", "order_items")
        table_counts = {
            name: int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for name in table_names
        }

        expected_counts = {
            "order_items": EXPECTED_METRICS["order_item_rows"],
            "orders": EXPECTED_METRICS["unique_orders"],
            "customers": EXPECTED_METRICS["unique_customers"],
            "products": EXPECTED_METRICS["unique_products"],
            "locations": expected_locations,
        }
        for table, expected in expected_counts.items():
            if table_counts[table] != expected:
                failures.append(
                    f"Table {table} count mismatch: expected {expected}, got {table_counts[table]}"
                )

        totals_row = conn.execute(
            """
            SELECT
                ROUND(SUM(sales), 2),
                ROUND(SUM(profit), 2),
                SUM(quantity)
            FROM order_items
            """
        ).fetchone()
        total_sales = float(totals_row[0] or 0.0)
        total_profit = float(totals_row[1] or 0.0)
        total_quantity = int(totals_row[2] or 0)
        profit_margin_pct = round((total_profit / total_sales) * 100, 2) if total_sales else 0.0

        if abs(total_sales - EXPECTED_METRICS["total_sales"]) > 0.01:
            failures.append(
                f"Total sales mismatch: expected {EXPECTED_METRICS['total_sales']:.2f}, got {total_sales:.2f}"
            )
        if abs(total_profit - EXPECTED_METRICS["total_profit"]) > 0.01:
            failures.append(
                f"Total profit mismatch: expected {EXPECTED_METRICS['total_profit']:.2f}, got {total_profit:.2f}"
            )
        if total_quantity != expected_quantity:
            failures.append(
                f"Total quantity mismatch: expected {expected_quantity}, got {total_quantity}"
            )
        if abs(profit_margin_pct - 12.47) > 0.05:
            failures.append(f"Profit margin unexpected: {profit_margin_pct:.2f}%")

        cat_rows = conn.execute(
            """
            SELECT p.category, ROUND(SUM(oi.sales), 2)
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            GROUP BY p.category
            """
        ).fetchall()
        category_sales = {row[0]: float(row[1]) for row in cat_rows}
        for category, expected_val in EXPECTED_METRICS["category_sales"].items():
            actual_val = category_sales.get(category, 0.0)
            if abs(actual_val - expected_val) > 0.01:
                failures.append(
                    f"Category '{category}' sales mismatch: expected {expected_val:.2f}, got {actual_val:.2f}"
                )

        joined_row = conn.execute(
            """
            SELECT
                COUNT(*),
                ROUND(SUM(oi.sales), 2),
                ROUND(SUM(oi.profit), 2)
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN locations l ON o.location_id = l.location_id
            JOIN products p ON oi.product_id = p.product_id
            """
        ).fetchone()
        joined_row_count = int(joined_row[0] or 0)
        joined_sales = float(joined_row[1] or 0.0)
        joined_profit = float(joined_row[2] or 0.0)

        if joined_row_count != EXPECTED_METRICS["order_item_rows"]:
            failures.append(
                f"5-table JOIN row count mismatch: expected {EXPECTED_METRICS['order_item_rows']}, got {joined_row_count}"
            )
        if abs(joined_sales - total_sales) > 0.01 or abs(joined_profit - total_profit) > 0.01:
            failures.append("5-table JOIN altered financial totals (record multiplication).")

        integrity_rows = conn.execute("PRAGMA integrity_check;").fetchall()
        integrity_check = ", ".join(row[0] for row in integrity_rows)
        if integrity_check != "ok":
            failures.append(f"PRAGMA integrity_check failed: {integrity_check}")

        fk_violations = len(conn.execute("PRAGMA foreign_key_check;").fetchall())
        if fk_violations > 0:
            failures.append(f"PRAGMA foreign_key_check found {fk_violations} violation(s).")

        orphan_queries = {
            "orders_without_customer": (
                "SELECT COUNT(*) FROM orders o LEFT JOIN customers c "
                "ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL"
            ),
            "orders_without_location": (
                "SELECT COUNT(*) FROM orders o LEFT JOIN locations l "
                "ON o.location_id = l.location_id WHERE l.location_id IS NULL"
            ),
            "items_without_order": (
                "SELECT COUNT(*) FROM order_items oi LEFT JOIN orders o "
                "ON oi.order_id = o.order_id WHERE o.order_id IS NULL"
            ),
            "items_without_product": (
                "SELECT COUNT(*) FROM order_items oi LEFT JOIN products p "
                "ON oi.product_id = p.product_id WHERE p.product_id IS NULL"
            ),
        }
        orphan_counts = {
            name: int(conn.execute(sql).fetchone()[0]) for name, sql in orphan_queries.items()
        }
        for orphan_name, count in orphan_counts.items():
            if count > 0:
                failures.append(f"Found {count} orphan records in {orphan_name}.")

        existing_indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        missing_indexes = [idx for idx in REQUIRED_INDEXES if idx not in existing_indexes]
        if missing_indexes:
            failures.append(f"Missing required indexes: {missing_indexes}")

        # Row-by-row parity check against the raw CSV
        db_tx_df = pd.read_sql_query(
            """
            SELECT
                oi.row_id,
                oi.order_id,
                o.order_date,
                o.ship_date,
                o.ship_mode,
                o.customer_id,
                c.customer_name,
                c.segment,
                l.country,
                l.city,
                l.state,
                l.postal_code,
                l.region,
                oi.product_id,
                p.category,
                p.sub_category,
                oi.product_name,
                oi.sales,
                oi.quantity,
                oi.discount,
                oi.profit
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN locations l ON o.location_id = l.location_id
            JOIN products p ON oi.product_id = p.product_id
            ORDER BY oi.row_id
            """,
            conn,
        )

        csv_norm = df.sort_values("Row ID").reset_index(drop=True)
        csv_order_iso = pd.to_datetime(csv_norm["Order Date"], format="%m/%d/%Y").dt.strftime(
            "%Y-%m-%d"
        )
        csv_ship_iso = pd.to_datetime(csv_norm["Ship Date"], format="%m/%d/%Y").dt.strftime(
            "%Y-%m-%d"
        )

        csv_mismatches: list[str] = []
        if len(db_tx_df) != len(csv_norm):
            csv_mismatches.append(f"Row count mismatch vs CSV: {len(db_tx_df)} vs {len(csv_norm)}")
        else:
            checks = [
                ("row_id", db_tx_df["row_id"].equals(csv_norm["Row ID"])),
                ("order_id", db_tx_df["order_id"].equals(csv_norm["Order ID"])),
                ("order_date", db_tx_df["order_date"].equals(csv_order_iso)),
                ("ship_date", db_tx_df["ship_date"].equals(csv_ship_iso)),
                ("ship_mode", db_tx_df["ship_mode"].equals(csv_norm["Ship Mode"])),
                ("customer_id", db_tx_df["customer_id"].equals(csv_norm["Customer ID"])),
                ("customer_name", db_tx_df["customer_name"].equals(csv_norm["Customer Name"])),
                ("segment", db_tx_df["segment"].equals(csv_norm["Segment"])),
                ("country", db_tx_df["country"].equals(csv_norm["Country"])),
                ("city", db_tx_df["city"].equals(csv_norm["City"])),
                ("state", db_tx_df["state"].equals(csv_norm["State"])),
                ("postal_code", db_tx_df["postal_code"].equals(csv_norm["Postal Code"])),
                ("region", db_tx_df["region"].equals(csv_norm["Region"])),
                ("product_id", db_tx_df["product_id"].equals(csv_norm["Product ID"])),
                ("category", db_tx_df["category"].equals(csv_norm["Category"])),
                ("sub_category", db_tx_df["sub_category"].equals(csv_norm["Sub-Category"])),
                ("product_name", db_tx_df["product_name"].equals(csv_norm["Product Name"])),
                ("quantity", db_tx_df["quantity"].equals(csv_norm["Quantity"])),
            ]
            for col_label, matched in checks:
                if not matched:
                    csv_mismatches.append(f"Column parity mismatch for {col_label}")

            for db_col, csv_col in (("sales", "Sales"), ("discount", "Discount"), ("profit", "Profit")):
                max_diff = float((db_tx_df[db_col] - csv_norm[csv_col]).abs().max())
                if max_diff > 1e-6:
                    csv_mismatches.append(f"Numeric parity mismatch for {db_col}: max_diff={max_diff}")

        failures.extend(csv_mismatches)

        return VerificationReport(
            table_counts=table_counts,
            total_sales=total_sales,
            total_profit=total_profit,
            total_quantity=total_quantity,
            profit_margin_pct=profit_margin_pct,
            category_sales=category_sales,
            joined_row_count=joined_row_count,
            joined_sales=joined_sales,
            joined_profit=joined_profit,
            integrity_check=integrity_check,
            foreign_key_violations=fk_violations,
            orphan_counts=orphan_counts,
            missing_indexes=missing_indexes,
            csv_mismatches=csv_mismatches,
            failures=failures,
        )
    finally:
        conn.close()


def main() -> int:
    """CLI entry point for verifying the SQLite database."""
    report = verify_database()

    print("=== TABLE COUNTS ===")
    for table, count in report.table_counts.items():
        print(f"  {table:<12}: {count:,}")

    print("\n=== FINANCIAL METRICS (SQL) ===")
    print(f"  Total Sales    : ${report.total_sales:,.2f}")
    print(f"  Total Profit   : ${report.total_profit:,.2f}")
    print(f"  Total Quantity : {report.total_quantity:,}")
    print(f"  Profit Margin  : {report.profit_margin_pct:.2f}%")
    for category, sales in sorted(report.category_sales.items()):
        print(f"  Category {category:<16}: ${sales:,.2f}")

    print("\n=== INTEGRITY, JOIN & PARITY CHECKS ===")
    print(f"  PRAGMA integrity_check   : {report.integrity_check}")
    print(f"  PRAGMA foreign_key_check : {report.foreign_key_violations} violations")
    print(
        f"  5-table JOIN             : {report.joined_row_count:,} rows, "
        f"Sales=${report.joined_sales:,.2f}, Profit=${report.joined_profit:,.2f}"
    )
    print(f"  Orphan record counts     : {report.orphan_counts}")
    print(f"  Missing indexes          : {report.missing_indexes}")
    print(f"  CSV parity mismatches    : {report.csv_mismatches}")

    if not report.passed:
        print("\nDATABASE VERIFICATION FAILED:")
        for err in report.failures:
            print(f"  - {err}")
        return 1

    print("\nALL DATABASE VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
