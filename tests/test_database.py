"""Pytest suite for Phase 4 SQLite schema, data integrity, and loader safety."""

from pathlib import Path
import sqlite3

import pytest

from config.settings import settings
from scripts.inspect_dataset import (
    EXPECTED_METRICS,
    find_superstore_csv,
    load_superstore_dataframe,
)
from scripts.load_database import DEFAULT_SCHEMA_PATH, load_database
from scripts.verify_database import REQUIRED_INDEXES, verify_database


@pytest.fixture(scope="module")
def ro_conn() -> sqlite3.Connection:
    """Open the project SQLite database in read-only mode for verification tests."""
    db_path = settings.database_path
    assert db_path.is_file(), f"Expected database at {db_path}; run scripts/load_database.py."
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA foreign_keys = ON;")
    yield conn
    conn.close()


def test_required_tables_columns_and_indexes_exist(ro_conn: sqlite3.Connection) -> None:
    """Verify all 5 tables, their expected columns, and analytical indexes exist."""
    expected_columns = {
        "customers": {"customer_id", "customer_name", "segment"},
        "locations": {"location_id", "country", "city", "state", "postal_code", "region"},
        "products": {"product_id", "category", "sub_category", "product_name"},
        "orders": {
            "order_id",
            "order_date",
            "ship_date",
            "ship_mode",
            "customer_id",
            "location_id",
        },
        "order_items": {
            "row_id",
            "order_id",
            "product_id",
            "product_name",
            "sales",
            "quantity",
            "discount",
            "profit",
        },
    }

    tables = {
        row[0]
        for row in ro_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    assert tables == set(expected_columns.keys())

    for table, cols in expected_columns.items():
        actual_cols = {
            row[1] for row in ro_conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        assert actual_cols == cols

    indexes = {
        row[0]
        for row in ro_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    for idx in REQUIRED_INDEXES:
        assert idx in indexes


def test_database_integrity_and_foreign_keys(ro_conn: sqlite3.Connection) -> None:
    """Verify SQLite integrity_check is ok and zero foreign key violations exist."""
    integrity = ro_conn.execute("PRAGMA integrity_check;").fetchall()
    assert integrity == [("ok",)]
    assert ro_conn.execute("PRAGMA foreign_key_check;").fetchall() == []


def test_foreign_key_enforcement_blocks_invalid_references(tmp_path: Path) -> None:
    """Verify PRAGMA foreign_keys = ON rejects orphan inserts in a temporary DB."""
    temp_db = tmp_path / "fk_test.db"
    conn = sqlite3.connect(temp_db)
    try:
        conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute("PRAGMA foreign_keys = ON;")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO orders (
                    order_id, order_date, ship_date, ship_mode, customer_id, location_id
                ) VALUES ('ORD-BAD', '2016-01-01', '2016-01-02', 'Standard Class', 'NO-CUST', 999)
                """
            )
    finally:
        conn.close()


def test_entity_counts_and_primary_key_uniqueness(ro_conn: sqlite3.Connection) -> None:
    """Verify expected row counts and distinct PK counts across all 5 tables."""
    counts = {
        table: int(ro_conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in ("customers", "locations", "products", "orders", "order_items")
    }
    assert counts["order_items"] == EXPECTED_METRICS["order_item_rows"]
    assert counts["orders"] == EXPECTED_METRICS["unique_orders"]
    assert counts["customers"] == EXPECTED_METRICS["unique_customers"]
    assert counts["products"] == EXPECTED_METRICS["unique_products"]
    assert counts["locations"] == 632

    assert (
        ro_conn.execute("SELECT COUNT(DISTINCT row_id) FROM order_items").fetchone()[0]
        == 9994
    )


def test_financial_totals_and_category_sales(ro_conn: sqlite3.Connection) -> None:
    """Verify SQL financial totals and category breakdown match AGENTS.md."""
    sales, profit, qty = ro_conn.execute(
        "SELECT ROUND(SUM(sales), 2), ROUND(SUM(profit), 2), SUM(quantity) FROM order_items"
    ).fetchone()
    assert sales == pytest.approx(EXPECTED_METRICS["total_sales"], abs=0.01)
    assert profit == pytest.approx(EXPECTED_METRICS["total_profit"], abs=0.01)
    assert qty == 37873

    cat_rows = ro_conn.execute(
        """
        SELECT p.category, ROUND(SUM(oi.sales), 2)
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        GROUP BY p.category
        """
    ).fetchall()
    cat_sales = dict(cat_rows)
    for category, expected in EXPECTED_METRICS["category_sales"].items():
        assert cat_sales[category] == pytest.approx(expected, abs=0.01)


def test_five_table_join_does_not_multiply_records(ro_conn: sqlite3.Connection) -> None:
    """Verify joining all 5 tables preserves exact line-item count and totals."""
    row_count, joined_sales, joined_profit = ro_conn.execute(
        """
        SELECT COUNT(*), ROUND(SUM(oi.sales), 2), ROUND(SUM(oi.profit), 2)
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN locations l ON o.location_id = l.location_id
        JOIN products p ON oi.product_id = p.product_id
        """
    ).fetchone()
    assert row_count == 9994
    assert joined_sales == pytest.approx(EXPECTED_METRICS["total_sales"], abs=0.01)
    assert joined_profit == pytest.approx(EXPECTED_METRICS["total_profit"], abs=0.01)


def test_transaction_preservation_postal_codes_duplicates_and_product_names(
    ro_conn: sqlite3.Connection,
) -> None:
    """Verify leading-zero postal codes, duplicate rows, and multi-name products."""
    leading_zero_count = ro_conn.execute(
        "SELECT COUNT(*) FROM locations WHERE postal_code = '05408'"
    ).fetchone()[0]
    assert leading_zero_count == 1

    # Duplicate transaction excluding Row ID (Row IDs 3406 and 3407) both preserved
    dup_pair = ro_conn.execute(
        "SELECT row_id, order_id, product_id FROM order_items WHERE row_id IN (3406, 3407) ORDER BY row_id"
    ).fetchall()
    assert dup_pair == [
        (3406, "US-2014-150119", "FUR-CH-10002965"),
        (3407, "US-2014-150119", "FUR-CH-10002965"),
    ]

    # Conflicting Product IDs preserve all original transaction-level names
    df, _ = load_superstore_dataframe(find_superstore_csv())
    csv_distinct_names = int(
        df.loc[df["Product ID"] == "FUR-BO-10002213", "Product Name"].nunique()
    )
    db_distinct_names = int(
        ro_conn.execute(
            "SELECT COUNT(DISTINCT product_name) FROM order_items WHERE product_id = 'FUR-BO-10002213'"
        ).fetchone()[0]
    )
    assert csv_distinct_names == 2
    assert db_distinct_names == 2


def test_verify_database_full_report_passes() -> None:
    """Verify scripts/verify_database.py passes all checks on the live database."""
    report = verify_database()
    assert report.passed, f"Verification failures: {report.failures}"
    assert report.csv_mismatches == []


def test_repeatable_loading_and_no_silent_overwrite(tmp_path: Path) -> None:
    """Verify repeated loading causes zero duplicates and foreign files aren't overwritten."""
    temp_db = tmp_path / "repeatable.db"
    first_counts = load_database(db_path=temp_db)
    second_counts = load_database(db_path=temp_db)
    assert first_counts == second_counts
    assert second_counts == {
        "customers": 793,
        "locations": 632,
        "products": 1862,
        "orders": 5009,
        "order_items": 9994,
    }

    foreign_db = tmp_path / "existing_other.db"
    conn = sqlite3.connect(foreign_db)
    conn.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY);")
    conn.commit()
    conn.close()

    with pytest.raises(FileExistsError, match="Refusing to silently overwrite"):
        load_database(db_path=foreign_db)


def test_load_database_rolls_back_on_failure(tmp_path: Path) -> None:
    """Verify a mid-load failure rolls back prior inserts cleanly."""
    temp_db = tmp_path / "rollback.db"
    # Pre-create valid empty schema so the DB file exists after rollback for inspection
    conn = sqlite3.connect(temp_db)
    conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.close()

    bad_records = {
        "customers": [("CUST-1", "Test User", "Consumer")],
        "locations": [("United States", "Austin", "Texas", "78701", "Central")],
        "products": [("PROD-1", "Technology", "Phones", "Test Phone")],
        # Invalid customer_id triggers IntegrityError -> must roll back customers/locations/products
        "orders_raw": [
            (
                "ORD-1",
                "2016-01-01",
                "2016-01-02",
                "Standard Class",
                "MISSING-CUSTOMER",
                ("United States", "Austin", "Texas", "78701", "Central"),
            )
        ],
        "order_items": [],
    }

    with pytest.raises(sqlite3.IntegrityError):
        load_database(db_path=temp_db, records_override=bad_records)

    verify_conn = sqlite3.connect(temp_db)
    try:
        assert verify_conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0
        assert verify_conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0] == 0
        assert verify_conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0
    finally:
        verify_conn.close()
