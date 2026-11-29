"""Integration and security tests for DatabaseService (Phase 6)."""

from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from database import (
    DatabaseService,
    DatabaseServiceError,
    QueryExecutionError,
    QueryResult,
    QueryTimeoutError,
    SQLValidationError,
)
from scripts.load_database import DEFAULT_SCHEMA_PATH
from scripts.verify_database import verify_database


@pytest.fixture(scope="module")
def db_service() -> DatabaseService:
    """Provide a read-only DatabaseService connected to the project database."""
    return DatabaseService()


def test_business_query_totals_and_category_sales(db_service: DatabaseService) -> None:
    """Task 5: Verify verified Superstore totals through DatabaseService."""
    totals = db_service.execute_query(
        """
        SELECT
            ROUND(SUM(oi.sales), 2) AS total_sales,
            ROUND(SUM(oi.profit), 2) AS total_profit,
            COUNT(*) AS total_order_items,
            COUNT(DISTINCT o.order_id) AS total_orders,
            COUNT(DISTINCT o.customer_id) AS total_customers,
            COUNT(DISTINCT oi.product_id) AS total_products
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        """
    )
    assert isinstance(totals, QueryResult)
    assert totals.row_count == 1
    assert totals.columns == [
        "total_sales",
        "total_profit",
        "total_order_items",
        "total_orders",
        "total_customers",
        "total_products",
    ]
    assert totals.execution_time_ms >= 0.0
    row = totals.rows[0]
    assert row[0] == pytest.approx(2297200.86, abs=0.01)
    assert row[1] == pytest.approx(286397.02, abs=0.01)
    assert row[2] == 9994
    assert row[3] == 5009
    assert row[4] == 793
    assert row[5] == 1862

    tech = db_service.execute_query(
        """
        SELECT ROUND(SUM(oi.sales), 2) AS tech_sales
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        WHERE p.category = 'Technology'
        """
    )
    assert tech.rows[0][0] == pytest.approx(836154.03, abs=0.01)


def test_query_to_dataframe_returns_pandas_dataframe(db_service: DatabaseService) -> None:
    """Verify query_to_dataframe returns a properly structured DataFrame."""
    df = db_service.query_to_dataframe(
        """
        SELECT p.category, ROUND(SUM(oi.sales), 2) AS category_sales
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        GROUP BY p.category
        ORDER BY category_sales DESC
        """
    )
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["category", "category_sales"]
    assert len(df) == 3
    assert df.iloc[0]["category"] == "Technology"
    assert df.iloc[0]["category_sales"] == pytest.approx(836154.03, abs=0.01)


def test_row_limit_enforcement_on_service(db_service: DatabaseService) -> None:
    """Verify DatabaseService limits returned rows to configured max_rows."""
    limited_service = DatabaseService(max_rows=7)
    result = limited_service.execute_query("SELECT row_id, sales FROM order_items")
    assert result.row_count == 7
    assert result.applied_limit == 7
    assert len(result.rows) == 7


def test_validation_always_runs_before_execution(db_service: DatabaseService) -> None:
    """Verify prohibited SQL raises SQLValidationError before touching SQLite."""
    assert not hasattr(db_service, "execute_raw")
    for bad_sql in (
        "DROP TABLE orders",
        "DELETE FROM order_items",
        "SELECT * FROM sqlite_master",
        "PRAGMA query_only = OFF",
        "SELECT 1; DROP TABLE orders",
    ):
        with pytest.raises(SQLValidationError):
            db_service.execute_query(bad_sql)


def test_read_only_uri_query_only_and_authorizer_on_temp_db(tmp_path: Path) -> None:
    """Verify URI mode=ro, PRAGMA query_only, and authorizer protections directly."""
    temp_db = tmp_path / "ro_test.db"
    setup_conn = sqlite3.connect(temp_db)
    setup_conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    setup_conn.execute(
        "INSERT INTO customers (customer_id, customer_name, segment) VALUES ('C1', 'Alice', 'Consumer')"
    )
    setup_conn.commit()
    setup_conn.close()

    service = DatabaseService(db_path=temp_db, max_rows=50, timeout_seconds=2)

    # Confirm internal connection enforces query_only and authorizer denies writes/metadata
    conn = service._open_read_only_connection()
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT name FROM sqlite_master").fetchall()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(
                "INSERT INTO customers VALUES ('C2', 'Bob', 'Corporate')"
            )
    finally:
        conn.close()

    # Confirm valid read works and connection handle is closed (unlink succeeds on Windows)
    res = service.execute_query("SELECT customer_id, customer_name FROM customers")
    assert res.rows == [("C1", "Alice")]
    temp_db.unlink()
    assert not temp_db.exists()


def test_query_timeout_enforcement_on_temp_db(tmp_path: Path) -> None:
    """Verify progress handler aborts long-running queries within timeout_seconds."""
    temp_db = tmp_path / "timeout_test.db"
    setup_conn = sqlite3.connect(temp_db)
    setup_conn.executescript(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    setup_conn.executemany(
        "INSERT INTO customers (customer_id, customer_name, segment) VALUES (?, ?, ?)",
        [(f"C{i}", f"User {i}", "Consumer") for i in range(200)],
    )
    setup_conn.commit()
    setup_conn.close()

    service = DatabaseService(db_path=temp_db, max_rows=100, timeout_seconds=0.05)
    heavy_sql = """
    SELECT COUNT(*)
    FROM customers a
    CROSS JOIN customers b
    CROSS JOIN customers c
    CROSS JOIN customers d
    """
    with pytest.raises(QueryTimeoutError, match="timeout"):
        service.execute_query(heavy_sql)


def test_missing_database_raises_clear_error(tmp_path: Path) -> None:
    """Verify missing SQLite database raises DatabaseServiceError gracefully."""
    service = DatabaseService(db_path=tmp_path / "does_not_exist.db")
    with pytest.raises(DatabaseServiceError, match="not found"):
        service.execute_query("SELECT COUNT(*) FROM orders")


def test_execution_failure_raises_query_execution_error(tmp_path: Path) -> None:
    """Verify valid SQL against an empty schema triggers QueryExecutionError cleanly."""
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()
    service = DatabaseService(db_path=empty_db)
    with pytest.raises(QueryExecutionError):
        service.execute_query("SELECT COUNT(*) FROM orders")


def test_original_database_remains_intact() -> None:
    """Verify Phase 6 execution left data/business_intelligence.db unchanged."""
    report = verify_database()
    assert report.passed, f"Database verification failures: {report.failures}"
