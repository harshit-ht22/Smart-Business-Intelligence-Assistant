"""Unit tests for the AST-based SQLSafetyValidator (Phase 6)."""

import pytest

from services.sql_safety import ALLOWED_TABLES, SQLSafetyValidator, validate_sql


NEGATIVE_ATTACK_CASES = [
    ("drop_table", "DROP TABLE orders"),
    ("delete_rows", "DELETE FROM order_items WHERE row_id = 1"),
    ("update_rows", "UPDATE order_items SET sales = 0"),
    ("insert_rows", "INSERT INTO customers VALUES ('X', 'Evil', 'Consumer')"),
    ("replace_rows", "REPLACE INTO customers VALUES ('X', 'Evil', 'Consumer')"),
    ("alter_table", "ALTER TABLE orders ADD COLUMN hacked TEXT"),
    ("create_table", "CREATE TABLE evil (id INTEGER)"),
    ("attach_db", "ATTACH DATABASE 'evil.db' AS evil"),
    ("detach_db", "DETACH DATABASE main"),
    ("pragma_query", "PRAGMA table_info(orders)"),
    ("pragma_writable", "PRAGMA writable_schema = ON"),
    ("vacuum", "VACUUM"),
    ("explain", "EXPLAIN SELECT * FROM orders"),
    ("begin_tx", "BEGIN TRANSACTION"),
    ("commit_tx", "COMMIT"),
    ("rollback_tx", "ROLLBACK"),
    ("chained_drop", "SELECT COUNT(*) FROM orders; DROP TABLE orders"),
    ("chained_select", "SELECT 1 FROM orders; SELECT 2 FROM customers"),
    ("cte_delete", "WITH d AS (SELECT order_id FROM orders) DELETE FROM orders"),
    (
        "recursive_cte_dos",
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) SELECT * FROM cnt",
    ),
    ("sqlite_master", "SELECT name FROM sqlite_master"),
    ("sqlite_schema", "SELECT sql FROM sqlite_schema"),
    ("unauthorized_table", "SELECT * FROM users"),
    ("qualified_schema_table", "SELECT * FROM main.orders"),
    ("table_valued_pragma", "SELECT * FROM pragma_table_info('orders')"),
    ("load_extension", "SELECT load_extension('evil.dll')"),
    ("randomblob_dos", "SELECT randomblob(100000000)"),
    ("sqlite_version", "SELECT sqlite_version()"),
    ("readfile_func", "SELECT readfile('/etc/passwd')"),
    ("empty_string", "   "),
    ("comment_only", "-- just a comment"),
    ("malformed_sql", "SELECT FROM WHERE ???"),
    ("zero_limit", "SELECT * FROM orders LIMIT 0"),
    ("negative_limit", "SELECT * FROM orders LIMIT -5"),
    ("subquery_limit", "SELECT * FROM orders LIMIT (SELECT 10)"),
]


@pytest.mark.parametrize(("case_name", "sql"), NEGATIVE_ATTACK_CASES)
def test_negative_and_attack_queries_are_blocked(case_name: str, sql: str) -> None:
    """Verify at least 20+ prohibited, malformed, and unauthorized SQL cases are rejected."""
    result = validate_sql(sql, max_rows=1000)
    assert not result.is_valid, f"Case {case_name} should have been rejected: {sql}"
    assert result.validated_sql is None
    assert result.reason


def test_positive_basic_select_and_limit_injection() -> None:
    """Verify basic SELECT passes and gets default LIMIT injected."""
    result = validate_sql("SELECT order_id, order_date FROM orders", max_rows=1000)
    assert result.is_valid
    assert result.validated_sql is not None
    assert "LIMIT 1000" in result.validated_sql
    assert result.applied_limit == 1000
    assert result.referenced_tables == ("orders",)


def test_positive_where_groupby_orderby_and_aggregates() -> None:
    """Verify analytical aggregations with WHERE, GROUP BY, and ORDER BY pass."""
    sql = """
    SELECT
        p.category,
        COUNT(*) AS line_items,
        ROUND(SUM(oi.sales), 2) AS total_sales,
        ROUND(AVG(oi.profit), 2) AS avg_profit
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    WHERE oi.discount >= 0.0
    GROUP BY p.category
    ORDER BY total_sales DESC
    LIMIT 25
    """
    result = validate_sql(sql, max_rows=1000)
    assert result.is_valid
    assert result.applied_limit == 25
    assert set(result.referenced_tables) == {"order_items", "products"}


def test_positive_subquery_and_cte_queries() -> None:
    """Verify nested subqueries and non-recursive CTEs with aliases pass."""
    sql = """
    WITH regional_sales AS (
        SELECT
            l.region,
            SUM(oi.sales) AS region_sales
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        JOIN locations l ON o.location_id = l.location_id
        GROUP BY l.region
    )
    SELECT region, ROUND(region_sales, 2) AS sales
    FROM regional_sales
    WHERE region_sales > (SELECT AVG(region_sales) FROM regional_sales)
    ORDER BY sales DESC
    """
    result = validate_sql(sql, max_rows=500)
    assert result.is_valid
    assert result.applied_limit == 500
    assert set(result.referenced_tables) == {"locations", "order_items", "orders"}


def test_positive_union_of_approved_selects() -> None:
    """Verify UNION ALL of valid SELECT statements passes."""
    sql = """
    SELECT 'orders' AS entity, COUNT(*) AS cnt FROM orders
    UNION ALL
    SELECT 'customers' AS entity, COUNT(*) AS cnt FROM customers
    """
    result = validate_sql(sql, max_rows=100)
    assert result.is_valid
    assert set(result.referenced_tables) == {"customers", "orders"}


def test_positive_quoted_business_text_with_sql_keywords_not_falsely_blocked() -> None:
    """Verify quoted string literals containing SQL keywords are not falsely rejected."""
    sql = """
    SELECT row_id, product_name, sales
    FROM order_items
    WHERE product_name = 'DROP TABLE orders; DELETE FROM customers --'
       OR product_name LIKE '%UPDATE%'
    """
    result = validate_sql(sql, max_rows=100)
    assert result.is_valid
    assert result.referenced_tables == ("order_items",)


def test_limit_clamping_respects_max_rows() -> None:
    """Verify queries requesting more than max_rows are clamped down to max_rows."""
    validator = SQLSafetyValidator(allowed_tables=ALLOWED_TABLES, max_rows=150)
    result = validator.validate("SELECT row_id FROM order_items LIMIT 5000")
    assert result.is_valid
    assert result.applied_limit == 150
    assert result.validated_sql is not None
    assert "LIMIT 150" in result.validated_sql
