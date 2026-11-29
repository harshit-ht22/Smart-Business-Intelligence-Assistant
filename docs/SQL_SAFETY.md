# SQL Safety Layer & Read-Only Database Service (Phase 6)

## 1. Purpose

The SQL safety layer sits between future LLM-generated SQL (Phase 7) / automated drill-downs (Phase 13) and the SQLite database (`data/business_intelligence.db`). Its goal is to ensure that externally supplied queries can only perform bounded, read-only analytical reads on approved business tables.

> **Important Security Framing:** This architecture provides **defense-in-depth for an academic prototype**. It is not presented as a completely unbreakable production security boundary.

---

## 2. Validator Architecture (`services/sql_safety/validator.py`)

Instead of relying solely on brittle regular expressions or keyword substring matching, `SQLSafetyValidator` parses incoming SQL into a full **SQLite-dialect Abstract Syntax Tree (AST)** using `sqlglot` (`sqlglot.parse(sql, read="sqlite")`).

Validation pipeline:
1. **Input check:** Reject non-string, empty, or whitespace-only queries.
2. **AST parsing:** Parse using `sqlglot` with `read="sqlite"` (fail closed on `ParseError`).
3. **Single-statement check:** Require `len(expressions) == 1` (blocks chained `; DROP ...` or `; SELECT ...` attacks).
4. **Root statement check:** Allow only `Select` or set operations (`Union`, `Intersect`, `Except`) composed strictly of `Select` branches (supports `WITH ... SELECT`).
5. **Full AST walk:**
   - Reject any forbidden AST node anywhere in the tree (`Drop`, `Delete`, `Update`, `Insert`, `Replace`, `Alter`, `Create`, `Attach`, `Detach`, `Pragma`, `Command`, `Transaction`, `Commit`, `Rollback`, `Set`, `Into`).
   - Reject `WITH RECURSIVE` CTEs to prevent infinite-loop denial-of-service.
   - Allow legitimate non-recursive CTE aliases defined in `WITH`, while enforcing that every real `Table` reference is unqualified (`db`/`catalog` empty), is an `Identifier` (no table-valued functions like `pragma_table_info`), and belongs to the approved business tables.
   - Restrict `Anonymous` function nodes to an explicit safe analytical allowlist (`strftime`, `substr`, `ifnull`, `nullif`, `iif`, `abs`, etc.), blocking `load_extension`, `randomblob`, `zeroblob`, `sqlite_version`, `readfile`, `writefile`, etc.
   - Preserve quoted string literals (e.g., `WHERE product_name = 'DROP TABLE ...'`) without false positives.
6. **Row-limit enforcement:** Inject `LIMIT {SQL_MAX_ROWS}` if absent, clamp `LIMIT > SQL_MAX_ROWS`, and reject `LIMIT <= 0` or non-integer limits.
7. **Structured output:** Return `ValidationResult(is_valid, validated_sql, reason, referenced_tables, applied_limit)`.

**Dependency decision:** Added `sqlglot>=25.0.0` (pure Python SQL parser with native SQLite dialect support) to `requirements.txt`.

---

## 3. Approved SQL Operations & Tables

- **Approved Operations:** Single `SELECT`, `WITH ... SELECT` (non-recursive CTEs), `JOIN`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, subqueries, `UNION` / `INTERSECT` / `EXCEPT` of approved `SELECT`s, and standard analytical functions.
- **Prohibited Categories:** DDL (`CREATE`, `ALTER`, `DROP`), DML (`INSERT`, `UPDATE`, `DELETE`, `REPLACE`), database control (`ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `EXPLAIN`), transaction control (`BEGIN`, `COMMIT`, `ROLLBACK`), `WITH RECURSIVE`, chained multi-statements, metadata tables (`sqlite_master`, `sqlite_schema`), schema-qualified tables, table-valued pragmas, and unsafe functions.
- **Approved Tables:** `customers`, `products`, `locations`, `orders`, `order_items`.

---

## 4. Read-Only Connection Strategy (`database/db_service.py`)

`DatabaseService` layers four runtime protections beneath the AST validator:
1. **Mandatory pre-execution validation:** Every public method (`execute_query`, `query_to_dataframe`) validates input SQL first; no unvalidated execution method is exposed.
2. **Read-only URI mode:** Opens SQLite with `?mode=ro`.
3. **`PRAGMA query_only = ON` & disabled extensions:** Configured internally before user SQL runs, with `enable_load_extension(False)`.
4. **Restrictive SQLite authorizer:** `conn.set_authorizer(...)` allows only `SQLITE_SELECT`, `SQLITE_READ` on the 5 approved tables (blocking `sqlite_master` at engine level), and `SQLITE_FUNCTION` excluding dangerous functions (`load_extension`, `randomblob`, `zeroblob`, `sqlite_version`, etc.), denying all `PRAGMA`, `ATTACH`, and write actions.

---

## 5. Row-Limit & Timeout Handling

- **`SQL_MAX_ROWS` (default `1000`):** Enforced both in the validated SQL `LIMIT` clause and via `cursor.fetchmany(self.max_rows)`.
- **`SQL_QUERY_TIMEOUT_SECONDS` (default `5`):** Enforced via `conn.set_progress_handler(..., 10000)`, which interrupts runaway queries and raises `QueryTimeoutError`.
- **Connection cleanup:** Connections and progress handlers are cleaned up in a `finally` block.

---

## 6. Usage Example

```python
from database import DatabaseService

db = DatabaseService()
df = db.query_to_dataframe(
    """
    SELECT p.category, ROUND(SUM(oi.sales), 2) AS total_sales
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    GROUP BY p.category
    ORDER BY total_sales DESC
    """
)
print(df)
```

---

## 7. Actual Test Results

- `tests/test_sql_safety.py`: **41 passed** (35 negative/attack cases + 6 positive/clamping cases)
- `tests/test_db_service.py`: **9 passed** (verified totals, DataFrame conversion, row limits, pre-execution validation, `mode=ro` + `query_only` + authorizer, timeout interruption, missing DB, execution failure, and DB integrity preservation)
- Full pytest suite: **92 passed** across config, dataset, database, Gemini client, SQL safety, and DB service tests.

---

## 8. Known Security Limitations

1. **Prototype defense-in-depth:** SQLite is an embedded file database; if an attacker already has local filesystem write access, OS permissions—not SQL guards—govern file integrity.
2. **CPU/memory bounds inside valid queries:** Even without `WITH RECURSIVE`, large multi-way `CROSS JOIN`s can consume CPU until the `SQL_QUERY_TIMEOUT_SECONDS` progress-handler threshold trips.
3. **Single-process timeout granularity:** Progress-handler checks run every 10,000 SQLite VM steps, so sub-millisecond timing precision is approximate.
