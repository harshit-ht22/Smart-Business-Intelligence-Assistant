"""Accurate SQLite schema context and business rules for Text-to-SQL (Phase 7)."""

SCHEMA_CONTEXT = """
SQLite Database: Sample Superstore Sales (North America retail transactions)
Available order date range: 2014-01-03 to 2017-12-30 (January 2014 to December 2017, 48 months).
All dates are stored as ISO-8601 TEXT in 'YYYY-MM-DD' format.

APPROVED TABLES (use ONLY these 5 tables and exact column names):

1. customers (793 rows)
   - customer_id TEXT PRIMARY KEY  -- Unique customer ID
   - customer_name TEXT NOT NULL  -- Customer full name
   - segment TEXT NOT NULL        -- Values: 'Consumer', 'Corporate', 'Home Office'

2. locations (632 rows)
   - location_id INTEGER PRIMARY KEY
   - country TEXT NOT NULL        -- Value: 'United States'
   - city TEXT NOT NULL           -- Delivery city
   - state TEXT NOT NULL          -- US State name (e.g., 'California', 'New York', 'Texas')
   - postal_code TEXT NOT NULL    -- US ZIP/postal code stored as TEXT
   - region TEXT NOT NULL         -- Values: 'West', 'East', 'Central', 'South'

3. products (1,862 rows)
   - product_id TEXT PRIMARY KEY  -- Unique product identifier
   - category TEXT NOT NULL       -- Values: 'Technology', 'Furniture', 'Office Supplies'
   - sub_category TEXT NOT NULL   -- 17 values: 'Phones', 'Chairs', 'Storage', 'Tables', 'Binders', 'Machines', 'Accessories', 'Copiers', 'Bookcases', 'Appliances', 'Furnishings', 'Paper', 'Supplies', 'Art', 'Envelopes', 'Labels', 'Fasteners'
   - product_name TEXT NOT NULL   -- Deterministic canonical product name

4. orders (5,009 rows)
   - order_id TEXT PRIMARY KEY    -- Unique order ID
   - order_date TEXT NOT NULL     -- ISO date 'YYYY-MM-DD' (2014-01-03 to 2017-12-30)
   - ship_date TEXT NOT NULL      -- ISO date 'YYYY-MM-DD' (2014-01-07 to 2018-01-05)
   - ship_mode TEXT NOT NULL      -- Values: 'Standard Class', 'Second Class', 'First Class', 'Same Day'
   - customer_id TEXT NOT NULL    -- FK -> customers(customer_id)
   - location_id INTEGER NOT NULL -- FK -> locations(location_id)

5. order_items (9,994 rows; one row per order line item)
   - row_id INTEGER PRIMARY KEY   -- Unique line-item ID
   - order_id TEXT NOT NULL       -- FK -> orders(order_id)
   - product_id TEXT NOT NULL     -- FK -> products(product_id)
   - product_name TEXT NOT NULL   -- Exact transaction-level product name
   - sales REAL NOT NULL          -- Line-item revenue in USD
   - quantity INTEGER NOT NULL    -- Units sold (positive integer)
   - discount REAL NOT NULL       -- Fractional discount (0.0 to 0.8, where 0.2 = 20%)
   - profit REAL NOT NULL         -- Line-item profit or loss in USD (can be negative)

TABLE RELATIONSHIPS (JOIN conditions):
- orders.customer_id = customers.customer_id
- orders.location_id = locations.location_id
- order_items.order_id = orders.order_id
- order_items.product_id = products.product_id

BUSINESS METRIC DEFINITIONS & QUERY RULES:
1. Revenue / Sales = SUM(order_items.sales).
2. Profit = SUM(order_items.profit).
3. Profit margin (%) = ROUND((SUM(order_items.profit) * 100.0) / NULLIF(SUM(order_items.sales), 0), 2).
4. Order count: ALWAYS use COUNT(DISTINCT orders.order_id) or COUNT(DISTINCT order_items.order_id) when joining order_items so multi-item orders are not double-counted.
5. Customer count: ALWAYS use COUNT(DISTINCT orders.customer_id) or COUNT(DISTINCT customers.customer_id) when querying joined tables.
6. Average order value (AOV) = ROUND(SUM(order_items.sales) / NULLIF(COUNT(DISTINCT order_items.order_id), 0), 2).
7. Total quantity sold = SUM(order_items.quantity).
8. Geographic filters/grouping (region, state, city, postal_code) MUST join locations via orders.location_id = locations.location_id.
9. Product-name conflict rule: 32 product_ids have multiple product_name strings across transactions. For product-level aggregation, group by products.product_id and products.product_name (using products.product_id as the unique product key) rather than assuming product_name alone is unique.
10. Date filtering/grouping: Use SQLite strftime('%Y', o.order_date) for year, strftime('%Y-%m', o.order_date) for year-month, or ISO string comparisons like o.order_date >= '2017-01-01' AND o.order_date <= '2017-12-31'.

DATASET LIMITATIONS (unsupported scopes):
- No data exists outside 2014-01-03 to 2017-12-30 (no 2018+ order dates, no real-time sales).
- No forecasting, anomaly detection labels, inventory/stock levels, product returns, supplier/cost-of-goods-sold, or employee/marketing tables exist.
- Never invent columns or tables that are not listed above.
""".strip()


def get_schema_context() -> str:
    """Return the read-only database schema and business-rule context string."""
    return SCHEMA_CONTEXT
