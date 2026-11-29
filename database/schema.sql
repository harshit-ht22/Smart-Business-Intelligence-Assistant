-- Normalized relational schema for Sample Superstore Sales (SQLite)
-- Single source of truth for Smart Business Intelligence Assistant (Phase 4).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS locations (
    location_id INTEGER PRIMARY KEY AUTOINCREMENT,
    country TEXT NOT NULL,
    city TEXT NOT NULL,
    state TEXT NOT NULL,
    postal_code TEXT NOT NULL,
    region TEXT NOT NULL,
    UNIQUE (country, city, state, postal_code, region)
);

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    sub_category TEXT NOT NULL,
    product_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    order_date TEXT NOT NULL,
    ship_date TEXT NOT NULL,
    ship_mode TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    location_id INTEGER NOT NULL,
    CHECK (ship_date >= order_date),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,
    FOREIGN KEY (location_id) REFERENCES locations (location_id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS order_items (
    row_id INTEGER PRIMARY KEY,
    order_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    -- Intentional transaction-level denormalization: 32 Product IDs have multiple
    -- Product Names in the raw CSV, so preserving product_name here avoids data loss.
    product_name TEXT NOT NULL,
    sales REAL NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    discount REAL NOT NULL CHECK (discount >= 0.0 AND discount <= 1.0),
    profit REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,
    FOREIGN KEY (product_id) REFERENCES products (product_id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT
);

-- Indexes for analytical queries, time-series aggregation, and root-cause drill-downs
CREATE INDEX IF NOT EXISTS idx_orders_order_date ON orders (order_date);
CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_location_id ON orders (location_id);
CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items (order_id);
CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON order_items (product_id);
CREATE INDEX IF NOT EXISTS idx_products_category_sub ON products (category, sub_category);
CREATE INDEX IF NOT EXISTS idx_locations_region_state ON locations (region, state);
CREATE INDEX IF NOT EXISTS idx_customers_segment ON customers (segment);
