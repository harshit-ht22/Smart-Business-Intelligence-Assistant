# Database Schema: Smart Business Intelligence Assistant

## 1. Database Overview

- **Engine:** SQLite 3 (`data/business_intelligence.db`, git-ignored)
- **Schema Source:** `database/schema.sql`
- **Loader Script:** `scripts/load_database.py`
- **Verification Script:** `scripts/verify_database.py`
- **Source Dataset:** `data/raw/Sample - Superstore.csv` (`9,994` line-item rows, `cp1252` encoding)
- **Foreign Keys:** Enforced (`PRAGMA foreign_keys = ON`) with `ON UPDATE RESTRICT` and `ON DELETE RESTRICT`

This database serves as the single source of truth for all downstream analytics, Text-to-SQL queries, time-series forecasting, anomaly detection, and root-cause drill-downs.

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    LOCATIONS ||--o{ ORDERS : ships_to
    ORDERS ||--|{ ORDER_ITEMS : contains
    PRODUCTS ||--o{ ORDER_ITEMS : referenced_in

    CUSTOMERS {
        TEXT customer_id PK
        TEXT customer_name
        TEXT segment
    }

    LOCATIONS {
        INTEGER location_id PK
        TEXT country
        TEXT city
        TEXT state
        TEXT postal_code
        TEXT region
    }

    PRODUCTS {
        TEXT product_id PK
        TEXT category
        TEXT sub_category
        TEXT product_name
    }

    ORDERS {
        TEXT order_id PK
        TEXT order_date
        TEXT ship_date
        TEXT ship_mode
        TEXT customer_id FK
        INTEGER location_id FK
    }

    ORDER_ITEMS {
        INTEGER row_id PK
        TEXT order_id FK
        TEXT product_id FK
        TEXT product_name
        REAL sales
        INTEGER quantity
        REAL discount
        REAL profit
    }
```

---

## 3. Table Descriptions & Column Data Dictionary

### 3.1 `customers` (`793` rows)
Stores unique customer identities and segments (`Customer ID -> Customer Name, Segment` verified with 0 conflicts).

| Column | SQLite Type | Constraints | Description |
|---|---|---|---|
| `customer_id` | `TEXT` | `PRIMARY KEY` | Unique customer ID (e.g., `CG-12520`) |
| `customer_name` | `TEXT` | `NOT NULL` | Customer full name |
| `segment` | `TEXT` | `NOT NULL` | Market segment (`Consumer`, `Corporate`, `Home Office`) |

### 3.2 `locations` (`632` rows)
Stores unique geographic shipping destinations (`Postal Code` stored as `TEXT` to preserve leading zeros such as `05408`).

| Column | SQLite Type | Constraints | Description |
|---|---|---|---|
| `location_id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Surrogate primary key |
| `country` | `TEXT` | `NOT NULL` | Delivery country (`United States`) |
| `city` | `TEXT` | `NOT NULL` | Delivery city |
| `state` | `TEXT` | `NOT NULL` | Delivery state |
| `postal_code` | `TEXT` | `NOT NULL` | Postal code stored as `TEXT` |
| `region` | `TEXT` | `NOT NULL` | Sales region (`West`, `East`, `Central`, `South`) |
| *(composite)* | — | `UNIQUE (country, city, state, postal_code, region)` | Prevents duplicate geographic entries |

### 3.3 `products` (`1,862` rows)
Stores unique product catalog entries (`Product ID -> Category, Sub-Category` verified with 0 conflicts).

| Column | SQLite Type | Constraints | Description |
|---|---|---|---|
| `product_id` | `TEXT` | `PRIMARY KEY` | Unique product identifier (e.g., `FUR-BO-10002213`) |
| `category` | `TEXT` | `NOT NULL` | Product category (`Technology`, `Furniture`, `Office Supplies`) |
| `sub_category` | `TEXT` | `NOT NULL` | Product sub-category (17 categories) |
| `product_name` | `TEXT` | `NOT NULL` | Deterministic canonical product name |

### 3.4 `orders` (`5,009` rows)
Stores order header attributes (`Order ID -> Order Date, Ship Date, Ship Mode, Customer ID, Location` verified with 0 conflicts).

| Column | SQLite Type | Constraints | Description |
|---|---|---|---|
| `order_id` | `TEXT` | `PRIMARY KEY` | Unique order identifier (e.g., `CA-2016-152156`) |
| `order_date` | `TEXT` | `NOT NULL` | ISO-8601 date (`YYYY-MM-DD`) |
| `ship_date` | `TEXT` | `NOT NULL`, `CHECK (ship_date >= order_date)` | ISO-8601 ship date (`YYYY-MM-DD`) |
| `ship_mode` | `TEXT` | `NOT NULL` | Shipping tier (`Standard Class`, `Second Class`, `First Class`, `Same Day`) |
| `customer_id` | `TEXT` | `NOT NULL`, `FK -> customers(customer_id)` | Purchasing customer |
| `location_id` | `INTEGER` | `NOT NULL`, `FK -> locations(location_id)` | Shipping destination |

### 3.5 `order_items` (`9,994` rows)
Stores individual line-item transactions, preserving every source row from the CSV.

| Column | SQLite Type | Constraints | Description |
|---|---|---|---|
| `row_id` | `INTEGER` | `PRIMARY KEY` | Original CSV `Row ID` (`1` to `9,994`) |
| `order_id` | `TEXT` | `NOT NULL`, `FK -> orders(order_id)` | Parent order |
| `product_id` | `TEXT` | `NOT NULL`, `FK -> products(product_id)` | Referenced product |
| `product_name` | `TEXT` | `NOT NULL` | Exact transaction-level product name from CSV |
| `sales` | `REAL` | `NOT NULL` | Line-item revenue in USD |
| `quantity` | `INTEGER` | `NOT NULL`, `CHECK (quantity > 0)` | Units sold |
| `discount` | `REAL` | `NOT NULL`, `CHECK (discount >= 0.0 AND discount <= 1.0)` | Fractional discount |
| `profit` | `REAL` | `NOT NULL` | Line-item profit or loss in USD |

---

## 4. Table Relationships

- `customers (1) ──< (N) orders` via `orders.customer_id`
- `locations (1) ──< (N) orders` via `orders.location_id`
- `orders (1) ──< (N) order_items` via `order_items.order_id`
- `products (1) ──< (N) order_items` via `order_items.product_id`

---

## 5. Normalization & Conflict Handling Decisions

### 5.1 Functional Dependency Analysis (3NF)
Before creating `database/schema.sql`, functional dependencies were measured directly against the raw CSV:
- `Customer ID -> Customer Name, Segment` (`0` multi-valued conflicts)
- `Order ID -> Order Date, Ship Date, Ship Mode, Customer ID, Country, City, State, Postal Code, Region` (`0` multi-valued conflicts)
- `Product ID -> Category, Sub-Category` (`0` multi-valued conflicts)
- `Product ID -> Product Name` (`32` Product IDs map to `>1` Product Name; `16` Product Names map to `>1` Product ID)

Because `Order ID` uniquely determines both `Customer ID` and the full 5-column shipping location, `customer_id` and `location_id` belong on `orders` (rather than repeating on all `9,994` `order_items` rows), eliminating update anomalies and achieving 3NF across `customers`, `locations`, `orders`, and `products`.

### 5.2 Product-Name Conflict Handling (Intentional Denormalization)
- In `products`, all `1,862` unique `Product ID`s are preserved with a deterministic canonical `product_name`: **most frequent `Product Name` for that `Product ID`, breaking ties lexicographically ascending**.
- In `order_items`, `product_name` is intentionally kept at the transaction level so all `32` multi-name `Product ID`s retain their exact original CSV `Product Name` per line item without information loss.

### 5.3 Duplicate Transaction Handling
- `8` `(Order ID, Product ID)` pairs appear on multiple lines, and `1` pair of rows (`Row ID` `3406` and `3407` on `US-2014-150119`) is identical except for `Row ID`.
- Therefore, `(Order ID, Product ID)` is **never** constrained as unique; `order_items.row_id` (`Row ID`) is the primary key, preserving all `9,994` transactions and exact financial totals.

### 5.4 Dates & Postal Codes
- `Order Date` and `Ship Date` are converted from `%m/%d/%Y` to ISO-8601 `YYYY-MM-DD` (`TEXT`) so SQLite chronological sorting, `BETWEEN` range filters, and `strftime()` queries work reliably.
- `postal_code` is stored as `TEXT` (loaded from CSV with `dtype={"Postal Code": str}`) to preserve leading zeros (e.g., `05408`).

---

## 6. Indexing Strategy

| Index Name | Table & Columns | Purpose |
|---|---|---|
| `idx_orders_order_date` | `orders(order_date)` | Fast date filtering and daily/weekly/monthly time-series aggregation |
| `idx_orders_customer_id` | `orders(customer_id)` | Fast customer-level joins and top-customer analytics |
| `idx_orders_location_id` | `orders(location_id)` | Fast geographic joins |
| `idx_order_items_order_id` | `order_items(order_id)` | Fast order-to-line-item joins |
| `idx_order_items_product_id` | `order_items(product_id)` | Fast product-to-line-item joins |
| `idx_products_category_sub` | `products(category, sub_category)` | Fast category/sub-category drill-downs |
| `idx_locations_region_state` | `locations(region, state)` | Fast regional and state-level drill-downs |
| `idx_customers_segment` | `customers(segment)` | Fast segment-level filtering and root-cause drill-downs |

---

## 7. Measured Table Counts & Validation Results

Verified via `scripts/verify_database.py` on `data/business_intelligence.db`:

| Metric / Check | Measured Result | Status |
|---|---|---|
| `customers` rows | `793` | PASS |
| `locations` rows | `632` | PASS |
| `products` rows | `1,862` | PASS |
| `orders` rows | `5,009` | PASS |
| `order_items` rows | `9,994` | PASS |
| Total Sales | `$2,297,200.86` | PASS |
| Total Profit | `$286,397.02` | PASS |
| Total Quantity | `37,873` | PASS |
| Profit Margin | `12.47%` | PASS |
| Technology Sales | `$836,154.03` | PASS |
| Furniture Sales | `$741,999.80` | PASS |
| Office Supplies Sales | `$719,047.03` | PASS |
| `PRAGMA integrity_check` | `ok` | PASS |
| `PRAGMA foreign_key_check` | `0` violations | PASS |
| Orphan records | `0` across all 4 FK checks | PASS |
| 5-table `JOIN` parity | `9,994` rows, `$2,297,200.86` sales, `$286,397.02` profit | PASS |
| Row-by-row CSV parity | `0` mismatches across all 21 attributes | PASS |
