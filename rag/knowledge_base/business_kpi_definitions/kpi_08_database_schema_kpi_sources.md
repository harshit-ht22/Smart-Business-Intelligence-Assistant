---
document_id: kpi_database_schema_sources
title: Normalized Database Tables and KPI Join Paths
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_08_database_schema_kpi_sources.md
description: Exact 5-table SQLite schema structure, foreign key paths, and read-only enforcement.
version: "1.0"
kpis: [total_revenue, total_profit, unique_orders, unique_customers]
tables: [customers, locations, products, orders, order_items]
limitations: "All analytical SQL queries must pass SQLSafetyValidator and execute against read-only SQLite."
---

# Schema Structure and Join Relationships

`data/business_intelligence.db` contains five normalized tables preserving all `9,994` source line items:
1. `customers` (`customer_id` PK, `customer_name`, `segment`) — `793` rows
2. `locations` (`location_id` PK, `country`, `city`, `state`, `postal_code` as TEXT, `region`) — `632` rows
3. `products` (`product_id` PK, `category`, `sub_category`, `product_name`) — `1,862` rows (`32` multi-name `product_id`s canonicalized)
4. `orders` (`order_id` PK, `order_date`, `ship_date`, `ship_mode`, `customer_id` FK, `location_id` FK) — `5,009` rows
5. `order_items` (`row_id` PK, `order_id` FK, `product_id` FK, `product_name`, `sales`, `quantity`, `discount`, `profit`) — `9,994` rows

## Verified Analytical Join Rules

To filter sales by region or segment, join `order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id JOIN locations l ON o.location_id = l.location_id JOIN products p ON oi.product_id = p.product_id`. Group products by `p.product_id` and cities by `(l.city, l.state, l.region)` so duplicate names never merge incorrectly.
