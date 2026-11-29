---
document_id: kpi_orders_customers_quantity
title: Order Count, Customer Count, Repeat Customers, and Quantity Sold
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_04_order_customer_quantity.md
description: Exact counting definitions for orders, unique customers, repeat buyers, and unit quantities.
version: "1.0"
kpis: [unique_orders, unique_customers, repeat_customers, total_quantity]
tables: [customers, orders, order_items]
limitations: "Joining orders to order_items without DISTINCT inflates order and customer counts."
---

# Distinct Entity Counting Rules

In normalized multi-table sales schemas, one order in `orders` maps to one or more rows in `order_items`, and one customer in `customers` places multiple orders over time. SQL analytics queries must use `COUNT(DISTINCT ...)` whenever summarizing order or customer totals after joining `order_items`.

## Verified Definitions and Superstore Totals

- **Order Count:** `COUNT(DISTINCT order_id)` -> **`5,009`** unique orders (`1,687` in 2017).
- **Customer Count:** `COUNT(DISTINCT orders.customer_id)` -> **`793`** unique customers across the dataset.
- **Repeat Customer Rate:** Customers with `COUNT(DISTINCT order_id) > 1` within the selected filter scope. Over the full 2014–2017 period, **`781`** of `793` customers (`98.49%`) placed repeat orders. Using line-item counts (`> 1` `order_items` row) instead of distinct orders incorrectly classifies single-order multi-item shoppers as repeat buyers.
- **Total Quantity Sold:** `SUM(order_items.quantity)` -> **`37,873`** physical units across `9,994` line items.
