---
document_id: kpi_revenue_and_profit
title: Total Revenue and Net Profit Definitions
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_01_revenue_and_profit.md
description: Definitions, SQL formulas, and verified Superstore totals for Revenue and Profit.
version: "1.0"
kpis: [total_revenue, total_profit]
tables: [order_items, orders]
limitations: "Profit is measured at line-item level in order_items without unrecorded overhead costs."
---

# General Definition

**Revenue (Total Sales)** represents the total monetary value generated from completed product line-item transactions (`order_items.sales`), measured in USD before deducting product costs or unrecorded corporate overhead. **Profit** (`order_items.profit`) captures line-item net earnings after direct transaction costs and applied line-item discounts.

## Verified SQL Formulas

- **Total Revenue:** `SUM(order_items.sales)`
- **Total Profit:** `SUM(order_items.profit)`

Aggregations must be computed directly at line-item granularity in `order_items` rather than averaging or summing distinct order headers, preventing partial-order distortion.

## Project-Specific Verified Facts

Across the verified Sample Superstore database (`9,994` line items across `5,009` orders, 2014-01-03 to 2017-12-30):
- **Total Revenue:** `$2,297,200.86`
- **Total Profit:** `$286,397.02`

## Analytical Guidelines and Limitations

Negative `profit` values are genuine business losses on individual heavily discounted or low-margin line items and must never be filtered out when reconciling financial totals.
