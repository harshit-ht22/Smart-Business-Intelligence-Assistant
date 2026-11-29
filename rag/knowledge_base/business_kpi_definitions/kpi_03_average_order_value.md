---
document_id: kpi_average_order_value
title: Average Order Value (AOV) Calculation and Granularity
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_03_average_order_value.md
description: Distinct-order AOV definition vs line-item pitfalls in relational schemas.
version: "1.0"
kpis: [average_order_value, unique_orders]
tables: [orders, order_items]
limitations: "Dividing revenue by line-item rows instead of distinct order_id severely understates AOV."
---

# General Definition

**Average Order Value (AOV)** measures the average monetary value spent each time a customer places a multi-item or single-item order. Monitoring AOV helps identify basket-size trends, enterprise bulk ordering shifts, and pricing changes.

## Formula and Granularity Rule

$$\text{AOV} = \frac{\text{Total Revenue}}{\text{COUNT(DISTINCT order\_id)}}$$

Because `order_items` stores individual product lines (`9,994` rows) while `orders` stores checkout headers (`5,009` orders), counting `ROW_ID` rows instead of `COUNT(DISTINCT order_id)` splits a multi-line order into separate denominators and understates AOV by roughly half.

## Project-Specific Verified Facts

- **Total Revenue:** `$2,297,200.86`
- **Unique Orders:** `5,009`
- **Verified Overall AOV:** `$458.61`
- When a filter yields `0` orders, `AnalyticsService` safely returns `0.0` for AOV.
