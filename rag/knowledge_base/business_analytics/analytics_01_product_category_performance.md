---
document_id: analytics_product_categories
title: Product Category Performance and Margin Comparison
category: business_analytics
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_01_product_category_performance.md
description: Revenue, profit margin behavior, and verified Superstore totals across the three product categories.
version: "1.0"
kpis: [total_revenue, total_profit, profit_margin_pct]
tables: [products, order_items]
limitations: "Category totals aggregate diverse sub-categories; high furniture revenue hides Tables losses."
---

# Category Performance Overview

Category analysis compares major product lines by revenue scale, profit contribution, and profit margin. Strong category revenue does not automatically yield strong profitability when certain sub-categories experience heavy discounting or thin unit economics.

## Verified Superstore Category Totals

- **Technology:** `$836,154.03` sales (largest revenue contributor and highest margin profile)
- **Furniture:** `$741,999.80` sales (second in sales, compressed margin driven by `Tables` and `Bookcases` losses)
- **Office Supplies:** `$719,047.03` sales (broad order frequency across low-ticket consumables)
- **Combined Verified Total:** `$2,297,200.86`

## Analytical Practice

Always compare both sales share and profit contribution by category before recommending marketing spend increases.
