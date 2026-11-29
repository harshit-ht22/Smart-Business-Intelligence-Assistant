---
document_id: analytics_top_and_loss_products
title: Top-Performing vs Loss-Making Products and ID Grouping
category: business_analytics
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_05_top_and_loss_making_products.md
description: Product ranking methodology, negative-profit SKU tracking, and canonical product_id grouping.
version: "1.0"
kpis: [total_revenue, total_profit, profit_margin_pct]
tables: [products, order_items]
limitations: "32 product_id keys map to multiple product_name strings in raw CSV lines."
---

# Product Ranking Methodology

Product-level performance splits catalog items (`1,862` unique `product_id`s) into top revenue drivers, highest profit contributors, and net loss-makers (`SUM(profit) < 0`). Identifying loss-making SKUs helps managers separate unprofitable pricing from temporary promotional write-downs.

## Canonical Grouping Rule

In raw Superstore records, `32` distinct `product_id` keys appear under slight product-name variants. Therefore:
- Product aggregations group strictly by `products.product_id` paired with its canonical `products.product_name` in `products` and tie-break deterministically by `product_id ASC`.
- Line-item transaction audit queries (`order_items.product_name`) preserve exact historical line-level names when drilling into specific invoices.
