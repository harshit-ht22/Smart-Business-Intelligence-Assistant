---
document_id: analytics_subcategory_performance
title: Sub-Category Performance and Loss-Making Segments
category: business_analytics
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_02_subcategory_performance.md
description: Granular sub-category profitability and verified negative-profit Superstore sub-categories.
version: "1.0"
kpis: [total_revenue, total_profit, profit_margin_pct]
tables: [products, order_items]
limitations: "Aggregated sub-category losses require checking discount rates and regional pricing before SKU removal."
---

# Why Sub-Category Granularity Matters

High-level category reporting hides offsetting profits and losses inside the 17 product sub-categories (`products.sub_category`). For example, `Chairs` generate strong Furniture profit while other Furniture sub-categories erode category net earnings.

## Verified Loss-Making Sub-Categories

Three Superstore sub-categories exhibit cumulative net losses across 2014–2017:
1. **Tables:** `-$17,725.48` cumulative net profit
2. **Bookcases:** `-$3,472.56` cumulative net profit
3. **Supplies:** `-$1,189.10` cumulative net profit

## Investigation Guidance

Do not assume a loss-making sub-category is universally unprofitable in every region; filter by `region` and `discount` bands to test whether losses cluster in specific states or promotional policies.
