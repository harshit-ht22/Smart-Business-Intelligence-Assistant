---
document_id: investigate_low_profit_margins
title: Investigating Low Profit Margins Despite High Revenue
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_03_low_profit_margins.md
description: Diagnosing why high revenue periods or segments generate weak or negative net profit.
version: "1.0"
kpis: [profit_margin_pct, total_profit, total_revenue, avg_discount]
tables: [order_items, products, locations]
limitations: "Margin diagnosis must examine discount bands and sub-category mix simultaneously."
---

# Diagnosing Revenue-Profit Divergence

A business period or segment can grow revenue strongly while recording near-zero or negative profit (for example, January `2015` recorded `-$3,281.01` net profit). Investigate three SQL dimensions:

1. **Sub-Category Mix Shift:** Measure profit margin by `products.sub_category`; unprofitable lines (`Tables -$17,725.48`, `Bookcases -$3,472.56`, `Supplies -$1,189.10`) frequently drag down overall category margins.
2. **Discount Band Escalation:** Aggregate sales and profit grouped by `order_items.discount` brackets to check whether promotional Markdowns erased contribution margin.
3. **Regional Shipping Mix:** Compare profit margins across `locations.region` and `locations.state` before recommending broad price hikes.
