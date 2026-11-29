---
document_id: investigate_revenue_drops
title: Investigating Sudden Revenue Drops Step-by-Step
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_01_revenue_drops.md
description: Validated SQL drill-down workflow for sudden sales declines without guessing root causes.
version: "1.0"
kpis: [total_revenue, unique_orders, average_order_value]
tables: [orders, order_items, locations, products]
limitations: "Daily revenue drops may reflect zero-order weekdays or calendar effects rather than customer churn."
---

# Structured Investigation Protocol for Revenue Drops

When anomaly detection or analytics flags a sharp daily or monthly revenue drop, follow an ordered read-only SQL drill-down before reporting causes:

1. **Verify Calendar & Volume Baseline:** Check `orders` (`COUNT(DISTINCT order_id)`) and weekday (`Wednesday` averages `$423.35` vs `Monday` `$2,062.20`) plus seasonal baseline (`February` averages `$14,937.81`).
2. **Isolate Contributing Dimensions:** Compare target window against prior baseline across `region`, `segment`, and `category` to identify whether contraction came from fewer orders (`unique_orders` drop) or smaller baskets (`AOV` drop).
3. **Separate Verified Facts from Hypotheses:** Report exact SQL revenue deltas per dimension first; never fabricate external macro explanations not present in the database.
