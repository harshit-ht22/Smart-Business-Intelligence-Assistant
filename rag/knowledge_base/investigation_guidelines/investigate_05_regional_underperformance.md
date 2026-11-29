---
document_id: investigate_regional_underperformance
title: Investigating Regional and State-Level Underperformance
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_05_regional_underperformance.md
description: Geographic drill-down from region to (city, state, region) and segment/category drivers.
version: "1.0"
kpis: [total_revenue, total_profit, profit_margin_pct, unique_orders]
tables: [locations, orders, order_items, products]
limitations: "Small state sample sizes amplify single large unprofitable orders."
---

# Geographic Root-Cause Workflow

When comparing strong geographic benchmarks (e.g., `West` `$108,418.45` profit at `14.94%` margin) against lagging regions or states:

1. **Compute Regional KPIs Side-by-Side:** Compare total revenue, profit, margin %, unique orders, and mean discount per `locations.region`.
2. **Drill Down to State & Composite City:** Rank negative-profit states and cities using composite `(city, state, region)` keys so identically named cities across different states are never combined.
3. **Cross-Check Product & Discount Exposure:** Determine whether regional weakness is driven by local demand deficit (low `unique_orders`) or margin compression (high `avg_discount` on `Furniture`).
