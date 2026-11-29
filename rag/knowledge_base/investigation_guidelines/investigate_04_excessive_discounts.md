---
document_id: investigate_excessive_discounts
title: Investigating Excessive Discounts and Margin Leakage
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_04_excessive_discounts.md
description: SQL audit procedure for heavy discounting (>20%-80%) by category, state, and SKU.
version: "1.0"
kpis: [avg_discount, profit_margin_pct, total_profit]
tables: [order_items, products, locations, orders]
limitations: "Historical correlations cannot prove discount elasticity without cost structure and competitor pricing context."
---

# Auditing Heavy Discounting Behavior

While the dataset-wide mean discount is `0.1562` (`15.62%`), line items in `order_items` range up to `0.80` (`80%` off). To audit excessive discounting:

1. **Bracket Sales & Profit by Discount Band:** Partition `order_items` into `0%`, `>0%–20%`, `20%–40%`, and `>40%` discount ranges using validated `SELECT` aggregations.
2. **Cross-Tabulate by Sub-Category & State:** Join `products` and `locations` to test whether steep discounts cluster in specific states (`Central` region states or Furniture sub-categories like `Tables`).
3. **Report Correlation Honestly:** State whether high-discount orders exhibit negative cumulative profit inside SQLite evidence without making unverified causal claims.
