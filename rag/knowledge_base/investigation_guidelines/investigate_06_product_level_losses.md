---
document_id: investigate_product_losses
title: Investigating Product-Level Losses and SKU Profitability
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_06_product_level_losses.md
description: Diagnosing structurally unprofitable SKUs vs discount-induced negative orders by canonical product_id.
version: "1.0"
kpis: [total_profit, total_revenue, profit_margin_pct, total_quantity]
tables: [products, order_items, orders, locations]
limitations: "Group strictly by products.product_id because 32 product IDs carry multiple line-item product_name strings."
---

# SKU-Level Loss Diagnosis

Identifying bottom-performing products requires distinguishing structurally unprofitable items from healthy items harmed only by occasional deep markdowns:

1. **Group by `products.product_id`:** Aggregate `SUM(oi.sales)`, `SUM(oi.profit)`, `SUM(oi.quantity)`, and `AVG(oi.discount)` ordered by `SUM(oi.profit) ASC`.
2. **Compare Zero-Discount vs Discounted Orders:** Inspect whether non-discounted line items (`discount = 0`) for the same `product_id` generate positive margin; if yes, discounting policy—not base product cost—explains the loss.
3. **Preserve Traceability:** Link findings back to exact `product_id` and canonical `products.product_name` before recommending assortment changes.
