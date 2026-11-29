---
document_id: investigate_sales_spikes
title: Investigating Unusual Sales Spikes Safely
category: investigation_guidelines
source_type: analytical_procedure
source_path: rag/knowledge_base/investigation_guidelines/investigate_02_sales_spikes.md
description: Auditing sudden daily/monthly sales peaks across orders, customers, and Technology SKUs without assuming error.
version: "1.0"
kpis: [total_revenue, average_order_value, unique_orders]
tables: [orders, order_items, customers, products, locations]
limitations: "Large historical peaks such as 2014-03-18 ($28,106.72) may be legitimate enterprise orders, not fraud."
---

# Structured Investigation Protocol for Sales Spikes

Unusual upward sales spikes flagged by `cnn_autoencoder` or Z-score baselines (such as `2014-03-18` `$28,106.72` or `2017-03-23` `$14,816.07`) require evidence-based attribution before classifying them as errors:

1. **Check Single-Order Concentration:** Query top `orders` on the flagged date (`SUM(sales)` by `order_id`, `customer_id`, and `segment`) to verify whether one large `Corporate` or `Home Office` purchase drove the day.
2. **Inspect Product & Sub-Category Mix:** Check `products.category` and `products.sub_category` (`Machines`, `Copiers`, `Phones`) plus `quantity` and `profit` to verify margin contribution.
3. **Rule Out Duplicate Line Entries:** Verify `order_items.row_id` uniqueness; do not label valid high-ticket sales as data corruption or fraud without SQL proof.
