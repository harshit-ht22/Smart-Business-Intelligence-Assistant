---
document_id: kpi_average_discount
title: Discount Rate Definition and Margin Impact Basics
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_05_average_discount.md
description: Line-item discount representation, verified average discount, and interpretation caveats.
version: "1.0"
kpis: [avg_discount, profit_margin_pct]
tables: [order_items]
limitations: "Average discount reflects simple line-item mean; tier profitability shows descriptive correlation rather than causation."
---

# Definition and Scale

In `order_items`, the `discount` column stores fractional price reductions between `0.0` (no discount) and `0.8` (80% off list price) applied per transaction line item.

## Project-Specific Verified Facts

- **Mean Line-Item Discount:** `0.1562` (`15.62%` across `9,994` line items).
- High discount bands (such as `> 20%` or `50%+`) are stored verbatim at transaction level so product-level profitability audits can isolate promotional margin erosion.

## Analytical Guidance and Limitations

Mean unweighted discount treats small-dollar `Office Supplies` purchases equally with expensive `Technology` or `Furniture` orders. When investigating margin compression, analysts should pair discount band groupings with total sales weight and `profit_margin_pct` while avoiding unsupported causal claims.
