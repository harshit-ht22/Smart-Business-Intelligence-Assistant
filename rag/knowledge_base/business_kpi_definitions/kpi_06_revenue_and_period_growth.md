---
document_id: kpi_revenue_and_period_growth
title: Revenue Growth Rate Formula and Period Comparisons
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_06_revenue_and_period_growth.md
description: Percentage growth computation, missing baseline guards, and verified annual Superstore growth.
version: "1.0"
kpis: [revenue_growth_pct, total_revenue]
tables: [orders, order_items]
limitations: "Growth rate returns None when the prior comparison period is missing or has zero revenue."
---

# General Formula

Period-over-period growth measures relative percentage change between consecutive chronological buckets:

$$\text{Growth Rate (\%)} = \frac{\text{Current Value} - \text{Previous Value}}{\text{Previous Value}} \times 100$$

## Zero and Missing Baseline Handling

If no prior period exists (such as the first chronological year, quarter, or month in a bounded filter window) or if `Previous Value == 0`, growth is mathematically undefined and must return `None` rather than `0.0` or division-by-zero errors.

## Project-Specific Verified Yearly Growth

Across the four calendar years in Sample Superstore:
- **2014:** `None` (initial baseline year)
- **2015:** `-2.83%` slight contraction vs 2014
- **2016:** `+29.47%` strong recovery vs 2015
- **2017:** `+20.36%` continued expansion vs 2016 (`$733,215.26` annual revenue, `$93,439.27` profit)
