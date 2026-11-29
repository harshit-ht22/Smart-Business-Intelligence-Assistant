---
document_id: kpi_profit_margin
title: Profit Margin Percentage and Zero-Denominator Handling
category: business_kpi_definitions
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_02_profit_margin.md
description: Formula, interpretation, zero-revenue guard, and Superstore margin benchmark.
version: "1.0"
kpis: [profit_margin_pct]
tables: [order_items]
limitations: "Margin percentage reflects recorded transaction profit divided by sales; zero-revenue filters return 0.0."
---

# General Concept

**Profit Margin (%)** measures how many cents of net profit a business retains per dollar of sales revenue. Unlike raw profit alone, profit margin enables fair profitability comparisons across categories, customer segments, regions, and time periods of different sales volumes.

## Mathematical Formula

$$\text{Profit Margin (\%)} = \frac{\text{Total Profit}}{\text{Total Revenue}} \times 100$$

When a filtered slice has `Total Revenue == 0`, the analytics engine safely returns `0.0` rather than raising a division-by-zero error or reporting `NaN`.

## Project-Specific Verified Facts

- **Overall Superstore Profit Margin:** `12.47%` (`$286,397.02 / $2,297,200.86`)
- **West Region Profit Margin:** `14.94%` (`$108,418.45` profit)
- **2017 Technology in West Margin:** `19.78%` (`$18,983.80 / $95,959.15`)

## Why High Sales Can Still Produce Low Margins

High top-line revenue can mask steep discounts or loss-making sub-categories (`Tables`, `Bookcases`, `Supplies`). Analysts should always inspect profit margin alongside total revenue before concluding a segment is financially healthy.
