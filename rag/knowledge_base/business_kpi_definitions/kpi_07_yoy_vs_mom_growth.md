---
document_id: kpi_yoy_vs_mom_growth
title: Year-over-Year (YoY) vs Month-over-Month (MoM) Growth
category: business_kpi_definitions
source_type: business_knowledge
source_path: rag/knowledge_base/business_kpi_definitions/kpi_07_yoy_vs_mom_growth.md
description: When to interpret MoM short-term shifts versus YoY seasonally aligned growth.
version: "1.0"
kpis: [yoy_growth_pct, mom_growth_pct, qoq_growth_pct]
tables: [orders, order_items]
limitations: "MoM comparisons across Q4-to-Q1 transitions strongly reflect seasonal retail cycles rather than operational collapse."
---

# Conceptual Distinction

- **Month-over-Month (MoM) Growth:** Compares month $t$ against the immediately preceding month $t - 1$. Helpful for spotting abrupt breaks relative to recent momentum, but heavily distorted in seasonal businesses.
- **Year-over-Year (YoY) Growth:** Compares month $t$ (or year $Y$) against the identical calendar month $t - 12$ (or year $Y - 1$), controlling naturally for recurring holiday and quarter-end cycles.

## Application to Superstore Seasonality

In Sample Superstore, November (`$88,115.27` four-year monthly average) and December (`$81,323.38`) routinely dwarf January (`$23,731.21`) and February (`$14,937.81`). A sharp negative MoM drop from December to January is normal post-holiday seasonality, whereas a negative **YoY** drop comparing `2017-01` against `2016-01` signals a genuine year-over-year performance change requiring investigation.
