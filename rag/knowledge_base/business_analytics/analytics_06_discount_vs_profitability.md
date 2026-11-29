---
document_id: analytics_discount_vs_profitability
title: Discount Tiers vs Profitability Correlation Analysis
category: business_analytics
source_type: analytical_procedure
source_path: rag/knowledge_base/business_analytics/analytics_06_discount_vs_profitability.md
description: Grouping line items by discount bands to observe margin erosion while avoiding causal overclaims.
version: "1.0"
kpis: [avg_discount, profit_margin_pct, total_profit]
tables: [order_items, products]
limitations: "Discount band profitability reports descriptive observational correlation, not proven causal effect."
---

# Observing Discount Margin Erosion

In retail order data, aggressive price discounting can expand top-line revenue (`sales`) while simultaneously turning unit contribution negative (`profit < 0`). Grouping `order_items` into discount tiers (e.g., `0%`, `>0%-20%`, `20%-50%`, `>50%`) reveals where profit margin compresses sharply.

## Analytical Integrity Rule

`AnalyticsService` discount-tier summaries measure **descriptive empirical correlation** between recorded discount bands and profit margins inside historical transactions. Without controlled A/B pricing experiments or wholesale cost breakdowns, analysts must state clearly that deep discounts **correlate with** negative profit rather than claiming isolated causality.
