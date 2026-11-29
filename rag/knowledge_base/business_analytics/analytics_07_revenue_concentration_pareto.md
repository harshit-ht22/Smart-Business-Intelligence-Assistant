---
document_id: analytics_revenue_concentration
title: Revenue Concentration and Customer/Product Dependency
category: business_analytics
source_type: business_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_07_revenue_concentration_pareto.md
description: Evaluating Pareto concentration across top customers, products, and geographic markets.
version: "1.0"
kpis: [total_revenue, unique_customers, unique_products]
tables: [customers, products, orders, order_items]
limitations: "Concentration ratios depend on filter timeframe; high single-customer reliance creates volatility risk."
---

# Concept of Revenue Concentration

**Revenue concentration** measures how heavily total sales depend on a small fraction of customers, SKUs, categories, or regions (commonly examined via Pareto top-N share analysis). High concentration amplifies revenue volatility whenever a major account changes purchasing cadence.

## Business Interpretation

- If a single daily or monthly sales spike traces back to one enterprise customer ordering high-value `Technology` or `Furniture` items (`order_count` remains normal while `sales` surges), that spike reflects healthy B2B concentration rather than a data error.
- Diversified growth across repeat customers (`781` repeat buyers across `4` years) and broad categories reduces single-account fragility.
