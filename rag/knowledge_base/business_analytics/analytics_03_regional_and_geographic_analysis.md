---
document_id: analytics_regional_performance
title: Regional and Geographic Sales Analysis
category: business_analytics
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_03_regional_and_geographic_analysis.md
description: Regional benchmarks across West, East, Central, and South plus city-key disambiguation rules.
version: "1.0"
kpis: [total_revenue, total_profit, profit_margin_pct]
tables: [locations, orders, order_items]
limitations: "City analysis must group by composite (city, state, region) to prevent merging identically named US cities."
---

# Geographic Performance Dimensions

The `locations` table organizes `632` unique US delivery destinations across four regions (`West`, `East`, `Central`, `South`), states, and cities. Geographic segmentation exposes shipping-tier differences, regional discounting habits, and state-level profitability gaps.

## Verified Regional Facts and Disambiguation Rules

- **West Region:** Verified top profit performer with `$108,418.45` profit (`14.94%` margin); combined `2017 + Technology + West` generated `$95,959.15` revenue and `$18,983.80` profit (`19.78%` margin, `177` orders).
- **City Collision Prevention:** US states share identical city names (such as `Springfield` or `Columbus`). Geographic analytics must group cities strictly by composite `(locations.city, locations.state, locations.region)` rather than `city` alone.
- **Postal Code Integrity:** East Coast 4-digit and 5-digit leading-zero postal codes (e.g., `05408`) are preserved as SQLite `TEXT`.
