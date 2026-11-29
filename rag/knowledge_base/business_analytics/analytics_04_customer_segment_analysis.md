---
document_id: analytics_customer_segments
title: Customer Segment Performance and Purchasing Behavior
category: business_analytics
source_type: business_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_04_customer_segment_analysis.md
description: Segment comparison across Consumer, Corporate, and Home Office buyers plus retention metrics.
version: "1.0"
kpis: [unique_customers, repeat_customers, average_order_value]
tables: [customers, orders, order_items]
limitations: "Repeat rate over a 4-year horizon naturally approaches 98.49% and should be evaluated per filter window."
---

# Customer Segments in Superstore

The `customers` table classifies all `793` unique buyers into three mutually exclusive segments (`customers.segment`):
- **Consumer:** Retail individual buyers contributing the largest share of transaction count.
- **Corporate:** Business accounts ordering larger recurring office and technology replenishments.
- **Home Office:** Small-business buyers ordering periodic furniture and tech equipment.

## Segment Evaluation Rules

Evaluate each segment on four pillars: revenue share, net profit margin, Average Order Value (`SUM(sales) / COUNT(DISTINCT order_id)`), and repeat purchase rate (`COUNT(DISTINCT order_id) > 1` within the selected date range). High order volume in Consumer does not imply higher per-order margin than Corporate or Home Office.
