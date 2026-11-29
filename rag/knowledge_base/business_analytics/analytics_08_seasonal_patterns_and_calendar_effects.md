---
document_id: analytics_seasonal_calendar_effects
title: Monthly Q4 Seasonality, Weekday Skew, and Zero-Sales Days
category: business_analytics
source_type: verified_project_knowledge
source_path: rag/knowledge_base/business_analytics/analytics_08_seasonal_patterns_and_calendar_effects.md
description: Documented annual Q4 sales surges, Wednesday operational lows, and 221 zero-order days in Superstore.
version: "1.0"
kpis: [total_revenue]
tables: [orders, order_items]
limitations: "Zero-transaction days are non-order calendar days; ignoring weekday cycles inflates false-alarm rates."
---

# Verified Multi-Scale Calendar Patterns

Sample Superstore exhibits strong seasonality at both **monthly** and **day-of-week** resolutions:

1. **Annual Q4 Surge (48 Months):**
   - Four-year monthly averages climb from Q1 (`$29,973.46`, with February lowest at `$14,937.81` average) to Q4 (`$73,173.13`, with November peaking at `$88,115.27` average).
   - Monthly `lag_12` autocorrelation is **`0.8469`**, confirming strong year-over-year cyclical repetition.

2. **Daily Zero Days and Weekday Skew (1,458 Calendar Days):**
   - `221` of `1,458` calendar days (`133` in 2014–2015 train) recorded `$0.00` sales (`has_transactions = False`).
   - Mean daily sales vary sharply by weekday: **Wednesday (`$423.35` mean, `$23.97` median)** vs **Monday (`$2,062.20` mean, `$1,039.77` median)** and **Friday (`$2,046.37` mean)**.
