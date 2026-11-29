---
document_id: forecast_time_series_prep
title: Chronological Time-Series Preparation and Scaling Rules
category: forecasting
source_type: verified_project_knowledge
source_path: rag/knowledge_base/forecasting/forecast_01_time_series_preparation.md
description: Leakage-free daily/weekly/monthly preparation, bisection extraction, and train-only MinMax scaling.
version: "1.0"
kpis: [total_revenue, total_profit]
tables: [orders, order_items]
methods: [chronological_split, causal_lags, minmax_scaler]
limitations: "Monthly series has only n=48 observations; daily queries >1,000 rows require date-range bisection."
---

# Leakage-Free Time-Series Pipeline

Before training forecasting or anomaly detection models, historical sales data from SQLite is transformed chronologically without random shuffling. Because `DatabaseService` clamps queries at `SQL_MAX_ROWS = 1000` across `1,237` transaction days, `extract_daily_series` uses recursive date bisection and sums unrounded floats to reconcile exactly to `$2,297,200.86` sales and `$286,397.02` profit.

## Chronological Partitioning and Scaling

- **Monthly Split (`48` months):** Train `2014-01..2015-12` (`24` months), Validation `2016-01..2016-12` (`12` months), Test `2017-01..2017-12` (`12` months).
- **Training-Only `MinMaxScaler`:** Fitted exclusively on `2014–2015` (`data_min=$4,519.892`, `data_max=$81,777.3508`). Because `2017-11` (`$118,447.82`) exceeds the training ceiling, scaled test values intentionally exceed `1.0`, confirming zero test leakage.
