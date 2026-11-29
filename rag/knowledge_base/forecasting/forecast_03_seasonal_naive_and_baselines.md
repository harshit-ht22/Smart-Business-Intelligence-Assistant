---
document_id: forecast_seasonal_naive_baselines
title: Seasonal Naive vs Statistical Baselines vs LSTM Comparison
category: forecasting
source_type: verified_project_knowledge
source_path: rag/knowledge_base/forecasting/forecast_03_seasonal_naive_and_baselines.md
description: Comparison of six causal forecasting baselines and why Seasonal Naive wins on small seasonal retail series.
version: "1.0"
methods: [seasonal_naive, naive, moving_average, simple_exponential_smoothing, linear_regression, lstm]
limitations: "Pure seasonal_naive repeats y[t-12] without adding year-over-year upward growth trend."
---

# Traditional Baselines Evaluated

Six strictly causal baselines were evaluated identically against the trained LSTM: `naive` ($y_{t-1}$), `seasonal_naive` ($y_{t-12}$), `moving_average_3`, `moving_average_6`, `simple_exponential_smoothing` ($\alpha = 0.1$ tuned strictly on 2016 validation), and OLS `linear_regression` on historical indices.

## Why Seasonal Naive Outperformed LSTM

Monthly Superstore sales display high annual autocorrelation (`lag_12 = 0.8469`). Because `lookback = 6` months inside a compact LSTM cannot directly inspect `t - 12`, and `18` training sequences are too few to learn complex calendar cycles, **`seasonal_naive`** won both `2016` validation (`MAE = $12,519.92`) and unseen `2017` test (`MAE = $15,467.89`, `RMSE = $18,985.70`, `sMAPE = 28.77%`). Consistent with empirical ML practice, `seasonal_naive` is selected as the recommended forecaster while keeping `lstm_sales.keras` available for side-by-side comparison.
