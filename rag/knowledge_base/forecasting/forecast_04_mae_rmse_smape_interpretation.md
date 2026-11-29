---
document_id: forecast_error_metrics
title: MAE, RMSE, sMAPE, and Safe MAPE Metric Interpretation
category: forecasting
source_type: business_knowledge
source_path: rag/knowledge_base/forecasting/forecast_04_mae_rmse_smape_interpretation.md
description: Definitions, mathematical formulas, zero-denominator rules, and avoiding fake accuracy percentages.
version: "1.0"
methods: [mae, rmse, smape, mape]
limitations: "Never report (100 - MAPE) as classification accuracy; regression errors measure dollar/relative spread."
---

# Regression Error Metrics Explained

All forecasting metrics must be evaluated **after inverse-scaling** predictions back into original USD sales units:

1. **MAE (Mean Absolute Error):** $\frac{1}{n}\sum |y_t - \hat{y}_t|$. Average absolute dollar miss per month; treats all errors linearly and is used as the primary model-selection criterion (`$15,467.89` for `seasonal_naive`).
2. **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{n}\sum (y_t - \hat{y}_t)^2}$. Penalizes large outlier misses (such as Q4 holiday peaks) disproportionately more than MAE (`$18,985.70` vs `$28,778.11` for LSTM).
3. **sMAPE (Symmetric Mean Absolute Percentage Error):** $\frac{100}{n}\sum \frac{|y_t - \hat{y}_t|}{(|y_t| + |\hat{y}_t|)/2}$ (bounds errors symmetrically `0%–200%` and returns `0.0` safely when both actual and prediction equal zero).
4. **MAPE:** Undefined (`None`) if any actual target equals zero. Never present `100 - MAPE` as model accuracy.
