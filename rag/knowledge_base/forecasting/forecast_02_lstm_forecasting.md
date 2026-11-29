---
document_id: forecast_lstm_model
title: Compact Univariate LSTM Forecasting Architecture and Behavior
category: forecasting
source_type: verified_project_knowledge
source_path: rag/knowledge_base/forecasting/forecast_02_lstm_forecasting.md
description: Compact LSTM(8) design, lookback selection, and observed performance on Superstore monthly data.
version: "1.0"
methods: [lstm, adam, early_stopping]
limitations: "With n=24 training months (18 windows at lookback=6), LSTM over-smooths Q4 holiday spikes."
---

# Why Compact LSTM Was Selected

Long Short-Term Memory (`LSTM`) networks capture sequential order dependencies across sliding `lookback` windows `(samples, lookback, 1)`. To minimize severe overfitting on `24` monthly training points, the deep learning architecture was intentionally kept minimal rather than deep:
- **Selected Candidate (`lstm_lb6_u8`):** `Input(6, 1) -> LSTM(8) -> Dense(1)` totaling **`329` trainable parameters**.
- **Training Guardrails:** `shuffle=False`, `Adam(lr=0.001)`, `MSE` loss on training-scaled `[0, 1]` targets, and `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)`.

## Observed Training and Test Results

Across `100` epochs (`8.919s` CPU training), `lstm_lb6_u8` achieved `2016` validation MAE `$18,603.28`. On unseen `2017` rolling 1-step evaluation, it recorded MAE `$21,434.01`, RMSE `$28,778.11`, and sMAPE `36.17%`, predicting smooth `$48k–$54k` monthly levels while under-predicting the `$118,447.82` November holiday peak.
