---
document_id: forecast_evaluation_protocols
title: Rolling One-Step vs Fixed-Origin Recursive Evaluation Protocols
category: forecasting
source_type: analytical_procedure
source_path: rag/knowledge_base/forecasting/forecast_05_rolling_vs_recursive_protocols.md
description: Difference between rolling single-step forecasting and recursive multi-step rollouts without future leakage.
version: "1.0"
methods: [rolling_one_step, fixed_recursive_3m]
limitations: "Multi-step recursive forecasts accumulate compounding error across horizon steps."
---

# Two Complementary Evaluation Protocols

Evaluating only one-step forecasts can hide multi-horizon drift. Phase 10 therefore evaluates every baseline and LSTM under two strict zero-leakage protocols on `2017`:

1. **Primary Protocol (`rolling_one_step`):** Predicts each of the `12` test months (`2017-01..2017-12`) using only observed actuals strictly prior to `t` (`[0 .. t-1]`). Prior test months enter as causal history once observed, without any weight refitting or hyperparameter tuning.
2. **Secondary Protocol (`fixed_recursive_3m`):** Freezes at four quarterly origins (`2016-12`, `2017-03`, `2017-06`, `2017-09`) and rolls forward `3` months using its own predicted outputs for steps `h = 2, 3`, mirroring real multi-month forecasting where future actuals do not exist. Under recursive `3M` rollout, `seasonal_naive` holds `MAE $15,467.89` while `lstm` records `$21,066.61`.
