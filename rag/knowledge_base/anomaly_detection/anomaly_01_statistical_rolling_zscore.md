---
document_id: anomaly_rolling_zscore
title: Statistical Anomaly Detection and Rolling Z-Score Baseline
category: anomaly_detection
source_type: verified_project_knowledge
source_path: rag/knowledge_base/anomaly_detection/anomaly_01_statistical_rolling_zscore.md
description: Causal rolling Z-score formulation, target exclusion rule, and zero-variance safeguards.
version: "1.0"
methods: [rolling_zscore]
limitations: "Mean and standard deviation are sensitive to recent historical spikes inside the trailing window."
---

# Statistical Baseline Principles

Rolling Z-score compares day $t$ against a **strictly past reference window** $[t - W, \dots, t - 1]$ (`window_size = 28` days calibrated on 2016 validation). Target sales $y_t$ is strictly excluded from $\mu$ and $\sigma$ so an extreme spike cannot inflate its own denominator and mask itself:

$$z_t = \frac{|y_t - \mu_{t-W:t-1}|}{\sigma_{t-W:t-1}}$$

## Zero-Variance Guard and Benchmark Result

If $\sigma_{t-W:t-1} \le 10^{-9}$, the scorer safely returns `0.0` when $y_t$ equals $\mu$ or normalizes by `max(|mean|, 1.0)` instead of dividing by zero. On `2017` synthetic test `seed=202`, `rolling_zscore` (frozen threshold `1.771016`) scored Precision `0.5862`, Recall `0.5862`, F1 `0.5862`, and highest ROC-AUC (`0.8557`).
