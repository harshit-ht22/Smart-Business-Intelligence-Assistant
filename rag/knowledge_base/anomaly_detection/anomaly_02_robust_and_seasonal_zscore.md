---
document_id: anomaly_robust_and_seasonal_zscore
title: Robust Median/MAD and Weekday Deseasonalized Z-Score Baselines
category: anomaly_detection
source_type: verified_project_knowledge
source_path: rag/knowledge_base/anomaly_detection/anomaly_02_robust_and_seasonal_zscore.md
description: How median/MAD and weekday median deseasonalization prevent false alarms and achieve highest test F1.
version: "1.0"
methods: [robust_rolling_zscore, seasonal_residual_zscore]
limitations: "High frequency of zero-sales days can yield zero MAD over short windows requiring mean-AD fallback."
---

# Robust and Seasonal Residual Detectors

Standard deviation inflates rapidly after one unusual holiday order (`window` masking). **Robust Rolling Z-Score** replaces mean/std with median and `1.4826 * MAD` (with clean fallback to `1.2533 * mean(|y - median|)` when frequent `$0` days yield `MAD = 0`).

**Seasonal Residual Z-Score** first subtracts the `2014–2015` training day-of-week median profile (since Wednesday averages `$423.35` vs Monday `$2,062.20`) before computing robust rolling Z-scores on residuals.

## Verified 2017 Synthetic Test Results

Both adaptive rolling baselines outperformed the static CNN on `2017` Test F1 and Precision:
- **`robust_rolling_zscore`:** Test F1 **`0.6800`**, Precision **`0.8095`**, PR-AUC **`0.5498`**, `TP=17, FP=4`
- **`seasonal_residual_zscore`:** Test F1 **`0.6538`**, Precision **`0.7391`**, ROC-AUC `0.8133`, `TP=17, FP=6`
