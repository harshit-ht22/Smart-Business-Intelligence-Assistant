---
document_id: anomaly_false_positives_and_candidates
title: Interpreting False Positives and Potential Historical Anomalies
category: anomaly_detection
source_type: model_limitations
source_path: rag/knowledge_base/anomaly_detection/anomaly_07_false_positives_and_potential_candidates.md
description: Why static CNN scaling yields higher false positives under revenue growth and how historical flags must be treated.
version: "1.0"
methods: [cnn_autoencoder, robust_rolling_zscore]
limitations: "Historical detections like 2014-03-18 ($28,106.72) are unverified candidates, never confirmed errors or fraud."
---

# Static Scaler Drift vs Adaptive Baselines

While `cnn_autoencoder` led `2016` validation (`F1 = 0.5195`), on unseen `2017` test runs it generated `36` false positives (`Precision = 0.3333`) compared to `4` for `robust_rolling_zscore` (`Precision = 0.8095`). Because `2017` daily sales expanded ~20% above the `2014–2015` `MinMaxScaler` fit ceiling, normal high-revenue `2017` days raised static CNN reconstruction errors, whereas rolling baselines adapted locally.

## Rules for Historical Candidate Alerts

Scanning unmodified `2014–2017` sales flagged `110` candidate dates under `cnn_autoencoder` (e.g., `2014-03-18` `$28,106.72`, `2016-10-02` `$18,452.97`). Always classify these strictly as **potential anomalies requiring Phase 13 SQL root-cause verification**, never as confirmed fraud or system errors.
