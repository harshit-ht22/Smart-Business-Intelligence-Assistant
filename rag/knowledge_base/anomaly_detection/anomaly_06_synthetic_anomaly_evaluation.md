---
document_id: anomaly_synthetic_evaluation_limits
title: Synthetic Anomaly Evaluation Strategy and Ground-Truth Limitations
category: anomaly_detection
source_type: model_limitations
source_path: rag/knowledge_base/anomaly_detection/anomaly_06_synthetic_anomaly_evaluation.md
description: Independent seeded test scenarios, negative-drop difficulty near zero days, and why synthetic accuracy is not proven real-world accuracy.
version: "1.0"
methods: [synthetic_anomalies]
limitations: "Synthetic benchmark scores apply solely to artificial test perturbations; unlabelled days may contain unknown real anomalies."
---

# Why Synthetic Anomalies Are Used and Their Boundaries

Because Sample Superstore has zero ground-truth anomaly labels, `2016` (`seed=101`) and `2017` (`seeds 202, 303, 404`) copies receive non-overlapping synthetic perturbations (`positive_spike`, `negative_drop`, `upward_shift`, `downward_shift`, `abnormal_volatility`) while preserving untouched raw files.

## Critical Evaluation Limitations

1. **Unlabelled Days Are Not Verified Negatives:** Some apparent false positives may represent genuine unlabelled historical spikes in `2017`.
2. **Zero-Sales Days Hide Drops:** With `221` natural `$0` sales days, univariate detectors recorded `0.0000` recall on synthetic `negative_drop` and `downward_shift` events.
3. **Never Claim Real-World Accuracy:** Synthetic precision/recall only verify behavior on defined artificial perturbations.
