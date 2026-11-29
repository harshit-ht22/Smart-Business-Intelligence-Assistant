---
document_id: anomaly_reconstruction_and_thresholds
title: Causal Reconstruction Error, Threshold Calibration, and Severity Tiers
category: anomaly_detection
source_type: analytical_procedure
source_path: rag/knowledge_base/anomaly_detection/anomaly_04_threshold_calibration_and_severity.md
description: Endpoint reconstruction error formula, validation-only threshold freezing, and score-based severity.
version: "1.0"
methods: [cnn_autoencoder, threshold_calibration]
limitations: "Severity labels (low/medium/high) indicate score-to-threshold ratios, not verified financial impact."
---

# Causal Endpoint Reconstruction Score

Given trailing window $W_d = [x_{d-13}, \dots, x_d]$ and reconstruction $\hat{W}_d$, point-level operational scoring uses the causal endpoint squared error $\left(x_d - \hat{x}_d[-1]\right)^2$ at date $d$ rather than averaging all 14 days, preventing one historical spike from echoing across two weeks of false alarms.

## Threshold Calibration Without Test Leakage

Thresholds are tuned strictly on `2014–2015` train errors and `2016` synthetic validation (`val_f1_optimal = 0.013993`, `Val F1 = 0.5195`; vs `train_p95 = 0.015862`, `train_p99 = 0.048800`), then **frozen prior to `2017` test evaluation**. Severity (`normal < 1x`, `low 1-1.5x`, `medium 1.5-2.5x`, `high >= 2.5x` threshold) is strictly a score ratio.
