---
document_id: anomaly_cnn_autoencoder
title: Undercomplete 1D-CNN Autoencoder Architecture and Training
category: anomaly_detection
source_type: verified_project_knowledge
source_path: rag/knowledge_base/anomaly_detection/anomaly_03_cnn_autoencoder_architecture.md
description: Undercomplete (14 -> 7 -> 14) Conv1D Autoencoder design, parameter count, and causal scoring.
version: "1.0"
methods: [cnn_autoencoder, reconstruction_error]
limitations: "Trained on unlabelled 2014-2015 history which may contain unknown natural historical anomalies."
---

# Undercomplete Autoencoder Design

A 1D-CNN Autoencoder slides temporal `Conv1D` filters across `14`-day sales sequences (`(14, 1)`), compressing via `MaxPooling1D(2)` into an **undercomplete `7 x 1 = 7` bottleneck** (`< 14` inputs) before `UpSampling1D(2)` reconstructs `(14, 1)`. An undercomplete bottleneck prevents trivial identity pass-through so unfamiliar patterns produce higher reconstruction error.

## Selected Model and Raw vs log1p Findings

`cnn_raw_f8_b1_mse` (`114` trainable parameters, `raw` MinMax scaling fit on `2014–2015` only) won `2016` validation (`Val F1 = 0.5195`, `PR-AUC = 0.4578`, `18.177s` training over `100` epochs) over `log1p` candidates (`Val F1 = 0.2157–0.2628`).
