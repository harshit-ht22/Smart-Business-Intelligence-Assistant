---
document_id: anomaly_precision_recall_f1
title: Precision, Recall, F1-Score, ROC-AUC, and PR-AUC Explained
category: anomaly_detection
source_type: business_knowledge
source_path: rag/knowledge_base/anomaly_detection/anomaly_05_precision_recall_f1_metrics.md
description: Classification definitions, imbalanced anomaly interpretation, and why PR-AUC complements ROC-AUC.
version: "1.0"
methods: [precision, recall, f1, roc_auc, pr_auc]
limitations: "Under strong class imbalance (~8% anomalies), overall accuracy misleads; examine PR-AUC and FPR."
---

# Classification Evaluation Metrics

Anomaly detection produces binary predictions compared against labels via the confusion matrix (`TP`, `FP`, `TN`, `FN`):
- **Precision (`TP / (TP + FP)`):** Reliability of raised alerts—how many flagged anomalies are truly positives. High precision reduces analyst alert fatigue (`robust_rolling_zscore` achieved `0.8095` on `seed=202`).
- **Recall (`TP / (TP + FN)`):** Coverage—what fraction of actual anomalies were caught (`cnn_autoencoder` led with `0.6207` on `seed=202`).
- **F1-Score (`2 * P * R / (P + R)`):** Harmonic mean balancing precision and recall.
- **PR-AUC vs ROC-AUC:** Because true negatives (`TN ~ 300+`) dominate daily data, Precision-Recall AUC focuses directly on minority anomaly quality.
