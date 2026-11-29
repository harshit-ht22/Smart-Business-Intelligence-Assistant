# Phase 11: 1D-CNN Autoencoder Anomaly Detection & Baseline Comparison

## 1. Architecture Overview

Phase 11 builds a causal, leakage-free daily business anomaly detection engine (`services/anomaly_detection/`) combining a compact **1D-CNN Autoencoder** (`TensorFlow 2.21.0 / Keras 3.15.1`) with **three causal statistical baselines**, evaluated fairly against independently seeded synthetic perturbations (`2017`) after validation-only calibration (`2016`).

```mermaid
flowchart TD
    DAILY["Phase 9 Daily Series (1,458 days: 2014-01-03..2017-12-30)"] --> SPLIT["Chronological Split (preprocessing.py): 728 Train / 366 Val / 364 Test"]
    SPLIT --> |"Train 2014-2015 Only"| FIT["Fit Raw vs Log1p MinMaxScaler & DoW Median Profile"]
    SPLIT --> |"2016 Copy (seed=101)"| VALSYN["Inject Validation Synthetic Events (synthetic_anomalies.py)"]
    FIT & VALSYN --> TRAIN["Train & Select Compact 1D-CNN Candidates (trainer.py / cnn_model.py)"]
    FIT & VALSYN --> CAL["Calibrate Baselines & Freeze All Thresholds (scoring.py / evaluation.py)"]
    SPLIT --> |"2017 Copies (seeds 202, 303, 404)"| TESTSYN["Independent Synthetic Test Scenarios"]
    TRAIN & CAL & TESTSYN --> EVAL["Unseen Test Evaluation & Multi-Seed Variability (evaluate_anomaly_detector.py)"]
    DAILY --> |"Original Unmodified History"| HIST["Flag Potential Historical Anomalies (Requires Phase 13 Investigation)"]
    EVAL & HIST --> SVC["AnomalyDetectionService (service.py)"]
    SVC --> |"Offline & Gemini-free"| NEXT["Phase 13 Root-Cause Investigator & Phase 15 Streamlit UI"]
```

---

## 2. Why 1D-CNN Autoencoder Was Selected

1D Convolutional Autoencoders slide shared temporal filters across contiguous `14-day` windows (`(14, 1)` -> `MaxPooling1D(2)` -> bottleneck -> `UpSampling1D(2)` -> `(14, 1)`), learning common multi-day demand shapes in the unlabelled reference period (`2014–2015`) without requiring supervised anomaly labels during training.

### Selected Undercomplete Architecture (`cnn_raw_f8_b1_mse`, 114 Trainable Parameters)

```mermaid
flowchart LR
    IN["Input: daily_window_input (batch, 14, 1)"] --> C1["Conv1D: enc_conv1 (8 filters, k=3, ReLU) -> (batch, 14, 8) | 32 params"]
    C1 --> P1["MaxPooling1D: enc_pool (pool=2) -> (batch, 7, 8)"]
    P1 --> BN["Bottleneck Conv1D: bottleneck_conv (1 filter, k=3, ReLU) -> (batch, 7, 1) | 25 params"]
    BN --> UP["UpSampling1D: dec_upsample (size=2) -> (batch, 14, 1)"]
    UP --> C2["Conv1D: dec_conv1 (8 filters, k=3, ReLU) -> (batch, 14, 8) | 32 params"]
    C2 --> OUT["Conv1D: reconstruction_output (1 filter, k=3, linear) -> (batch, 14, 1) | 25 params"]
```

- **Why Undercomplete Bottleneck Matters:** Compressing `14` timesteps into `7 x 1 = 7` latent bottleneck scalars (`filters_2 = 1`, total `114` trainable parameters) prevents trivial identity pass-through and forces the encoder to learn structural patterns before reconstructing.
- **Comparison (`raw` vs `log1p`) Strictly on Train + Validation:** Although `log1p` spread skewed lower daily sales (`$0`–`$575` median), `cnn_raw_f8_b1_mse` produced higher `2016` validation F1 (`0.5195` vs `0.2157–0.2628`) and PR-AUC (`0.4578` vs `0.0910–0.1126`) because magnitude-sensitive squared error strongly penalizes high-dollar deviations.
- **Zero-Sales Days & Weekly Seasonality Effect:** Daily data contains `221` zero-transaction days (`133` in training) and steep day-of-week skew (Wednesday mean `$423.35` / median `$23.97` vs Monday `$2,062.20` / `$1,039.77`). Unadjusted rolling variance spikes around quiet Wednesdays, whereas MAD can equal zero when short windows contain frequent zeros.

---

## 3. Statistical Baselines (`baselines.py`)

All baselines score day $t$ using **strictly causal historical reference window** $[t - W, \dots, t - 1]$ (`window_size = 28` selected on 2016 validation), never including $y_t$ in its own statistics:

1. **Rolling Z-Score (`rolling_zscore`):** $z_t = \frac{|y_t - \mu_{t-W:t-1}|}{\sigma_{t-W:t-1}}$ (zero-variance guarded).
2. **Robust Rolling Z-Score (`robust_rolling_zscore`):** $z^{\text{rob}}_t = \frac{|y_t - \text{median}_{t-W:t-1}|}{1.4826 \times \text{MAD}_{t-W:t-1}}$ with fallback to $1.2533 \times \text{mean}(|y - \text{median}|)$ when $\text{MAD} = 0$.
3. **Seasonal Residual Z-Score (`seasonal_residual_zscore`):** Subtracts training day-of-week median profile (`dow_median_profile` from `2014–2015` only) first, $r_t = y_t - \text{med}_{\text{dow}(t)}$, then applies robust rolling Z-scoring on residuals.

---

## 4. Causal Reconstruction Error & Threshold Calibration (`scoring.py`)

- **Causal Endpoint Reconstruction Error:** For trailing window $W_d = [x_{d-13}, \dots, x_d]$ reconstructed as $\hat{W}_d$, the operational point-level anomaly score for date $d$ is:
  $$\text{score}(d) = \left(x_d - \hat{x}_d[-1]\right)^2$$
  while `window_mse` ($\frac{1}{14}\sum_{k=0}^{13}(x_{d-13+k} - \hat{x}_d[k])^2$) is logged separately. Using the causal window endpoint prevents past spikes at $d-1 \dots d-13$ from echoing across all 14 trailing days.
- **Threshold Strategies Compared (Train + 2016 Validation Only):**
  - `train_p95`: `0.015862`
  - `train_p99`: `0.048800`
  - `train_robust_mad_3sigma`: `0.002531`
  - `val_f1_optimal` **(Frozen Prior to Test)**: **`0.013993`** (maximizes 2016 validation F1 `= 0.5195`)
- **Severity Indicators:** Score ratio $r = \text{score} / \text{threshold}$ maps cleanly to `normal` ($r < 1$), `low` ($1 \le r < 1.5$), `medium` ($1.5 \le r < 2.5$), and `high` ($r \ge 2.5$) — score-based tiers, **not** verified financial impact.

---

## 5. Synthetic Anomaly Strategy & Leakage Prevention

- **Training Integrity:** `2014-01-03..2015-12-31` (`728` days -> `715` training windows) receives **zero** synthetic anomalies and treats historical observations strictly as an unlabelled reference distribution (unknown natural anomalies may still exist in training data).
- **Independent Synthetic Scenarios:** `validation_synthetic` (`2016`, `seed = 101`, `30` injected days) and three test scenarios (`seed = 202` primary `29` days, `seed = 303` `28` days, `seed = 404` `30` days) inject non-overlapping perturbations across all 5 categories (`positive_spike`, `negative_drop`, `upward_shift`, `downward_shift`, `abnormal_volatility`) at `moderate` and `strong` magnitudes into **copies only**, keeping raw sales non-negative and unchanged rows unlabelled.
- **Crucial Limitation of Synthetic Labels:** Unlabelled (`0`) days are **not verified negative examples**; natural business anomalies occurring in `2017` lower apparent precision when detectors legitimately flag unusual unlabelled real days.

---

## 6. Actual Training Results (2014–2015 Train, 2016 Validation)

| Candidate | Transform | Params | Epochs (Best) | Final Train Loss | Best Val Loss | Val ROC-AUC | Val PR-AUC | Val F1 | Duration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`cnn_raw_f8_b1_mse` (selected)** | **`raw`** | **`114`** | **`100` (`100`)** | **`0.002480`** | **`0.003311`** | **`0.7896`** | **`0.4578`** | **`0.5195`** | **`18.177s`** |
| `cnn_log1p_f8_b1_mse` | `log1p` | `114` | `100` (`100`) | `0.039087` | `0.032515` | `0.5548` | `0.0910` | `0.2157` | `18.26s` |
| `cnn_log1p_f16_b1_mse` | `log1p` | `226` | `100` (`100`) | `0.030016` | `0.019328` | `0.6040` | `0.1126` | `0.2628` | `19.64s` |
| `cnn_log1p_f8_b1_huber` | `log1p` | `114` | `100` (`100`) | `0.019500` | `0.016216` | `0.5542` | `0.0908` | `0.2178` | `17.19s` |

*(Total 4-candidate tuning time: `73.267s`; selected model duration: `18.177s` on CPU.)*

---

## 7. Baseline vs. CNN Evaluation Results (Unseen 2017 Synthetic Test)

### Primary Scenario (`test_mixed_seed_202`, `364` Days, `29` Injected Positive Days, All Labels Synthetic)

| Model | Val F1 (2016) | Test Prec | Test Rec | Test F1 | Test FPR | ROC-AUC | PR-AUC | Event Recall | Confusion `(TP / FP / TN / FN)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`cnn_autoencoder` (Val-Selected)** | **`0.5195`** | `0.3333` | **`0.6207`** | `0.4337` | `0.1075` | `0.7474` | `0.4245` | `0.6154` | `18 / 36 / 299 / 11` |
| `seasonal_residual_zscore` (`w=28`) | `0.4667` | `0.7391` | `0.5862` | `0.6538` | `0.0179` | `0.8133` | `0.5320` | `0.6154` | `17 / 6 / 329 / 12` |
| `rolling_zscore` (`w=28`) | `0.4407` | `0.5862` | `0.5862` | `0.5862` | `0.0358` | **`0.8557`** | `0.5248` | `0.6154` | `17 / 12 / 323 / 12` |
| **`robust_rolling_zscore`** (`w=28`) | `0.4308` | **`0.8095`** | `0.5862` | **`0.6800`** | **`0.0119`** | `0.7556` | **`0.5498`** | `0.6154` | `17 / 4 / 331 / 12` |

### Multi-Seed Variability Across 3 Independent Test Seeds (`202`, `303`, `404`)

| Model | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | PR-AUC (Mean ± Std) |
| --- | --- | --- | --- | --- | --- |
| `robust_rolling_zscore` | `0.7254 ± 0.0747` | `0.4954 ± 0.0932` | **`0.5878 ± 0.0901`** | `0.7740 ± 0.0161` | **`0.5072 ± 0.0396`** |
| `seasonal_residual_zscore` | `0.7152 ± 0.0281` | `0.4946 ± 0.0808` | `0.5832 ± 0.0635` | `0.7965 ± 0.0276` | `0.4965 ± 0.0441` |
| `rolling_zscore` | `0.5411 ± 0.0391` | `0.5176 ± 0.0617` | `0.5288 ± 0.0505` | **`0.8249 ± 0.0286`** | `0.4540 ± 0.0662` |
| `cnn_autoencoder` | `0.3347 ± 0.0263` | **`0.5982 ± 0.0281`** | `0.4290 ± 0.0270` | `0.7601 ± 0.0212` | `0.4581 ± 0.0403` |

### Honest Assessment of Recommended vs. Statistical Models
- **Validation-Selected Model:** `cnn_autoencoder` was chosen strictly because it achieved highest **2016 validation F1 (`0.5195`)** without peeking at 2017 test results.
- **Honest Unseen Test Finding:** On unseen `2017` test runs, `cnn_autoencoder` delivered the highest **recall (`0.6207` on `seed=202`, `0.5982 ± 0.0281` multi-seed)** and led `abnormal_volatility` detection (`7/9 = 77.78%`), **however** `robust_rolling_zscore` (`0.6800` Test F1) and `seasonal_residual_zscore` (`0.6538` Test F1) achieved substantially higher Precision and F1 with far fewer false positives (`4–6` vs `36`) because rolling windows dynamically adapt to `2017`'s higher ~20% sales level whereas the static `2014–2015` CNN scaler does not.
- Notice also that **all four** univariate detectors miss `negative_drop` and `downward_shift` days (`0.0000` recall) when baseline daily sales naturally fluctuate near zero (`221` zero days).

---

## 8. Potential Historical Anomalies (Unmodified Data, Unverified)

Running the frozen detectors on original `2014–2017` daily sales flagged `110` dates under `cnn_autoencoder` (and `41` high-spike outliers under `seasonal_residual_zscore`, top overlap shown below). These are **statistically unusual potential anomalies requiring Phase 13 investigation**, NOT confirmed fraud or errors:

- `2014-03-18`: Sales `$28,106.72` (CNN score `0.678313`, `high`, `high_spike`; Seasonal Z `40.310`)
- `2016-10-02`: Sales `$18,452.97` (CNN score `0.276317`, `high`, `high_spike`)
- `2017-03-23`: Sales `$14,816.07` (CNN score `0.172599`, `high`, `high_spike`; Seasonal Z `17.285`)
- `2017-10-22`: Sales `$15,158.88` (CNN score `0.168824`, `high`, `high_spike`)
- `2014-09-08`: Sales `$14,228.43` (CNN score `0.145917`, `high`, `high_spike`; Seasonal Z `19.792`)

---

## 9. Generated Charts & Artifacts

- `data/processed/charts/anomaly_daily_historical_candidates.png`
- `data/processed/charts/anomaly_synthetic_examples.png`
- `data/processed/charts/cnn_original_vs_reconstructed_windows.png`
- `data/processed/charts/cnn_training_loss.png`
- `data/processed/charts/anomaly_scores_and_thresholds.png`
- `data/processed/charts/anomaly_evaluation_comparison_cm_pr.png`

---

## 10. Integration Plan for Phases 13 & 15

- **Phase 13 (Root-Cause Investigator):** Calls `AnomalyDetectionService.get_anomaly_details(...)` to receive sorted `(order_date, actual_sales, anomaly_score, direction, severity)` records, then triggers validated read-only SQL drill-downs across `category`, `region`, `segment`, and `discount` around each flagged date.
- **Phase 15 (Streamlit Dashboard):** Allows switching interactively between `cnn_autoencoder`, `seasonal_residual_zscore`, `robust_rolling_zscore`, and `rolling_zscore` via `detect_anomalies(model_name=..., start_date=..., end_date=...)` with full prior context preserved and clear historical vs. synthetic disclaimers.
