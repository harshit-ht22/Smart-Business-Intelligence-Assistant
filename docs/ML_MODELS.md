# Consolidated Machine Learning Documentation (`ML_MODELS.md`)

This document consolidates **Forecasting** (Phases 9–10) and **Anomaly Detection** (Phase 11) with full adherence to algorithmic honesty: simple causal baselines outperformed deep learning models on both unseen `2017` forecasting error and `2017` synthetic anomaly F1/precision, and all findings are preserved unmodified.

---

## 1. Forecasting Subsystem (`services/forecasting/`)

### 1.1 Time-Series Preparation (`prepare_time_series.py`)
- **Aggregations Built from Read-Only SQLite:**
  - `daily_business_series.csv`: `(1,458, 7)` continuous dates (`2014-01-03` to `2017-12-30`; `1,237` order days + `221` zero-order days filled with `0.0` without future interpolation). Recursive date bisection prevents `SQL_MAX_ROWS=1000` truncation.
  - `weekly_business_series.csv`: `(209, 11)` including `2` partial `<7`-day boundary weeks.
  - `monthly_business_series.csv`: `(48, 22)` covering `2014-01`..`2017-12` (`sales=$2,297,200.86`, `profit=$286,397.02`).
- **Strictly Chronological Split (Zero Shuffling / Zero Leakage):**
  - **Train:** `2014-01`..`2015-12` (`24` months -> `18` supervised windows at `lookback=6`).
  - **Validation:** `2016-01`..`2016-12` (`12` months).
  - **Test:** `2017-01`..`2017-12` (`12` months).
- **Train-Only Scaling:** `MinMaxScaler([0, 1])` fitted strictly on `2014–2015` train sales (`data_min = $4,519.892`, `data_max = $81,777.3508`).

### 1.2 LSTM Architecture & Candidate Experiments (`models/forecasting/lstm_sales.keras`)
- Selected config `lstm_lb6_u8` (`lookback=6`, `LSTM(8)` with `320` params + `Dense(1)` with `9` params = **`329` trainable parameters**; `batch_size=4`, `lr=0.001`, MSE loss, `seed=42`, `100` epochs in `8.919s` CPU, `31.786s` across 4 candidates).
- Baselines evaluated: `naive`, `seasonal_naive`, `moving_average_3`, `moving_average_6`, `simple_exponential_smoothing` (`alpha=0.1` validation-tuned), `linear_regression`.

### 1.3 Chronological Backtest Results (Rolling 1-Step & Fixed Recursive 3M)

| Model | 2016 Val MAE | 2017 Rolling Test MAE | 2017 Rolling Test RMSE | Rolling sMAPE | Rolling MAPE | Fixed 3M Test MAE |
|---|---:|---:|---:|---:|---:|---:|
| **`seasonal_naive` (Recommended)** | **`$12,519.92`** | **`$15,467.89`** | **`$18,985.70`** | **`28.77%`** | **`24.52%`** | **`$15,467.89`** |
| `moving_average_3` | `$20,324.02` | `$18,787.40` | `$25,181.42` | `30.67%` | `43.04%` | `$22,166.75` |
| `linear_regression` | `$18,877.74` | `$19,432.62` | `$24,658.05` | `32.79%` | `40.47%` | `$20,689.17` |
| `simple_exponential_smoothing` | `$18,237.46` | `$19,836.55` | `$25,865.89` | `33.52%` | `36.37%` | `$20,510.88` |
| `moving_average_6` | `$17,723.88` | `$21,138.04` | `$26,827.71` | `35.84%` | `44.17%` | `$24,546.78` |
| **`lstm` (`329` params)** | `$18,603.28` | **`$21,434.01`** | **`$28,778.11`** | `36.17%` | `37.62%` | `$21,066.61` |
| `naive` | `$19,996.21` | `$24,148.23` | `$28,048.46` | `41.63%` | `46.66%` | `$25,679.55` |

### 1.4 Why `Seasonal Naive` Outperformed `LSTM`
1. Only `24` monthly training samples (`18` windows) exist — too small for sequence neural networks to learn complex seasonality stably.
2. Superstore sales exhibit strong Q4 `t - 12` annual holiday seasonality (`lag_12 r = 0.8469`); `lookback=6` cannot directly see `t - 12`, whereas `seasonal_naive` repeats the exact prior-year month.
3. Post-2017 projections carry no calibrated prediction intervals and remain hypothetical dataset projections.

---

## 2. Anomaly Detection Subsystem (`services/anomaly_detection/`)

### 2.1 Daily Causal Windows & Undercomplete 1D-CNN Architecture
- **Split:** Train `2014-01-03..2015-12-31` (`728` days -> `715` windows), Validation `2016-01-01..2016-12-31` (`366` days), Test `2017-01-01..2017-12-30` (`364` days). Each causal window covers `[t-13 .. t]` (`(14, 1)` shape, zero future lookahead).
- **1D-CNN Autoencoder (`cnn_raw_f8_b1_mse`, `114` params):** `Conv1D(8, k=3)` -> `MaxPooling1D(2)` -> `Conv1D(1, k=3)` latent `(7, 1)` -> `UpSampling1D(2)` -> `Conv1D(8, k=3)` -> `Conv1D(1, k=3)` linear output. Anomaly score = target-day squared reconstruction error.
- **Baselines (`w=28` trailing historical windows):** `rolling_zscore`, `robust_rolling_zscore` (median/MAD), `seasonal_residual_zscore`.

### 2.2 Synthetic Anomaly Injection & Frozen Threshold Calibration
- Superstore contains **zero native fraud/anomaly labels**. Perturbations (`positive_spike`, `negative_drop`, `upward_shift`, `downward_shift`, `abnormal_volatility`) were injected synthetically into copies of Validation (`seed=101`, `30` days) and Test (`seeds=[202, 303, 404]`).
- Thresholds were frozen strictly on `2016` validation F1 (`cnn_autoencoder` selected at `0.013993`, Val F1 `0.5195`; `robust_rolling_zscore = 5.435417`; `seasonal_residual_zscore = 5.783467`; `rolling_zscore = 1.771016`).

### 2.3 Synthetic Evaluation & Honest Findings (`2017`, `seed=202`, `n=364`, `29` Synthetic Anomalies)

| Detector | Precision | Recall | F1-Score | FPR | ROC-AUC | PR-AUC | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---|
| **`cnn_autoencoder` (Val-Selected)** | `0.3333` | **`0.6207`** | `0.4337` | `0.1075` | `0.7474` | `0.4245` | `18 / 36 / 299 / 11` |
| `robust_rolling_zscore` | **`0.8095`** | `0.5862` | **`0.6800`** | **`0.0119`** | `0.7556` | **`0.5498`** | `17 / 4 / 331 / 12` |
| `seasonal_residual_zscore` | `0.7391` | `0.5862` | `0.6538` | `0.0179` | `0.8133` | `0.5320` | `17 / 6 / 329 / 12` |
| `rolling_zscore` | `0.5862` | `0.5862` | `0.5862` | `0.0358` | **`0.8557`** | `0.5248` | `17 / 12 / 323 / 12` |

- **Multi-seed (`[202, 303, 404]`):** `robust_rolling_zscore` achieved mean F1 `0.5878 +/- 0.0901` vs `cnn_autoencoder` `0.4290 +/- 0.0270`.
- **Zero Drop Recall Limitation:** All 4 univariate models scored **`0.0` recall on `negative_drop` and `downward_shift`** because `221` natural zero-order days already fall at `$0`.
- **Historical Scan:** `cnn_autoencoder` flags **`110` unverified historical candidate dates** across `2014–2017` — strictly analytical candidates for Phase 13 Root Cause Investigation, **never confirmed fraud or errors**.
