# Phase 10: Forecasting Engine, LSTM Training & Baseline Comparison

## 1. Forecasting Engine Architecture

Phase 10 implements a reproducible, leakage-free univariate monthly sales forecasting engine (`services/forecasting/`) combining **six traditional forecasting baselines** with a **compact TensorFlow/Keras CPU LSTM**, evaluated fairly across identical validation (`2016`) and test (`2017`) targets.

```mermaid
flowchart TD
    ART["Phase 9 Artifacts: monthly_business_series.csv & train-only MinMaxScaler"] --> TRAINVAL["Drop Test Split (<= 2016-12) Before Tuning"]
    TRAINVAL --> SES["Tune SES Alpha on 2016 Val (baselines.py)"]
    TRAINVAL --> CAND["4 Compact LSTM Candidates (trainer.py / lstm_model.py)"]
    CAND --> |"shuffle=False, EarlyStopping(patience=15, restore_best_weights=True)"| KERAS["Saved Native Model: models/forecasting/lstm_sales.keras"]
    KERAS --> EVAL["Fair Two-Protocol Evaluator (evaluation.py)"]
    BASE["6 Causal Baselines (naive, seasonal_naive, MA3, MA6, SES, linear_reg)"] --> EVAL
    EVAL --> |"Primary Selection: Lowest 2016 Val MAE"| REC["Recommended Model: seasonal_naive"]
    EVAL --> METRICS["Saved Metrics & Test Tables (forecasting_metrics.json, CSVs, PNGs)"]
    KERAS & REC --> SVC["ForecastingService Facade (service.py / predictor.py)"]
    SVC --> |"Offline & Gemini-free"| UI["CLI Demo / Phase 14 Insights / Phase 15 Streamlit"]
```

### Module Inventory (`services/forecasting/` & Scripts)

| File | Role |
| --- | --- |
| `services/forecasting/models.py` | Immutable dataclasses (`LSTMHyperparams`, `EvaluationMetrics`, `TrainingCandidateResult`, `ForecastSeries`) |
| `services/forecasting/baselines.py` | Causal 1-step & recursive baselines (`naive`, `seasonal_naive`, `moving_average_3`, `moving_average_6`, `simple_exponential_smoothing`, `linear_regression`) + validation-only SES `alpha` tuning |
| `services/forecasting/lstm_model.py` | Seed management, compact `Input -> LSTM -> [Dropout] -> Dense(1)` Keras builder, parameter counting, and native `.keras` save/load |
| `services/forecasting/trainer.py` | Candidate training strictly on `2014-01..2015-12` train sequences and selection strictly by `2016` validation MAE |
| `services/forecasting/evaluation.py` | USD-scale `MAE`, `RMSE`, `sMAPE`, safe `MAPE`, rolling 1-step evaluator, fixed-origin recursive 3-month evaluator, and validation-only recommender |
| `services/forecasting/predictor.py` | Recursive future hypothetical projections (`1M`, `3M`, `6M` with explicit uncertainty warnings) beyond `2017-12` |
| `services/forecasting/service.py` | Reusable `ForecastingService` facade for historical series, inference, metadata, metrics, chart-ready DataFrames, and missing-model safety |
| `services/forecasting/visualization.py` | Matplotlib `Agg` generator for training curves, test actual-vs-predicted plots, and MAE/RMSE bar comparisons |
| `scripts/train_forecasting.py` | Artifact validator + validation-only model training CLI |
| `scripts/evaluate_forecasting.py` | Full two-protocol evaluation, CSV/JSON artifact export, and chart builder |
| `scripts/demo_forecasting.py` | End-to-end 10-point offline demonstration CLI |
| `tests/test_forecasting.py` | 25 isolated & integration tests covering formulas, leakage guards, serialization, service API, and DB integrity |

---

## 2. Why LSTM Was Selected as the Deep Learning Experiment

Sales time series exhibit temporal order dependence, multi-month carryover, and recurring Q4 seasonality. An **LSTM (Long Short-Term Memory)** recurrent cell maintains an internal cell state across `lookback` consecutive monthly steps (`(batch, lookback, 1)`), making it the natural compact sequence architecture from our fixed tech stack (`TensorFlow/Keras CPU`) to benchmark against classical statistical baselines.

### Compact Selected LSTM Architecture (`lstm_lb6_u8`, 329 Trainable Parameters)

```mermaid
flowchart LR
    IN["Input: sales_history_window (batch, 6, 1)"] --> L1["LSTM: lstm_layer (8 units) -> (batch, 8) | 320 params"]
    L1 --> OUT["Dense: sales_output (1 unit) -> (batch, 1) | 9 params"]
```

- **Total Trainable Parameters:** `329` (`320` in `LSTM(8)` + `9` in `Dense(1)`).
- **Optimizer & Loss:** `Adam(learning_rate=0.001)` minimizing `MSE` on training-scaled `[0, 1]` sales values, converted back to USD via `TimeSeriesScaler.inverse_transform_target()`.
- Keeping the network compact (`8–16` units) prevents extreme over-parameterization on `n = 24` training months.

---

## 3. Baseline Models Implemented

Every baseline operates strictly causally—receiving only historical observations prior to the forecast origin:

1. **Naive (`naive`):** $\hat{y}_t = y_{t-1}$ (repeats previous month's observed sales).
2. **Seasonal Naive (`seasonal_naive`):** $\hat{y}_t = y_{t-12}$ (repeats sales from the exact same calendar month one year earlier; explicitly retained as a primary benchmark due to `lag_12 = 0.8469` annual autocorrelation).
3. **Moving Average 3-Month (`moving_average_3`):** $\hat{y}_t = \frac{1}{3}\sum_{k=1}^{3} y_{t-k}$.
4. **Moving Average 6-Month (`moving_average_6`):** $\hat{y}_t = \frac{1}{6}\sum_{k=1}^{6} y_{t-k}$.
5. **Simple Exponential Smoothing (`simple_exponential_smoothing`):** Level recursion $l_t = \alpha y_t + (1 - \alpha) l_{t-1}$ with $l_0 = y_0$; smoothing weight $\alpha$ tuned strictly on `2016` validation MAE over $\{0.1, \dots, 0.9\}$ (selected $\alpha = 0.1$, validation MAE `$18,237.46`).
6. **Linear Regression (`linear_regression`):** Ordinary least-squares trend line fitted solely on historical months available up to origin $t - 1$.

---

## 4. Dataset Limitations, Chronological Training & Leakage Prevention

- **Dataset Constraint (`n = 48`):** Sample Superstore spans 48 monthly totals (`2014-01..2017-12`):
  - **Train:** `2014-01` to `2015-12` (`24` months -> `21`, `18`, or `12` windows depending on lookback `3`, `6`, `12`).
  - **Validation:** `2016-01` to `2016-12` (`12` months).
  - **Test:** `2017-01` to `2017-12` (`12` months).
- **Zero-Leakage Guarantees:**
  - Test rows (`>= 2017-01`) are filtered out inside `select_best_lstm_candidate()` and `select_best_ses_alpha()` before tuning or early stopping.
  - `TimeSeriesScaler` (`MinMaxScaler(0, 1)`) is fitted **only** on `2014-01..2015-12` (`data_min = $4,519.892`, `data_max = $81,777.3508`).
  - `model.fit(..., shuffle=False)` preserves strict chronological batch ordering; `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)` monitors validation loss only.
  - `select_recommended_model()` accepts only `validation_mae` and raises `ValueError` if called with `test_mae`.

---

## 5. Candidate Hyperparameter Tuning Results (Train + 2016 Validation Only)

Environment: `TensorFlow 2.21.0` / `Keras 3.15.1` on `CPU:/physical_device:CPU:0` (`seed = 42`, `batch_size = 4`, `max_epochs = 100`, `patience = 15`, `lr = 0.001`).

| Config | Lookback | Units | Dropout | Params | Epochs (Best) | Final Train MSE | Best Val MSE | 2016 Val MAE (USD) | Duration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lstm_lb3_u8` | `3` | `8` | `0.0` | `329` | `100` (`100`) | `0.075272` | `0.086398` | `$19,159.33` | `9.06s` |
| **`lstm_lb6_u8` (selected)** | **`6`** | **`8`** | **`0.0`** | **`329`** | **`100` (`100`)** | **`0.088588`** | **`0.086975`** | **`$18,603.28`** | **`8.919s`** |
| `lstm_lb6_u16_d01` | `6` | `16` | `0.1` | `1169` | `100` (`85`) | `0.103098` | `0.084080` | `$18,645.12` | `8.52s` |
| `lstm_lb12_u8` | `12` | `8` | `0.0` | `329` | `64` (`49`) | `0.073799` | `0.110960` | `$18,970.82` | `5.29s` |

*(Exact total experiment duration across all 4 runs: `31.786s`; winning candidate `lstm_lb6_u8`: `8.919s`.)*

---

## 6. Fair Evaluation Protocols & Error Metrics (Original USD Units)

### Two Evaluation Protocols
1. **Primary (`rolling_one_step`):** Predicts each month in `2017-01..2017-12` (`n = 12`) one step ahead using strictly observed sales up to `t - 1`. Earlier observed 2017 months serve as historical inputs for subsequent 1-step origins; no parameters are refitted on test data.
2. **Secondary (`fixed_recursive_3m`):** Predicts 3 months ahead recursively without true future inputs from four fixed quarterly origins (`2016-12`, `2017-03`, `2017-06`, `2017-09`, totaling `4 x 3 = 12` test targets across 2017).

### Metric Formulas
- $\text{MAE} = \frac{1}{n}\sum_{t=1}^{n} |y_t - \hat{y}_t|$ (USD)
- $\text{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^{n} (y_t - \hat{y}_t)^2}$ (USD)
- $\text{sMAPE} = \frac{100}{n}\sum_{t=1}^{n} \frac{|y_t - \hat{y}_t|}{(|y_t| + |\hat{y}_t|)/2}$ (%; returns `0.0` if both numerator and denominator are `0`)
- $\text{MAPE} = \frac{100}{n}\sum_{t=1}^{n} \left|\frac{y_t - \hat{y}_t}{y_t}\right|$ (%; computed only when all $y_t \neq 0$, otherwise `None`)

---

## 7. Actual Baseline vs. LSTM Comparison Tables

### Primary Protocol: `rolling_one_step` (Validation `2016`, Test `2017`, `n = 12`)

| Model | Val MAE (2016) | Test MAE (2017) | Test RMSE (2017) | Test sMAPE (%) | Test MAPE (%) | N |
| --- | --- | --- | --- | --- | --- | --- |
| **`seasonal_naive` (Recommended)** | **`$12,519.92`** | **`$15,467.89`** | **`$18,985.70`** | **`28.77%`** | **`24.52%`** | `12` |
| `moving_average_6` | `$17,723.88` | `$21,138.04` | `$26,827.71` | `35.84%` | `44.17%` | `12` |
| `simple_exponential_smoothing` ($\alpha=0.1$) | `$18,237.46` | `$19,836.55` | `$25,865.89` | `33.52%` | `36.37%` | `12` |
| `lstm` (`lstm_lb6_u8`) | `$18,603.28` | `$21,434.01` | `$28,778.11` | `36.17%` | `37.62%` | `12` |
| `linear_regression` | `$18,877.74` | `$19,432.62` | `$24,658.05` | `32.79%` | `40.47%` | `12` |
| `naive` | `$19,996.21` | `$24,148.23` | `$28,048.46` | `41.63%` | `46.66%` | `12` |
| `moving_average_3` | `$20,324.02` | `$18,787.40` | `$25,181.42` | `30.67%` | `43.04%` | `12` |

### Secondary Protocol: `fixed_recursive_3m` (Quarterly Origins, `n = 12`)

| Model | Val MAE (2016) | Test MAE (2017) | Test RMSE (2017) | Test sMAPE (%) | Test MAPE (%) | N |
| --- | --- | --- | --- | --- | --- | --- |
| **`seasonal_naive`** | **`$12,519.92`** | **`$15,467.89`** | **`$18,985.70`** | **`28.77%`** | **`24.52%`** | `12` |
| `simple_exponential_smoothing` ($\alpha=0.1$) | `$18,464.51` | `$20,510.88` | `$27,161.41` | `34.51%` | `37.22%` | `12` |
| `lstm` (`lstm_lb6_u8`) | `$18,495.52` | `$21,066.61` | `$28,204.74` | `35.50%` | `37.16%` | `12` |
| `moving_average_6` | `$19,041.20` | `$24,546.78` | `$29,524.93` | `40.99%` | `49.98%` | `12` |
| `linear_regression` | `$19,377.99` | `$20,689.17` | `$25,686.85` | `34.72%` | `42.88%` | `12` |
| `naive` | `$20,651.74` | `$25,679.55` | `$33,327.32` | `39.16%` | `65.41%` | `12` |
| `moving_average_3` | `$22,393.47` | `$22,166.75` | `$29,513.36` | `34.79%` | `51.36%` | `12` |

### Honest Conclusion & Recommended Model
- **Recommended Model:** `seasonal_naive` — selected strictly by lowest 2016 Validation MAE (`$12,519.92`) without touching 2017 test data. It also achieves the best 2017 Test MAE (`$15,467.89`), RMSE (`$18,985.70`), and sMAPE (`28.77%`) under both protocols.
- **Why LSTM Underperformed Here:** With only `24` training months (`18` windows at `lookback = 6`), the compact LSTM predicts smooth mid-range values (`~$48k–$54k`), missing sharp November holiday surges (`2017-11` actual `$118,447.82` vs LSTM `$49,608.82`), whereas `seasonal_naive` directly leverages the strong `t-12` annual cycle (`lag_12 = 0.8469`). Rather than inflating parameter count or peeking at test data, this result confirms a core ML engineering principle: **simple domain-aligned baselines should win production selection over neural networks on small (`n = 48`) seasonal series**, while keeping `lstm_sales.keras` available in the system for side-by-side comparison.

---

## 8. Actual Hypothetical Future Projections (Beyond `2017-12`)

Stored in `data/processed/future_sales_forecast.csv` (`is_hypothetical_projection = True`):

| Period | Recommended (`seasonal_naive`) | Deep Learning Experiment (`lstm_lb6_u8`) |
| --- | --- | --- |
| `2018-01` (1M) | `$43,971.37` | `$50,070.16` |
| `2018-02` | `$20,301.13` | `$53,245.60` |
| `2018-03` (3M) | `$58,872.35` | `$54,244.58` |
| `2018-04`..`2018-06` (6M, high uncertainty) | `$36,521.54`, `$44,261.11`, `$52,981.73` | `$54,099.06`, `$53,819.51`, `$51,691.04` |

> **Warning:** All post-`2017-12` numbers are hypothetical projections extrapolated from a closed 2014–2017 historical dataset, not live current business forecasts, and do not include calibrated prediction intervals.

---

## 9. Generated Visualization Charts

- `data/processed/charts/lstm_training_loss.png` — Compact LSTM training vs. validation MSE curve over 100 epochs with best-epoch marker.
- `data/processed/charts/test_actual_vs_predicted_and_baselines.png` — Complete 2014–2017 actual sales alongside 2017 rolling predictions (`seasonal_naive` and `lstm`) plus 2018 Q1 hypothetical projections.
- `data/processed/charts/forecasting_model_comparison_mae_rmse.png` — Horizontal MAE and RMSE comparison bars highlighting `seasonal_naive` as the validation-selected model.

---

## 10. Limitations, Future Improvements & Dashboard Integration Plan

- **Limitations:** `n = 48` monthly points severely restrict LSTM sequence learning; `lookback = 6` cannot directly inspect `t - 12`; growth trend is not subtracted inside pure `seasonal_naive` (hence `seasonal_naive` under-predicts growing years by `~$15k` avg); recursive 6-month forecasts compound error without calibrated uncertainty bands.
- **Future Improvements (if larger history becomes available):** Deseasonalized / seasonal-differenced LSTM or SARIMAX, multivariate exogenous holiday/calendar features with >5–10 years of monthly history, and conformal prediction intervals measured on rolling residuals.
- **Phase 15 Streamlit Integration Plan:** The Streamlit dashboard will inject `ForecastingService` to display: (1) interactive model selector (`seasonal_naive`, `lstm`, and baselines), (2) model comparison DataFrame (`get_comparison_dataframe`), (3) actual vs. predicted 2017 + 2018 hypothetical horizon chart (`forecast_to_dataframe`), and (4) explicit hypothetical-projection & honesty disclaimers.
