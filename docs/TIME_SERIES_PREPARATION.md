# Phase 9: Time-Series Data Preparation Documentation

## 1. Overview & Architecture

Phase 9 prepares verified, chronological, leakage-free time-series datasets from `data/business_intelligence.db` for **Phase 10 (LSTM & Baseline Forecasting)** and **Phase 11 (1D-CNN & Statistical Anomaly Detection)**.

- **Zero model training:** No LSTM, ARIMA, or 1D-CNN model is trained in Phase 9.
- **Zero synthetic anomaly injection:** Historical fluctuations (e.g., Q4 peaks and negative-profit months) are preserved untouched; `anomaly_daily_clean_windows_w14.npz` prepares clean unlabelled windows (`labels_injected = False`).
- **Gemini-independent:** Runs 100% deterministically without `GEMINI_API_KEY`.
- **Read-only data integrity:** All extraction runs exclusively through `DatabaseService` (`SQLSafetyValidator`, `?mode=ro`, `PRAGMA query_only = ON`). Raw CSV (`data/raw/Sample - Superstore.csv`, SHA-256 `58FB59C63089E564D835E4AABE19D371757DE1137A5BF1888243AE386C4B7A97`) and SQLite tables remain untouched.

### End-to-End Pipeline Diagram

```mermaid
flowchart LR
    DB["SQLite DB (Read-Only DatabaseService)"] --> EXT["services/forecasting/extractor.py"]
    EXT --> |"Daily (batched bisection, 1,237 order days), Monthly (48), Category (144), Region (192)"| PRE["services/forecasting/preprocessing.py"]
    PRE --> |"Continuous daily index (1,458 days), Weekly W-SUN (209), Integrity & EDA"| FEAT["services/forecasting/features.py"]
    PRE --> |"Clean 14-day windows (1,445, 14, 1)"| ANOM["data/processed/anomaly_daily_clean_windows_w14.npz"]
    FEAT --> |"Strictly causal t-1 lags, shifted rolling stats, cyclical encoding"| SPLIT["services/forecasting/splitting.py"]
    SPLIT --> |"Train 2014-01..2015-12 (24) | Val 2016-01..2016-12 (12) | Test 2017-01..2017-12 (12)"| SCALE["services/forecasting/scaling.py"]
    SCALE --> |"MinMaxScaler fit ONLY on Train"| SEQ["services/forecasting/sequences.py"]
    SEQ --> |"Lookbacks 3, 6 (default), 12 -> (samples, lookback, features)"| OUT["data/processed/ CSVs, NPZs, Scaler JSON, Metadata JSON, Charts"]
```

### Module Inventory (`services/forecasting/` & Scripts)

| File | Responsibility |
| --- | --- |
| `services/forecasting/__init__.py` | Public exports for all Phase 9 time-series utilities |
| `services/forecasting/extractor.py` | Safe read-only SQLite extraction across daily, weekly, monthly, monthly-category, and monthly-region granularities |
| `services/forecasting/preprocessing.py` | Continuous daily reindexing, missing-period handling, quality integrity validation, and exploratory statistics |
| `services/forecasting/features.py` | Strictly causal lag (`t-1`, `t-3`, `t-6`, `t-12`), shifted rolling statistics, and calendar/cyclical encoding |
| `services/forecasting/splitting.py` | Fixed-boundary chronological split (`ChronologicalSplit`) and overlap verification (`assert_no_partition_overlap`) |
| `services/forecasting/scaling.py` | Training-only `TimeSeriesScaler` (`MinMaxScaler(0, 1)`), inverse target recovery, JSON persistence |
| `services/forecasting/sequences.py` | Sliding-window LSTM `(samples, lookback, features)` builder and clean 14-day anomaly window generator |
| `services/forecasting/visualization.py` | Matplotlib `Agg` chart generator for split timelines, yearly totals, and seasonal boxplots |
| `scripts/prepare_time_series.py` | Reproducible CLI pipeline generating all processed datasets, metadata, and charts |
| `tests/test_time_series.py` | Automated test suite (`23` unit & integration tests verifying reconciliation, causality, splits, scaling, shapes, and reproducibility) |

---

## 2. Database Extraction & Silent-Truncation Safeguard

`DatabaseService` enforces `SQL_MAX_ROWS = 1000` by injecting/clamping `LIMIT 1000`. Because the dataset spans **1,237 distinct `order_date` values** (`> 1000`), a single unpartitioned daily `GROUP BY order_date` query would silently truncate the latest 237 days.

`extract_daily_series()` in `services/forecasting/extractor.py` avoids truncation via recursive date-range bisection (`_fetch_daily_range`):
1. Queries `orders JOIN order_items` bounded by inclusive `start_date` and `end_date` using parameterized `LIMIT` (`db.max_rows`).
2. If returned rows reach `db.max_rows`, splits the date range at the calendar midpoint and recurses on left/right halves until every leaf query sits safely below `max_rows`.
3. Keeps raw floating-point `SUM(oi.sales)` and `SUM(oi.profit)` unrounded in SQL so sums reconcile to `$2,297,200.86` and `$286,397.02` within `$0.01` across all 1,237 days without cumulative rounding drift.

---

## 3. Extracted Frequencies & Financial Reconciliation

All five extracted datasets reconcile exactly to verified Superstore totals (`$2,297,200.86` sales, `$286,397.02` profit):

| Dataset | Output File | Shape | Range | Notes |
| --- | --- | --- | --- | --- |
| Daily (continuous calendar) | `data/processed/daily_business_series.csv` | `(1458, 7)` | `2014-01-03` to `2017-12-30` | `1,237` observed order days + `221` zero-transaction days (`has_transactions = False`) |
| Weekly (`W-SUN`) | `data/processed/weekly_business_series.csv` | `(209, 11)` | `2014-01-05` to `2017-12-31` | First week (`2014-01-05`) and last week (`2017-12-31`) flagged `is_partial_period = True` |
| Monthly (`MS` + causal features) | `data/processed/monthly_business_series.csv` | `(48, 22)` | `2014-01` to `2017-12` | Continuous 48 months (4 full annual cycles); 0 gaps |
| Monthly × Category | `data/processed/monthly_category_series.csv` | `(144, 6)` | `2014-01` to `2017-12` | `48` months × `3` categories (`Technology`, `Furniture`, `Office Supplies`) |
| Monthly × Region | `data/processed/monthly_region_series.csv` | `(192, 6)` | `2014-01` to `2017-12` | `48` months × `4` regions (`West`, `East`, `Central`, `South`) |

### Missing-Period & Boundary Handling
- **Zero-transaction days (`221` days):** Reindexed onto continuous calendar dates and filled with `0.0` (never interpolated from future days), tagged via boolean `has_transactions`.
- **Boundary partial weeks (`2` buckets):** Derived directly from the complete daily calendar series using `W-SUN` Sunday-ending buckets; `observation_days < 7` sets `is_partial_period = True` so Phase 10/11 does not misinterpret partial weeks as sudden demand drops.

---

## 4. Observed Exploratory Statistics & Data Quality Findings

Measured from `data/processed/time_series_metadata.json` (`validate_time_series_integrity` passed with zero duplicates, zero missing periods, zero `NaN`/`inf`, strictly monotonic dates):

- **Monthly Sales Summary (`n = 48`):**
  - Total: `$2,297,200.86` | Mean: `$47,858.35` | Std Dev: `$25,195.89` | CV: `0.5265`
  - Min: `$4,519.89` (`2014-02`, exact `$4,519.892`) | Median: `$39,803.25` | Max: `$118,447.82` (`2017-11`, exact `$118,447.825`)
  - Linear Trend: `+$902.01 / month`
- **Monthly Profit Summary (`n = 48`):**
  - Total: `$286,397.02` | Mean: `$5,966.60` | Std Dev: `$4,288.70`
  - Min: `-$3,281.01` (`2015-01`, exact `-$3,281.007`) | Median: `$4,990.55` | Max: `$17,885.31` (`2016-12`, exact `$17,885.3093`)
- **Yearly Sales Growth:** `2015`: `-2.83%`, `2016`: `+29.47%`, `2017`: `+20.36%`
- **Strong Q4 Seasonality (4-Year Monthly Averages):**
  - Q1 avg: `$29,973.46` (`Jan $23,731.21`, `Feb $14,937.81`, `Mar $51,251.37`)
  - Q2 avg: `$37,125.80` (`Apr $34,440.53`, `May $38,757.20`, `Jun $38,179.67`)
  - Q3 avg: `$51,161.01` (`Jul $36,809.52`, `Aug $39,761.02`, `Sep $76,912.49`)
  - Q4 avg: `$73,173.13` (`Oct $50,080.75`, `Nov $88,115.27`, `Dec $81,323.38`)
- **Sales Autocorrelation:** `lag_1 = 0.3765`, `lag_3 = 0.2518`, `lag_6 = 0.1533`, `lag_12 = 0.8469` (strong annual seasonality).

### Historical Visualization Artifacts
- `data/processed/charts/monthly_sales_profit_splits.png`: Monthly sales & profit timeline highlighting Train / Validation / Test chronological split boundaries (`2016-01`, `2017-01`).
- `data/processed/charts/yearly_and_seasonal_sales.png`: Annual sales comparison and month-of-year seasonal distribution across 2014–2017.

---

## 5. Strictly Causal Feature Engineering (`features.py`)

`engineer_monthly_features()` constructs only **past-only (`t - k`)** and calendar features known prior to predicting `sales[t]`:

| Feature | Formula / Definition |
| --- | --- |
| `lag_1_sales`, `lag_3_sales`, `lag_6_sales`, `lag_12_sales` | `sales[t - 1]`, `sales[t - 3]`, `sales[t - 6]`, `sales[t - 12]` |
| `rolling_mean_3m`, `rolling_std_3m`, `rolling_mean_6m` | Rolling statistics computed strictly on `sales.shift(1)` (never includes month `t`) |
| `month_num`, `quarter_num` | Calendar month (`1..12`) and quarter (`1..4`) of target timestamp `t` |
| `month_sin`, `month_cos` | `sin(2 * pi * month_num / 12)`, `cos(2 * pi * month_num / 12)` |
| `lag_1_profit`, `lag_1_order_count`, `lag_1_quantity` | Optional lagged multivariate signals from `t - 1` (`profit[t]`, `order_count[t]`, `quantity[t]` are **never** used as predictors of `sales[t]`) |

---

## 6. Chronological Split & Training-Only Scaling

### Chronological Partition (`splitting.py`)
No random shuffling is ever used:
- **Train:** `2014-01` to `2015-12` (`24` months) -> `data/processed/forecasting_train.csv`
- **Validation:** `2016-01` to `2016-12` (`12` months) -> `data/processed/forecasting_validation.csv`
- **Test:** `2017-01` to `2017-12` (`12` months) -> `data/processed/forecasting_test.csv`

`assert_no_partition_overlap()` enforces `max(train) < min(validation)` and `max(validation) < min(test)`.

### Training-Only `MinMaxScaler` (`scaling.py`)
`TimeSeriesScaler` wraps `sklearn.preprocessing.MinMaxScaler(feature_range=(0.0, 1.0))` and fits **exclusively** on the 24 training months (`2014-01..2015-12`):
- Fitted `data_min`: `$4,519.892` (`2014-02`)
- Fitted `data_max`: `$81,777.3508` (`2014-11`)
- Saved parameters: `data/processed/forecasting_univariate_scaler.json`

Because `2017-11` (`$118,447.825`) exceeds the 2014–2015 training maximum (`$81,777.3508`), scaled test values intentionally exceed `1.0`—demonstrating that future test peaks did **not** leak into normalization parameters. Predictions are mapped back to USD via `inverse_transform_target()`.

---

## 7. Sliding-Window Sequence Preparation (`sequences.py`)

`generate_split_sequences()` slices sliding windows across the contiguous chronologically ordered series while tagging targets strictly by partition boundaries so validation (`2016-01..2016-12`) and test (`2017-01..2017-12`) retain full `12` evaluation targets using preceding historical context:

| Lookback | Train `(X, y)` Shapes | Train Target Range | Val `(X, y)` Shapes | Test `(X, y)` Shapes |
| --- | --- | --- | --- | --- |
| `3` months | `(21, 3, 1)`, `(21, 1)` | `2014-04..2015-12` | `(12, 3, 1)`, `(12, 1)` | `(12, 3, 1)`, `(12, 1)` |
| `6` months **(default)** | `(18, 6, 1)`, `(18, 1)` | `2014-07..2015-12` | `(12, 6, 1)`, `(12, 1)` | `(12, 6, 1)`, `(12, 1)` |
| `12` months | `(12, 12, 1)`, `(12, 1)` | `2015-01..2015-12` | `(12, 12, 1)`, `(12, 1)` | `(12, 12, 1)`, `(12, 1)` |

- **Default Lookback Justification (`6` months):** Preserves half-year seasonal context while retaining `18` training sequences out of `24` training months (whereas `lookback=12` leaves only `12` training samples). Saved in `data/processed/lstm_univariate_sequences_lb6.npz`.
- **Clean Daily Anomaly Windows (Phase 11 input):** `prepare_anomaly_windows()` produces `1,445` windows of shape `(1445, 14, 1)` covering `2014-01-16` through `2017-12-30` with `labels_injected = False`, saved in `data/processed/anomaly_daily_clean_windows_w14.npz`.

---

## 8. Limitations & Readiness for Phases 10 & 11

- **Small Monthly Sample Size (`n = 48`):** Four annual cycles provide only `24` training months. In Phase 10, strong Q4 seasonality (`lag_12 = 0.8469`) means simple seasonal-naive or classical statistical baselines may perform competitively against or outperform an LSTM; Phase 10 will evaluate both honestly on identical out-of-sample test targets (`2017-01..2017-12`).
- **Partial Boundary Weeks (`2` of `209`):** Weekly evaluations in Phase 10/11 must account for `is_partial_period = True` on the boundary weeks.
- **No Native Anomaly Labels:** Sample Superstore contains no anomaly ground-truth labels; Phase 11 will evaluate 1D-CNN and statistical detectors against clearly labelled **synthetic** anomalies injected onto `daily_business_series.csv` / `anomaly_daily_clean_windows_w14.npz`.
