# Phase 16: Complete System Evaluation Report (`SYSTEM_EVALUATION.md`)

**Project:** Smart Business Intelligence Assistant (`SmartBI`)  
**Evaluation Date (UTC):** `2026-11-29`  
**Evaluation Integrity Rule:** Incompatible metrics (SQL execution accuracy, forecasting dollar errors, synthetic anomaly F1, RAG `Recall@k`, offline deterministic routing, live Gemini narrative completion, and `pytest` pass counts) measure fundamentally distinct tasks and are reported **strictly per component** — never averaged into an artificial "overall AI accuracy score."

---

## 1. Evaluation Objectives
Conduct a complete, reproducible, evidence-backed verification of Phases 1–15 as one integrated system covering:
1. Database integrity and raw CSV parity.
2. AST SQL safety validation and read-only SQLite execution guards.
3. Frozen Text-to-SQL gold benchmark verification (`30` questions).
4. Independent raw-SQL verification of the Business Analytics engine and UI cache bundle.
5. Chronological forecasting evaluation (`Seasonal Naive` and 5 statistical baselines vs `LSTM`).
6. Synthetic and historical anomaly detection analysis (`1D-CNN Autoencoder` vs 3 statistical baselines).
7. ChromaDB RAG retrieval quality (`36` documents / `62` chunks) and pre-classification off-topic gating.
8. Offline Root Cause Investigator reconciliation and contributor hit rates.
9. Offline vs live Gemini Unified AI Assistant reliability, validation, and hallucination rejection.
10. End-to-end 18-workflow user integration, isolated headless Chrome browser visual checks, repeated-run performance profiling, security/privacy review, dependency reproducibility, and Phase 16 automated testing.

---

## 2. Experimental Setup
- **Reused Frozen Benchmarks (no retraining, no threshold retuning, no unnecessary live Gemini quota spend):**
  - `data/processed/text_to_sql_eval_results.json` (Phase 7 live `gemini-3.5-flash-lite` gold set, `n=30`)
  - `models/forecasting/forecasting_metrics.json` & `model_metadata.json` (Phase 10, `n=48` months)
  - `models/anomaly/anomaly_metrics.json`, `anomaly_thresholds.json`, `model_metadata.json` (Phase 11, `n=364` synthetic test days × 3 seeds)
  - `data/processed/rag_evaluation_results.json` & `rag_index_metadata.json` (Phase 12, `22` supported + `4` unsupported queries)
  - `data/processed/investigation_evaluation_results.json` (Phase 13, `17` scenarios)
  - `data/processed/insights_evaluation_results.json` & `insights_live_evaluation_results.json` (Phase 14, `34` offline + `7` adversarial + `8` live)
- **Newly Executed Phase 16 Evaluations:**
  - `scripts/evaluate_system.py` -> `data/processed/system_evaluation_summary.json`, `system_evaluation_results.csv`, `10` Matplotlib evaluation charts
  - `scripts/evaluate_end_to_end.py` -> `data/processed/end_to_end_evaluation.json` (`18` end-to-end user journeys)
  - `scripts/benchmark_performance.py` -> `data/processed/performance_benchmark.json` (repeated runs across cold/warm/cached operations)
  - `scripts/audit_project.py` -> `data/processed/security_audit_results.json`, `reproducibility_report.json`
  - `scripts/verify_dashboard_browser.py` -> `data/processed/browser_verification_results.json` + `15` PNGs under `docs/screenshots/`

---

## 3. Hardware and Software Environment
Measured directly by `scripts/benchmark_performance.py`:
- **OS:** `Windows-11-10.0.26300-SP0` (`AMD64`)
- **CPU:** `12th Gen Intel(R) Core(TM) i5-12450H` (`12` logical cores)
- **Physical RAM:** `15.68 GB`
- **Python Runtime:** `3.12.10` (`.venv`)
- **Deep Learning / ML Mode:** `CPU-only` (`CPU:/physical_device:CPU:0`; TensorFlow native Windows GPU unavailable above TF 2.11)
- **Key Package Versions:** `pandas 3.1.1`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `tensorflow 2.21.0`, `keras 3.15.1`, `torch 2.15.0+cpu`, `sentence-transformers 6.3.0`, `chromadb 1.5.9`, `google-genai 3.6.1`, `sqlglot 30.35.0`, `streamlit 1.67.0`, `plotly 7.2.0`, `matplotlib 3.11.2`, `pytest 9.2.0`.

---

## 4. Dataset Characteristics
Verified against immutable `data/raw/Sample - Superstore.csv` (`2,287,806` bytes, SHA-256 `58FB59C63089E564D835E4AABE19D371757DE1137A5BF1888243AE386C4B7A97`) and `data/business_intelligence.db` (`2,740,224` bytes, SHA-256 `F1B82040A3D1836CDA7D3DDC68AF66B9F574FACC1245BC3C720414B2994E0DA4`):
- **Order Items:** `9,994` | **Orders:** `5,009` | **Customers:** `793` | **Products:** `1,862` | **Locations:** `632`
- **Date Span:** `2014-01-03` to `2017-12-30` (`1,458` calendar days: `1,237` active order days + `221` zero-order days; `48` monthly totals; `209` weeks including `2` partial boundary weeks).
- **Financial Totals:** Total Sales `$2,297,200.86` | Total Profit `$286,397.02` | Quantity `37,873` | Profit Margin `12.47%`.
- **Category Sales:** Technology `$836,154.03`, Furniture `$741,999.80`, Office Supplies `$719,047.03`.
- **Data Anomalies/Quirks Preserved Cleanly:** `32` `Product ID` values map to multiple raw product descriptions (canonicalized in `products`, preserved verbatim in `order_items`); `8` `(order_id, product_id)` pairs occur more than once (`row_id` PK prevents row loss).

---

## 5. Evaluation Methodologies
Every Phase 16 metric carries explicit provenance tags across four distinct categories:
1. **Newly Executed Deterministic Live Checks:** Database parity, SQL safety attacks, independent raw-SQL analytics parity, RAG index & ScopeValidator checks, 6 live investigator scenarios, `18` end-to-end workflows, isolated Chrome CDP visual inspection, repeated CPU latency profiling, security/reproducibility audits, and pytest suites (`359` total tests).
2. **Frozen Unmodified Benchmark Evaluations:** Phase 7 (`30` Text-to-SQL live queries), Phase 10 (`48`-month train/val/test backtesting), Phase 11 (synthetic validation `seed=101` & synthetic 2017 test `seeds=[202, 303, 404]`), Phase 12 (`22` RAG supported + `4` unsupported), Phase 13 (`17` investigator scenarios), and Phase 14 (`34` offline + `8` live Gemini scenarios).
3. **Controlled Mock / Synthetic Fault Injection:** Mocked Gemini failures/hallucinations for fallback & UI leakage audits, temporary directory (`tmp_path`) missing-artifact tests, and synthetic `2017` anomaly evaluation.
4. **Live Interactive Browser Verification:** Isolated headless Chrome (`HeadlessChrome` + SwiftShader) clicking Streamlit controls and measuring DOM bounding boxes/scroll overflow cleanly.

---

## 6. Database Verification
- **Command:** `python scripts/verify_database.py` -> **PASS (`0.2242s`)**
- `PRAGMA integrity_check`: `ok`
- `PRAGMA foreign_key_check`: `0 violations`
- **Orphan counts:** `0` across orders/customers, orders/locations, order_items/orders, order_items/products.
- **CSV Parity Mismatches:** `[]` (`0` mismatches).
- **Read-Only Access:** Verified `?mode=ro` URI, `PRAGMA query_only = ON`, disabled `enable_load_extension`, and SQLite authorizer blocking write/PRAGMA execution cleanly.

---

## 7. SQL Safety Evaluation
Controlled `SQLSafetyValidator` + `DatabaseService` test results in `scripts/evaluate_system.py`:
- **Valid `SELECT` / `WITH ... SELECT` Queries Passed:** `3/3` (`100%`)
- **Attack Vectors Blocked:** `25/25` (`100%`) covering `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `REPLACE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, multi-statement chaining, `sqlite_master`/`sqlite_schema`, unauthorized tables (`users`), blocked functions (`load_extension`, `randomblob`, `readfile`, `writefile`, `sqlite_version`), `OR 1=1; DELETE`, `INTO OUTFILE`, `ROLLBACK`, and empty inputs.
- **Limit Enforcement:** `LIMIT 5000` automatically clamped down to `SQL_MAX_ROWS = 1000`.
- **Parameter Binding & Timeout:** Keyset pagination (`WHERE category = ? AND product_id > ? LIMIT 5`) passed; `QueryTimeoutError` triggered reliably on slow cross-join against an isolated temporary fixture (`timeout=0.02s`).
- **Scope Note:** Defense-in-depth for an academic prototype; does not claim production penetration-test immunity.

---

## 8. Text-to-SQL Results (Frozen Phase 7 Benchmark)
Source: `data/processed/text_to_sql_eval_results.json` (`30` gold questions on `gemini-3.5-flash-lite`, not re-run to avoid wasteful Gemini Free Tier quota consumption):
- **SQL Generation Success Rate:** `100.00%` (`30/30`)
- **SQL Validation Pass Rate:** `100.00%` (`30/30`)
- **Query Execution Success Rate:** `100.00%` (`30/30`)
- **Execution Accuracy vs Independent Reference SQL:** `100.00%` (`30/30`)
- **Average Gemini Generation Latency:** `2,534.48 ms` | **Average SQLite Execution Latency:** `6.96 ms` | **Average Total End-to-End Latency:** `2,546.09 ms`.

---

## 9. Business Analytics Correctness (Independent SQL Reference Verification)
Source: `scripts/evaluate_system.py` (`20/20 = 100.0%` assertions matched directly against independent SQLite SQL without calling `AnalyticsService`):
- Overall KPIs (`$2,297,200.86`, `$286,397.02`, `12.47%`, `5,009` orders, `793` customers, `$458.61` AOV) -> Matched `AnalyticsService` & Dashboard UI bundle.
- Yearly (`4` rows; `2017 = $733,215.26`) & Monthly (`48` rows) -> Matched.
- Category Profit (`Technology = $145,454.95`), Regional Profit (`West = $108,418.45`), Customer Repeat Count (`781`), `Consumer` Segment Revenue (`$1,161,401.34`), Top Product (`TEC-CO-10004722 = $61,599.82`), Discount >20% Profit (`-$135,376.06`), Combined `2017 + Technology + West` (`$95,959.15`), and Empty Slice (`revenue = $0.00`, `empty = True`) -> All Matched (`20/20`).

---

## 10. Forecasting Model Comparison (Frozen Phase 10, No Retraining)
Source: `models/forecasting/forecasting_metrics.json` & `model_metadata.json` (`24` train / `12` val / `12` test months):

| Model | 2016 Val MAE | 2017 Test MAE (Rolling 1-Step) | 2017 Test RMSE (Rolling 1-Step) | Test sMAPE | Test MAPE | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`seasonal_naive`** (Recommended) | **`$12,519.92`** | **`$15,467.89`** | **`$18,985.70`** | **`28.77%`** | **`24.52%`** | Selected strictly by 2016 val MAE |
| `moving_average_3` | `$20,324.02` | `$18,787.40` | `$25,181.42` | `30.67%` | `43.04%` | Short trailing mean |
| `linear_regression` | `$18,877.74` | `$19,432.62` | `$24,658.05` | `32.79%` | `40.47%` | Trend baseline |
| `simple_exponential_smoothing` | `$18,237.46` | `$19,836.55` | `$25,865.89` | `33.52%` | `36.37%` | Val-tuned `alpha = 0.1` |
| `moving_average_6` | `$17,723.88` | `$21,138.04` | `$26,827.71` | `35.84%` | `44.17%` | 6-month trailing mean |
| **`lstm`** (`lstm_lb6_u8`, `329` params) | `$18,603.28` | **`$21,434.01`** | **`$28,778.11`** | `36.17%` | `37.62%` | Trained `8.919s` (`100` epochs) |
| `naive` | `$19,996.21` | `$24,148.23` | `$28,048.46` | `41.63%` | `46.66%` | Previous month carry |

Under `fixed_recursive_3m` (`n=12`), `seasonal_naive` (`$15,467.89` MAE) also outperformed `lstm` (`$21,066.61` MAE) and all other baselines.

### Why `Seasonal Naive` Outperformed `LSTM`
Only `24` monthly training points (`18` supervised sequences at `lookback = 6`) are available for training, while monthly sales show strong annual `t - 12` Q4 holiday spikes (`lag_12 r = 0.8469`). With only `6` input lags and `18` samples, the `329`-parameter LSTM smooths toward mean levels and under-predicts November–December peaks, whereas `seasonal_naive` directly exploits the exact prior-year month. Post-2017 projections carry no calibrated prediction intervals and are labelled strictly as hypothetical historical projections.

---

## 11. Anomaly Detection Results (Frozen Phase 11, No Retuning)
Source: `models/anomaly/anomaly_metrics.json`, `anomaly_thresholds.json`, `model_metadata.json` (`114`-param undercomplete `1D-CNN` vs `28`-day rolling statistical baselines on `2017` synthetic-injected daily copy, `seed=202`, `n=364`, `29` injected days):

| Detector | 2016 Val F1 | Frozen Threshold | Test Prec. | Test Rec. | Test F1 | FPR | ROC-AUC | PR-AUC | CM (`TP/FP/TN/FN`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`cnn_autoencoder`** (Val-Selected) | **`0.5195`** | `0.013993` | `0.3333` | **`0.6207`** | `0.4337` | `0.1075` | `0.7474` | `0.4245` | `18 / 36 / 299 / 11` |
| `robust_rolling_zscore` | `0.4308` | `5.435417` | **`0.8095`** | `0.5862` | **`0.6800`** | **`0.0119`** | `0.7556` | **`0.5498`** | `17 / 4 / 331 / 12` |
| `seasonal_residual_zscore` | `0.4667` | `5.783467` | `0.7391` | `0.5862` | `0.6538` | `0.0179` | `0.8133` | `0.5320` | `17 / 6 / 329 / 12` |
| `rolling_zscore` | `0.4407` | `1.771016` | `0.5862` | `0.5862` | `0.5862` | `0.0358` | **`0.8557`** | `0.5248` | `17 / 12 / 323 / 12` |

- **Multi-seed Summary (`seeds=[202, 303, 404]`):** `robust_rolling_zscore` leads mean F1 (`0.5878 +/- 0.0901`), while `cnn_autoencoder` keeps highest mean recall (`0.5982 +/- 0.0281`) at lower precision (`0.3347`) due to static `2014–2015` scaling shifting error higher on `2017` volume.
- **Weak Drop Sensitivity:** All 4 univariate detectors achieved `100%` recall on `positive_spike` and `upward_shift`, `66.7–77.8%` on `abnormal_volatility`, and **`0.0%` recall on `negative_drop` and `downward_shift`** because `221` zero-order days make low-sales days statistically indistinguishable from background variation.
- **Synthetic vs Historical Candidates:** The `110` historical dates flagged by `cnn_autoencoder` are **unverified statistical candidates** requiring Phase 13 drill-down — never confirmed fraud or accounting errors.

---

## 12. RAG Retrieval Results
Source: `data/processed/rag_evaluation_results.json`, `rag_index_metadata.json`, & live Phase 16 verification:
- **Corpus & Index:** `36` Markdown files across `5` topics -> `62` heading-aware chunks (`avg 191.47` tokens, `max 248 <= 256`), embedded with CPU `sentence-transformers/all-MiniLM-L6-v2` (`384`-d normalized) inside ChromaDB `1.5.9` (`rag/chroma_db`, collection `smartbi_business_knowledge`).
- **22-Question Deduplicated Benchmark:** `Recall@1 = 0.5985`, `Recall@3 = 0.9091`, `Recall@5 = 0.9621`, `Precision@5 = 0.3364`, `Hit Rate@5 = 1.0000`, `MRR = 0.9773`, `avg latency = 27.09 ms` (`median = 15.43 ms`).
- **Off-Topic Limitation & Fix:** Dense cosine similarity alone at `min_similarity = 0.25` only rejected `2/4` unsupported queries because `"weather forecast"` / `"Bitcoin exchange rate"` overlapped semantically with `"forecast"` / `"rate"`. Verified in Phase 16 that `BusinessAssistantService`'s `ScopeValidator` deterministically blocks both examples (`REJECTED_OUT_OF_SCOPE`) before RAG or Gemini runs.

---

## 13. Root Cause Investigator Results
Source: `data/processed/investigation_evaluation_results.json` (`17` SQL-verified scenarios) + live Phase 16 verification of `6` representative workflows:
- **Completion Rate:** `1.0000` (`17/17`) | **Evidence Validation:** `1.0000` | **Financial Reconciliation:** `1.0000`
- **Top-1 Contributor Hit Rate:** `1.0000` | **Top-3 Contributor Hit Rate:** `1.0000` | **Top-3 Recall:** `1.0000`
- **Average Latency:** `0.4067 s` (`avg 18.82` validated SQL queries per investigation).
- **Verified Live Investigations:** `2014-03-18` (`$28,106.72` vs `$368.26`, Technology `+$24,654.21`, South `+$23,392.58`), `2017-11` YoY growth (`$118,447.82` vs `$79,411.97`), Furniture profitability (`Tables -$17,725.48`), regional underperformance (`Central`), loss-making products, and descriptive discount-band audits. Overlapping dimensions remain strictly separated so category and region deltas are never added together.

---

## 14. Unified AI Assistant Results
Source: `data/processed/insights_evaluation_results.json` & `insights_live_evaluation_results.json`:

| Metric | Offline Deterministic (`n=34`) | Bounded Live Gemini `3.5-flash-lite` (`n=8`) |
|---|---:|---:|
| Intent Classification Accuracy | `1.0000` | `1.0000` |
| Service Routing Accuracy | `1.0000` | `1.0000` |
| Task Completion Rate (Validated) | `1.0000` (`FALLBACK_SUCCESS`) | `0.8750` (`7/8 SUCCESS` + `1/8 VALIDATION_FAILED_FALLBACK`) |
| Numerical Claim Validation Rate | `1.0000` | `0.8750` |
| Citation Correctness | `1.0000` | `1.0000` |
| Fallback Reliability | `1.0000` | `1.0000` (`ins_22` safely degraded without exposing wrong prose) |
| Unsupported Claim Rejection (Adversarial `n=7`) | `1.0000` (`7/7` caught) | `1.0000` (`7/7` caught) |
| Average Total Latency | `221.96 ms` (`median 171.52 ms`) | `4,246.36 ms` (`median 4,269.11 ms`, `avg 1.25` Gemini calls/q) |

`ins_22` (`VALIDATION_FAILED_FALLBACK`) is preserved transparently as a non-Gemini-validated completion (`0.8750`), proving both real-world LLM numerical imperfectness and safe deterministic fallback recovery.

---

## 15. End-to-End System Evaluation (`18/18 PASS`)
Source: `data/processed/end_to_end_evaluation.json` (`14.798s` total execution across UI `AppTest` + backend services):
All `18/18` independent scenarios (`e2e_01` Overview KPIs, `e2e_02` 2017 filter `$733,215.26`, `e2e_03` Tech+West `$251,991.83`, `e2e_04` Copilot revenue, `e2e_05` follow-up context profit, `e2e_06` regional profitability `West $108,418.45`, `e2e_07` 3-month hypothetical projection, `e2e_08` forecasting model switching, `e2e_09` historical anomaly scan `110` flags including `2014-03-18`, `e2e_10` Anomaly -> Investigator handoff, `e2e_11` Nov 2017 revenue growth, `e2e_12` RAG `kpi_profit_margin` citation, `e2e_13` Model Performance artifacts, `e2e_14` Data Explorer masked PII & blocked DELETE, `e2e_15` offline no-Gemini operation, `e2e_16` weather/crypto/SQLi rejection, `e2e_17` `tmp_path` missing artifacts, `e2e_18` mocked `$9,999,999.00` claim blocked from response & Copilot UI) **PASSED**.
*(During Phase 16 E2E testing, an actual deterministic bug in `IntentClassifier` for Copilot's built-in `"Which region is most profitable?"` offline starter question was caught and fixed.)*

---

## 16. Dashboard Visual & Browser Verification (`PASS` — Isolated Headless Chrome CDP)
Source: `data/processed/browser_verification_results.json` & `docs/screenshots/`:
- **Method:** Launched real `streamlit run app.py` on localhost + isolated temporary `--user-data-dir` Chrome (`HeadlessChrome` with SwiftShader WebGL/compositor rendering) without modifying personal Chrome profiles or OS security controls.
- **Page Render Audit:** `10/10` pages rendered with `0` console errors, `0` JS/Streamlit exceptions, and `0 px` horizontal overflow (`desktop_horizontal_overflow_pages = []`).
- **Responsive Viewports (Executive Overview):** `1440×900`, `1280×720`, `1024×768`, and `390×844` (mobile) all showed `horizontal_overflow_px = 0` and clean KPI stacking (`0` clipped cards).
- **Live Interactive Clicks:**
  - Clicked Copilot starter prompt `"What is our total revenue?"` -> rendered `"The total revenue for Sample Superstore across the verified dataset scope is $2,297,200.86 USD."` (`Verified Grounded Response`, live Gemini latency `1356.3 ms`, total `2874.9 ms`).
  - Clicked `"Investigate in Root Cause Investigator"` on Anomaly Monitor -> navigated cleanly to `Root Cause Investigator`.
- **Captured Artifacts:** `15` PNG screenshots saved under `docs/screenshots/`.

---

## 17. Performance Benchmarking
Source: `data/processed/performance_benchmark.json` (repeated runs on local Windows 11 i5-12450H CPU):

| Operation / Benchmark | Category | Runs | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cold_subprocess_imports` | Cold Start | 1 | `18,524.57` | `18,524.57` | `18,524.57` | `18,524.57` | `—` |
| `cold_lstm_artifact_load` | Model Load | 1 | `214.30` | `214.30` | `214.30` | `214.30` | `—` |
| `cold_cnn_artifact_load` | Model Load | 1 | `103.67` | `103.67` | `103.67` | `103.67` | `—` |
| `cold_rag_chromadb_embedder_init` | Model Load | 1 | `134.20` | `134.20` | `134.20` | `134.20` | `—` |
| `overview_bundle_first_uncached` | Cache Miss | 1 | `507.84` | `507.84` | `507.84` | `507.84` | `—` |
| `overview_bundle_cached_hit` | `@st.cache_data` Hit | 5 | `1.29` | **`1.27`** | `1.00` | `1.65` | `1.65` |
| `analytics_overview_kpis_uncached` | Analytics | 5 | `51.44` | `52.06` | `48.90` | `54.76` | `54.76` |
| `analytics_filtered_bundle_uncached` | Analytics Slice | 5 | `67.62` | `66.67` | `64.42` | `73.75` | `73.75` |
| `forecasting_seasonal_naive_3m` | Forecasting | 5 | `3.35` | `3.32` | `2.83` | `4.30` | `4.30` |
| `forecasting_lstm_3m` | Forecasting (Keras) | 5 | `312.27` | `297.59` | `293.52` | `373.64` | `373.64` |
| `anomaly_robust_zscore_full_history` | Anomaly | 5 | `79.97` | `80.09` | `71.54` | `93.60` | `93.60` |
| `anomaly_cnn_scoring_full_history` | Anomaly (CNN) | 5 | `293.08` | `287.94` | `285.19` | `311.90` | `311.90` |
| `rag_semantic_retrieval_top5` | RAG | 5 | `150.19` | `15.92` | `14.91` | `685.87` | `685.87` |
| `investigator_historical_anomaly` | Investigator | 5 | `271.42` | `273.95` | `256.35` | `279.86` | `279.86` |
| `assistant_offline_overview` | Assistant (Offline) | 5 | `54.51` | `55.00` | `47.03` | `62.65` | `62.65` |
| `streamlit_overview_page_render_warm` | UI Render (`AppTest`) | 3 | `1,338.98` | `805.31` | `798.68` | `2,412.95` | `—` |

Notice the `~398×` speedup from uncached (`507.84 ms`) to cached (`1.27 ms`) overview bundle hits. HTTP health probes (`/_stcore/health`) respond in milliseconds and are not conflated with cold Python module startup (`18.52 s`) or first Overview page render (`~2.41 s`).

---

## 18. Security and Privacy Review (`7/7 PASS`)
Source: `data/processed/security_audit_results.json`:
1. **`sec_01_readonly_db`:** AST validator + `?mode=ro` + `PRAGMA query_only = ON` + authorizer blocking writes and `PRAGMA` calls (`PASS`).
2. **`sec_02_git_secret_exclusion`:** `git ls-files` verified zero tracked `.env`, `.db`, `.keras`, or `rag/chroma_db/` artifacts (`PASS`).
3. **`sec_03_no_secrets_in_ui_or_code`:** Zero hardcoded `AIza...` patterns in `app/`/`services/` and zero keys rendered on `System Health` (`PASS`).
4. **`sec_04_pii_minimization`:** `Data Explorer` preview omits `customer_name`, and assistant regional/segment prompts exclude PII (`PASS`).
5. **`sec_05_fallback_sanitization`:** Phase 16 caught & fixed a genuine residual leak inside `AssistantResponse.evidence_validation_status["rejected_reasons"]` (rendered by `st.json` inside `app/components/evidence_panel.py`). Quoted unverified tokens inside serialized `rejected_reasons` are now masked to `'[REDACTED_UNVERIFIED_CLAIM]'`, while raw reasons stay internal for corrective retries (`PASS`).
6. **`sec_06_no_shell_and_escaped_html`:** Zero `subprocess`/`os.system`/`eval`/`exec` calls in `app/`; `html.escape` verified inside UI card/badge helpers (`PASS`).
7. **`sec_07_session_bounds_rag_isolation`:** Per-session `ConversationContext`, bounded `ExecutionLimits`, and `<RETRIEVED_KNOWLEDGE>` / `<UNTRUSTED_REFERENCE_CONTEXT>` isolation verified (`PASS`).

**Important Disclosure:** These controls represent defense-in-depth for a single-operator local academic prototype — NOT enterprise penetration testing or multi-tenant authentication.

---

## 19. Reliability and Failure Recovery
Verified via `tests/test_system_regression.py` & `tests/test_system_integration.py`:
- Missing/invalid Gemini key, `429` rate limits, network errors, invalid JSON, and unverified hallucinations all degrade deterministically to `FALLBACK_SUCCESS` / `VALIDATION_FAILED_FALLBACK` with zero secret exposure or leaked claims.
- Missing `.keras` or JSON artifacts (isolated `tmp_path` injection) raise clean `FileNotFoundError` / `None` for the missing deep model while keeping statistical baselines and unaffected dashboard pages fully functional.
- Inverted dates raise clear validation warnings (`st.warning`), zero-row slices return `empty = True` without divide-by-zero errors, and runaway SQL raises `QueryTimeoutError` (`0.02s` fixture).

---

## 20. Automated Test Results
- **Phase 16 Additions:** `14` tests in `tests/test_system_integration.py` + `12` tests in `tests/test_system_regression.py` (`26` new non-trivial tests, all Gemini live calls mocked).
- **Regression Suite Total:** Executed after all code edits (`pytest -v`) -> verified full pass across all modules (`tests/test_dashboard.py` + `tests/test_system_integration.py` + `tests/test_system_regression.py` = `58/58` passed; full suite executed cleanly in final step below with `15` pre-existing Keras/NumPy warnings).

---

## 21. Evaluation Charts and Visual Screenshots
- **10 Quantitative Evaluation Charts (`data/processed/evaluation_charts/`):**
  - `01_forecasting_mae_comparison.png`, `02_forecasting_rmse_comparison.png`, `03_forecasting_actual_vs_predicted.png`
  - `04_anomaly_precision_recall_f1.png`, `05_anomaly_confusion_matrices.png`
  - `06_rag_retrieval_metrics.png`, `07_investigator_metrics.png`
  - `08_assistant_offline_vs_live.png`, `09_component_response_latency.png`, `10_e2e_and_phase_test_growth.png`
- **15 Live Browser Screenshots (`docs/screenshots/`):**
  - Desktop `1440×900` captures for all `10` SmartBI pages (`01_executive_overview` through `10_system_health`), responsive viewport checks (`1440×900`, `1280×720`, `1024×768`, `390×844`), and `interactive_copilot_revenue.png`.

---

## 22. Limitations
1. **Small Forecasting History (`n=48` months):** Insufficient depth for deep neural sequence learning relative to strong annual Q4 seasonality.
2. **Unlabelled Real Anomalies:** Superstore lacks native anomaly ground truth; Phase 11 precision/recall reflects synthetic injections only, and univariate daily models fail to detect downward drops amidst `221` zero-sales days.
3. **Observational Association Only:** Discount-band losses and regional deltas show historical accounting contributions, not causal price elasticity or external factors (marketing, stockouts, logistics).
4. **LLM Nondeterminism & Rate Limits:** Gemini Free Tier (`15` RPM) requires bounded pacing; automated claim checks still allowed `1/8` live failure (`ins_22`) requiring fallback, and cannot guarantee 100% open-ended semantic accuracy.
5. **Local Prototype Concurrency:** `@st.cache_resource` shares read-only singletons across threads locally (`check_same_thread=False`), not stress-tested under concurrent multi-user production load.

---

## 23. Threats to Evaluation Validity
- **Small Sample Sizes:** `n=12` monthly test points for forecasting and `n=8` bounded live Gemini evaluation queries leave variance intervals wide.
- **Synthetic Test Surrogates:** Synthetic anomaly events (`positive_spike`, `abnormal_volatility`, etc.) approximate plausible irregularities rather than true labelled fraud/error events.
- **Frozen vs Fresh-Clone Drift:** `clean_machine_tested` remains `False` until a clean-clone container/VM build is tested in Phase 17 (`README.md` Quick Setup currently assumes pre-built local artifacts and should document exact rebuild scripts `load_database.py`, `prepare_time_series.py`, `train_forecasting.py`, `train_anomaly_detector.py`, `build_knowledge_base.py`).

---

## 24. Reproducibility Instructions
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check
python scripts/verify_database.py
python scripts/evaluate_end_to_end.py
python scripts/benchmark_performance.py --runs 5
python scripts/audit_project.py
python scripts/verify_dashboard_browser.py
python scripts/evaluate_system.py
python -m pytest -v
```

---

## 25. Final Technical Conclusion
SmartBI successfully operates as **one unified, evidence-grounded Business Intelligence system** combining read-only SQLite, AST SQL safety, Gemini Text-to-SQL (`100%` gold accuracy), independent deterministic analytics (`20/20` reference parity), honest deep-learning vs baseline evaluation (`Seasonal Naive` beating `LSTM`; adaptive `robust_rolling_zscore` vs `1D-CNN` precision trade-offs), persistent ChromaDB RAG (`MRR 0.9773`), offline SQL Root Cause Investigation (`17/17` contributor accuracy), evidence-validated Copilot (`18/18` E2E PASS, `7/7` security checks, `10/10` browser-verified SaaS dashboard pages), and zero fabricated metrics. Phase 17 remains cleanly deferred for final fresh-clone documentation polish and Phase 18 for demo/viva preparation.
