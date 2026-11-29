# Evaluation Results Summary (`RESULTS_SUMMARY.md`)

> **Methodology Integrity Notice:** Incompatible metrics (forecasting USD errors, synthetic anomaly F1, dense RAG `Recall@k`, SQL execution accuracy, live Gemini synthesis, and `pytest` counts) measure separate sub-problems and are **never blended into a single aggregate AI accuracy score**. Previously executed frozen benchmarks are explicitly distinguished from live Phase 16–17 checks.

---

## 1. Verified Dataset & Financial KPIs (Live Verified)
- **Source:** [`data/raw/Sample - Superstore.csv`](../data/raw/Sample%20-%20Superstore.csv) -> [`data/business_intelligence.db`](../data/business_intelligence.db) (`scripts/verify_database.py` — **PASS**)
- **Counts:** `9,994` line items | `5,009` orders | `793` customers | `1,862` products | `632` locations (`2014-01-03` to `2017-12-30`).
- **Financials:** Total Revenue **`$2,297,200.86`** | Total Profit **`$286,397.02`** | Profit Margin **`12.47%`** | Quantity **`37,873`** | AOV **`$458.61`** | Repeat Customers **`781` (`98.49%`)**.
- **Category Revenue:** Technology `$836,154.03` | Furniture `$741,999.80` | Office Supplies `$719,047.03`.
- **Independent Reference Parity (`scripts/evaluate_system.py`):** **`20/20` (`100.0%`) PASS**.

---

## 2. Frozen Subsystem Benchmarks (Reused Without Retraining)

| Subsystem | Benchmark & Sample Size | Key Measured Metrics | Honest Caveat / Source Artifact |
|---|---|---|---|
| **Text-to-SQL** (Phase 7) | `30` gold questions (`gemini-3.5-flash-lite`) | Execution Accuracy: **`100.00%` (`30/30`)**; Avg Gemini `2,534.48 ms`; Avg SQL `6.96 ms` | Free Tier `15` RPM limit (`data/processed/text_to_sql_eval_results.json`) |
| **Forecasting** (Phase 10) | `2017` Unseen Monthly Split (`n=12` months) | **`seasonal_naive`**: MAE **`$15,467.89`**, RMSE **`$18,985.70`**, sMAPE `28.77%` vs **`lstm`** (`329` params): MAE **`$21,434.01`**, RMSE `$28,778.11`, sMAPE `36.17%` | `24` train months + `lag_12 r=0.8469` favors Seasonal Naive (`models/forecasting/forecasting_metrics.json`) |
| **Anomaly Detection** (Phase 11) | `2017` Synthetic-Injected Daily Copy (`seed=202`, `n=364`, `29` perturbations) | `cnn_autoencoder` (`114` params): P `0.3333`, R **`0.6207`**, F1 `0.4337`, PR-AUC `0.4245` vs `robust_rolling_zscore`: P **`0.8095`**, R `0.5862`, F1 **`0.6800`**, PR-AUC `0.5498` | **Synthetic injections only**; `0%` recall on downward drops amidst `221` zero-sales days (`models/anomaly/anomaly_metrics.json`) |
| **RAG Knowledge Base** (Phase 12) | `22` supported + `4` unsupported queries (`36` docs / `62` chunks) | `Recall@1 = 0.5985`, `Recall@3 = 0.9091`, **`Recall@5 = 0.9621`**, **`MRR = 0.9773`**, `Hit@5 = 1.0000`, median latency `15.43 ms` | Raw dense cosine similarity rejected `2/4` off-topic queries; `ScopeValidator` blocks them (`data/processed/rag_evaluation_results.json`) |
| **Root Cause Investigator** (Phase 13) | `17` SQL-verified benchmark scenarios | Completion `1.0000`, Validation `1.0000`, Financial Reconciliation `1.0000`, **Top-1/Top-3 Hit Rate `1.0000`**, avg latency `0.4067 s` | Accounting driver attribution only; no causal proof (`data/processed/investigation_evaluation_results.json`) |
| **Unified Assistant — Offline** (Phase 14) | `34` offline + `7` adversarial scenarios | Intent/Routing/Completion/Validation/Citations/Fallback = **`1.0000`**, Adversarial caught **`7/7`**, avg `221.96 ms` | Deterministic narrative fallback only (`data/processed/insights_evaluation_results.json`) |
| **Unified Assistant — Live Gemini** (Phase 14) | `8` live `gemini-3.5-flash-lite` queries | Intent/Routing/Citations = `1.0000`, Live Validated Completion = **`0.8750`** (`7/8` `SUCCESS` + `1/8` safe `VALIDATION_FAILED_FALLBACK` on `ins_22`), avg `4,246.36 ms`, `1.25` calls/q | Preserves `ins_22` non-Gemini success honestly (`data/processed/insights_live_evaluation_results.json`) |

---

## 3. Newly Executed Phase 16–17 Verification Summary

| Verification Suite | Scope | Result | Source Artifact |
|---|---|---|---|
| **End-to-End Integration** | `18` UI `AppTest` + backend workflows | **`18/18 PASS`** (`14.798s`) | `data/processed/end_to_end_evaluation.json` |
| **Security & Privacy Audit** | Read-only DB, Git exclusions, PII mask, `rejected_reasons` redaction, HTML escaping, isolation | **`7/7 PASS`** (`25/25` SQL attacks blocked) | `data/processed/security_audit_results.json` |
| **Browser Visual Check** | Isolated Headless Chrome CDP across `10` pages, `4` viewports (`0 px` overflow), `2` clicks | **`PASS`** (`15` PNG screenshots) | `data/processed/browser_verification_results.json` |
| **Performance Profile** | Cold startup `18,524.57 ms`; `@st.cache_data` overview `507.84 ms -> 1.27 ms` median (`398×`); Offline assistant `55.00 ms` | Measured CPU-only (`i5-12450H`, `15.68 GB` RAM) | `data/processed/performance_benchmark.json` |
| **Full Automated Test Suite** | Complete `pytest -v` regression (`Phases 1–16`) | **`359 passed, 15 warnings`** | `tests/` (verified after all code edits) |
