# Smart Business Intelligence Assistant (`SmartBI`)

An integrated, evidence-grounded Business Intelligence system built on **Python 3.12**, unifying a normalized **SQLite** database (`Sample - Superstore`), **AST-validated Text-to-SQL** (`Gemini` + `sqlglot`), deterministic analytical aggregations, **Forecasting** (`Seasonal Naive` & baselines vs `Keras LSTM`), **Anomaly Detection** (`1D-CNN Autoencoder` vs rolling statistical baselines), local **RAG** (`ChromaDB` + `all-MiniLM-L6-v2`), an offline **Root Cause Investigator**, an evidence-checked narrative assistant, and a **10-page Streamlit dashboard**.

---

## Business Problem & Proposed Solution

- **Business Problem:** Non-technical stakeholders struggle to write SQL joins across transactional databases, and raw dashboards alone do not detect statistical anomalies, explain multi-dimensional performance drivers, or audit LLM narratives against fabricated financial claims.
- **Proposed Solution:** SmartBI routes natural-language questions through an allowlisted orchestration layer backed strictly by read-only SQLite queries, causal deep-learning/statistical models, and persistent ChromaDB domain docs—validating every numerical claim, date, citation, and methodological rule before displaying answers.

---

## Key Features

- **Read-Only Normalized Database & SQL Guardrails:** 5 normalized SQLite tables (`9,994` line items, `5,009` orders) protected by `sqlglot` AST allowlisting, SQLite `?mode=ro` URI, `PRAGMA query_only = ON`, restrictive `set_authorizer`, row caps (`SQL_MAX_ROWS=1000`), and timeouts.
- **Schema-Grounded Text-to-SQL:** Structured JSON SQL generation (`GeminiClient`) passing `SQLSafetyValidator` before execution (`30/30` gold accuracy).
- **Deterministic Business Analytics Engine:** Multi-dimensional KPIs, monthly/quarterly/yearly trends, product/region/segment rankings, discount bands, and dynamic sidebar filters matching independent raw SQL (`20/20` parity).
- **Honest Forecasting & Anomaly Detection:** Evaluates simple statistical baselines side-by-side against CPU Keras `LSTM` (`329` params) and `1D-CNN Autoencoder` (`114` params) using strictly chronological splits and synthetic test injections.
- **ChromaDB RAG & Offline Root Cause Investigator:** Retrieves citations from `36` curated BI Markdown documents (`62` chunks) and executes read-only SQL drill-downs with exact Bennet `Orders × AOV` decomposition (`17/17` contributor accuracy).
- **Evidence-Checked AI Copilot & Offline Fallback:** Audits Gemini explanations against verified evidence IDs and scalar values, redacts unverified claims (`'[REDACTED_UNVERIFIED_CLAIM]'`), and falls back cleanly without an API key.

---

## Dashboard Screenshots

| Executive Overview (`1440×900`) | AI Business Copilot (`Verified Grounded Response`) |
|---|---|
| ![Executive Overview](docs/screenshots/01_executive_overview_1440x900.png) | ![AI Business Copilot](docs/screenshots/interactive_copilot_revenue.png) |

| Sales Forecasting (`Seasonal Naive` vs `LSTM`) | Model Performance (`Phase 16 Matrix`) |
|---|---|
| ![Sales Forecasting](docs/screenshots/04_sales_forecasting_1440x900.png) | ![Model Performance](docs/screenshots/08_model_performance_1440x900.png) |

*(Additional views including Business Analytics, Anomaly Monitor, Root Cause Investigator, Knowledge Explorer, Data Explorer, System Health, and mobile `390×844` layout are available in [`docs/screenshots/`](docs/screenshots/).)*

---

## System Architecture & Workflow

```text
User Question / Filters (Streamlit 10-Page UI)
  └─> ScopeValidator (Blocks off-topic & SQL/secret probes)
        └─> IntentClassifier & ServiceRouter (17 allowlisted service calls)
              ├─> TextToSQLService ──> SQLSafetyValidator ──> DatabaseService (?mode=ro)
              ├─> AnalyticsService / RootCauseInvestigatorService ──> DatabaseService
              ├─> ForecastingService (Baselines / LSTM) & AnomalyDetectionService (Z-Score / 1D-CNN)
              └─> RAGService (all-MiniLM-L6-v2 -> ChromaDB)
                    └─> EvidenceBuilder ──> InsightGenerator (Gemini) ──> ResponseValidator / Fallback
```

Full architectural breakdown & 15 editable Mermaid diagrams: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/diagrams/`](docs/diagrams/).

---

## Technology Stack

- **Runtime & Environment:** Python `3.12.10` (`.venv` on Windows PowerShell), `python-dotenv`
- **Database & Security:** SQLite 3, `sqlglot`, `pandas`, `numpy`
- **Deep Learning & Classical ML:** TensorFlow `2.21.0` / Keras `3.15.1` (CPU), `scikit-learn`
- **LLM & Retrieval (RAG):** Google `google-genai` SDK (`gemini-3.5-flash-lite`), `chromadb`, `sentence-transformers` (`all-MiniLM-L6-v2` CPU)
- **Visualization, UI & QA:** Streamlit, Plotly, Matplotlib, `pytest` (`AppTest`)

---

## Dataset Overview

- **Dataset:** Sample Superstore Sales (`data/raw/Sample - Superstore.csv`, placed locally by user).
- **Schema:** Normalized 5-table SQLite database (`customers`: `793`, `locations`: `632`, `products`: `1,862`, `orders`: `5,009`, `order_items`: `9,994`; spanning `2014-01-03` to `2017-12-30`).
- **Verified Totals:** Total Revenue `$2,297,200.86` | Total Profit `$286,397.02` | Profit Margin `12.47%` | Quantity `37,873` | AOV `$458.61`.

---

## Quick Setup & Run (Windows PowerShell)

Full detailed instructions: [`docs/INSTALLATION.md`](docs/INSTALLATION.md).

```powershell
# 1. Create & activate Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python hello_env.py

# 2. Install & verify dependencies
pip install -r requirements.txt
pip check

# 3. Configure environment (leave placeholder key for offline mode, or set GEMINI_API_KEY for live Gemini)
Copy-Item .env.example .env

# 4. Place Sample Superstore CSV at data/raw/Sample - Superstore.csv, then build DB, models & RAG store
python scripts/inspect_dataset.py
python scripts/load_database.py
python scripts/verify_database.py
python scripts/prepare_time_series.py
python scripts/train_forecasting.py
python scripts/train_anomaly_detector.py
python scripts/build_knowledge_base.py

# 5. Optional live Gemini connectivity check
python scripts/test_gemini_connection.py

# 6. Run automated tests & launch SmartBI Dashboard
python -m pytest -v
python -m streamlit run app.py
```

---

## Evaluation Summary

Full evidence tables, methodologies, & hardware profile: [`docs/SYSTEM_EVALUATION.md`](docs/SYSTEM_EVALUATION.md) and [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md). *(Incompatible subsystem metrics are reported strictly separately.)*

| Component | Benchmark | Key Measured Result | Notes / Limitations |
|---|---|---|---|
| **Database & Analytics** | CSV Parity (`9,994` rows) & `20` Raw-SQL Checks | **`100%` Parity (`20/20`)**, `0` FK errors | `32` multi-name `product_id`s canonicalized cleanly |
| **SQL Safety** | `25` Attack Vectors + Timeout Fixture | **`25/25` Blocked**, `QueryTimeoutError` enforced | Prototype defense-in-depth, not prod pentest |
| **Text-to-SQL** (Frozen) | `30` Gold Questions (`gemini-3.5-flash-lite`) | **`100.00%` (`30/30`)**, `2,534.48 ms` avg Gemini | `15` RPM Free Tier quota limit |
| **Forecasting** (Frozen) | `2017` Unseen Monthly Test (`n=12`) | **`seasonal_naive` `\$15,467.89` MAE** vs `lstm` `\$21,434.01` | Small `n=24` train size favors Seasonal Naive |
| **Anomaly Detection** (Frozen) | `2017` Synthetic Injections (`seed=202`, `n=364`) | `cnn_autoencoder` F1 `0.4337` (Rec `0.6207`) vs `robust_rolling_zscore` F1 **`0.6800`** | **Synthetic labels only**; `0%` drop recall amidst zero days |
| **RAG Knowledge Base** | `22` Supported Queries (`36` docs / `62` chunks) | `Recall@5 = 0.9621`, `MRR = 0.9773`, `15.43 ms` median | Off-topic queries blocked upstream by `ScopeValidator` |
| **Root Cause Investigator** | `17` SQL Scenarios + `6` Live Runs | **`1.0000`** Top-1/Top-3 Hit & Recon (`0.4067 s` avg) | Accounting driver attribution, not causal proof |
| **Unified AI Assistant** | `34` Offline + `8` Live Gemini | Offline `34/34` (`221.96 ms`); Live **`7/8` (`0.875`)** | `ins_22` safely degraded via `VALIDATION_FAILED_FALLBACK` |
| **System E2E / Security / UI** | `18` E2E + `7` Sec + `10` Browser Pages | **`18/18` E2E**, **`7/7` Sec**, **`10/10` Chrome CDP (`0 px` overflow)** | Full regression suite: **`359 passed`** (`15` TF/Keras warnings) |

---

## Project Folder Structure

```text
app.py              SmartBI Streamlit entry point
app/                Theme tokens, formatters, navigation, state, caching, Plotly charts, components, & 10 views
.streamlit/         Light SaaS Streamlit config.toml
config/             Settings & .env loader (config/settings.py)
data/               Raw Superstore CSV & processed benchmark artifacts (git-ignored)
database/           Normalized schema.sql & read-only DatabaseService
services/           sql_safety, text_to_sql, analytics, forecasting, anomaly_detection, investigator, insights
models/             Saved Keras LSTM & 1D-CNN artifacts + metrics JSON (git-ignored)
rag/                36 Markdown knowledge docs, persistent ChromaDB store (git-ignored), & RAGService
scripts/            DB loader/verifier, training, evaluation, benchmarking, audit, & browser verification scripts
tests/              Full pytest suite (359 tests across unit, UI AppTest, integration, & regression)
docs/               Phase technical docs, diagrams/, screenshots/, installation, architecture, & final report
```

---

## Security Controls & Known Limitations

- **Security:** AST query validation (`SQLSafetyValidator`), SQLite `?mode=ro` + `PRAGMA query_only` + restrictive authorizer, `ScopeValidator` off-topic/injection filter, PII-free `Data Explorer` customer export, sanitized `rejected_reasons`, `html.escape`, and git-ignored `.env` secrets. Designed as **defense-in-depth for an academic prototype**—not an authenticated multi-tenant production deployment.
- **Key Limitations:** Small `48`-month history limits LSTM accuracy; synthetic anomaly benchmarks do not represent verified real-world fraud; univariate detectors miss downward sales drops; discount-tier losses show descriptive correlations rather than causal proof; automated validation checks numeric scalars/IDs but cannot claim `100%` open-ended hallucination immunity.
- **Future Scope (Not Implemented):** Fresh real-time data pipelines, multivariate/external-feature forecasting, role-based user authentication, and containerized cloud deployment.

---

## Documentation Index

- [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) | [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | [`docs/DATABASE_SCHEMA.md`](docs/DATABASE_SCHEMA.md) | [`docs/SERVICE_REFERENCE.md`](docs/SERVICE_REFERENCE.md)
- [`docs/ML_MODELS.md`](docs/ML_MODELS.md) | [`docs/RAG_KNOWLEDGE_BASE.md`](docs/RAG_KNOWLEDGE_BASE.md) | [`docs/ROOT_CAUSE_INVESTIGATOR.md`](docs/ROOT_CAUSE_INVESTIGATOR.md)
- [`docs/SYSTEM_EVALUATION.md`](docs/SYSTEM_EVALUATION.md) | [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md)
- [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md)
