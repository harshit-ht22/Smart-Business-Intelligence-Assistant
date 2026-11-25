# ROADMAP: Smart Business Intelligence Assistant

Rule: build phases in order, one at a time. Each phase ends with tests and a STOP. A later phase never starts unless the user names it.

Note on order: the SQL safety validator (Phase 6) is built BEFORE Text-to-SQL (Phase 7), so LLM-generated SQL is never executed without validation.

| # | Phase | What gets built | Done when (acceptance) |
|---|---|---|---|
| 1 | Environment | Python 3.12 check, `.venv`, `hello_env.py`, `.gitignore`, first Git commit | `python --version` is 3.12.x; `where python` points to `.venv`; `hello_env.py` prints `Venv active : True`; `.venv` not tracked; one commit. Allowed files: `hello_env.py`, `.gitignore`, `AGENTS.md`, `docs/ROADMAP.md`, `docs/PROGRESS.md` |
| 2 | Structure and config | Folder layout, `.env.example`, `requirements.txt`, `config/settings.py`, README stub | `import config.settings` works; `.env` is git-ignored; folders match AGENTS.md section 5 |
| 3 | Dataset | Superstore CSV in `data/raw/`, inspection script, data report | 9,994 rows; no missing values; totals match AGENTS.md section 4. (User downloads the CSV manually) |
| 4 | SQLite database | Normalized schema (5 tables, keys, indexes), load script | Row counts match; foreign-key check passes; total sales and profit match |
| 5 | Gemini setup | `.env` key loading, small Gemini client wrapper, connection test script | Test script returns a reply; key never printed or committed; clear error if key missing |
| 6 | SQL safety and read-only DB service | Validator + read-only query service with limits | 20+ attack queries all blocked; valid SELECT/WITH queries pass; DB opened query_only |
| 7 | Text-to-SQL | Schema-aware prompt, question -> SQL -> validate -> execute -> result | Gold set of 30 questions with expected results; report execution accuracy and failure cases honestly |
| 8 | Analytics layer | KPI and aggregate functions (totals, margins, category/region/sub-category, top products/customers, daily/weekly/monthly series) | Functions match the verified numbers; each runs fast; read-only |
| 9 | Time-series prep | Daily/weekly series, gap filling, time-ordered split | No gaps; test period strictly after train period |
| 10 | Forecasting | Baselines (seasonal-naive, ARIMA/ETS) then LSTM | Table of MAE/RMSE/sMAPE for all models using rolling-origin evaluation; honest conclusion |
| 11 | Anomaly detection | Deseasonalize, inject synthetic anomalies, z-score baseline, 1D-CNN autoencoder | Precision/recall table (CNN vs baseline) on synthetic anomalies; everything labelled synthetic |
| 12 | RAG | 30-40 short knowledge docs (KPI definitions, schema notes, glossary), chunking, embeddings, ChromaDB retrieval | Recall@k measured on 20 test questions |
| 13 | Root-cause investigator | On an anomaly, run pre-defined validated SQL drill-downs (region, category, segment, discount) and rank contributors | Injected anomaly's true source identified; hit rate measured |
| 14 | Insight layer | Gemini explanation from an evidence JSON (SQL, forecast, anomalies, RAG chunks) | Code checks that numbers in the text match the evidence; unsupported claims refused; three sections separated |
| 15 | Streamlit dashboard | KPIs, Ask box with generated SQL shown, charts, anomaly view, forecast view, insights panel | Full question-to-insight flow runs without crashing |
| 16 | Testing and evaluation | Larger gold sets, end-to-end tests, evaluation report | One table with every measured metric |
| 17 | Documentation | README (setup + run), architecture diagram, limitations, `.env.example` check | A fresh clone can be set up from the README alone |
| 18 | Demo and viva prep | Demo script (2-3 tested questions, one blocked attack), backup recording, viva Q&A | Rehearsed demo works offline-fallback and live |

## MVP (must work if time runs short)
Phases 1-8, 9, 10 (baselines + LSTM), 14, 15, plus the simple z-score anomaly baseline.
## Add after MVP
Phase 11 CNN, Phase 12 RAG, Phase 13 investigator, then polish in 16-18.

## Known risks
Small dataset (48 months), so deep models may not beat baselines; Gemini free-tier limits and downtime (keep cached demo answers); TensorFlow on Windows may need a CPU-only setup; scope creep.
