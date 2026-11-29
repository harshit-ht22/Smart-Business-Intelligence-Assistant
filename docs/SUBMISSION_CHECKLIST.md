# Submission Readiness Checklist & Screenshot Manifest (`SUBMISSION_CHECKLIST.md`)

---

## 1. Repository & Documentation Readiness Status

| Deliverable | Path / Location | Status | Notes |
|---|---|---|---|
| Portfolio README | [`README.md`](../README.md) | Ready | Rewritten for Phase 17 with screenshots, setup, stack, evaluation, & limitations |
| Installation Guide | [`docs/INSTALLATION.md`](INSTALLATION.md) | Ready | Full PowerShell setup + isolated artifact rebuild sequence |
| System Architecture | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) | Ready | Complete 6-layer data flow & actual class mapping |
| Editable System Diagrams (`15`) | [`docs/diagrams/`](diagrams/) | Ready | `.mmd` sources (`01`–`15`) aligned to codebase |
| Database Documentation | [`docs/DATABASE_SCHEMA.md`](DATABASE_SCHEMA.md) & [`docs/DATA_REPORT.md`](DATA_REPORT.md) | Ready | Normalized 5-table schema, integrity checks, CSV parity |
| ML Models Documentation | [`docs/ML_MODELS.md`](ML_MODELS.md), [`FORECASTING.md`](FORECASTING.md), [`ANOMALY_DETECTION.md`](ANOMALY_DETECTION.md) | Ready | Forecasting & anomaly comparisons without exaggerations |
| RAG & AI Insight Docs | [`docs/RAG_KNOWLEDGE_BASE.md`](RAG_KNOWLEDGE_BASE.md), [`AI_INSIGHT_GENERATION.md`](AI_INSIGHT_GENERATION.md) | Ready | `36` docs / `62` chunks, validation & fallback specs |
| Root Cause Investigator Docs | [`docs/ROOT_CAUSE_INVESTIGATOR.md`](ROOT_CAUSE_INVESTIGATOR.md) | Ready | 10 workflows, Bennet decomp, `17/17` benchmark |
| Python Service Reference | [`docs/SERVICE_REFERENCE.md`](SERVICE_REFERENCE.md) | Ready | All 10 backend Python facades & public methods |
| User Manual | [`docs/USER_GUIDE.md`](USER_GUIDE.md) | Ready | Non-technical walkthrough with real UI figures |
| System Evaluation & Results | [`docs/SYSTEM_EVALUATION.md`](SYSTEM_EVALUATION.md) & [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) | Ready | Verified tables, 10 Matplotlib charts, E2E & security results |
| Troubleshooting Guide | [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | Ready | Real observed Windows/TF/Gemini/Streamlit resolutions |
| Final Academic Report Source | [`docs/FINAL_PROJECT_REPORT.md`](FINAL_PROJECT_REPORT.md) | Ready | Complete Chapters 1–10 + Math + References + Appendices |
| Final Rendered PDF Report | `docs/submission/SmartBI_Final_Project_Report.pdf` | Ready | Generated via Chrome A4 print-to-PDF (`Times New Roman 12pt`, embedded figures & running page numbers) |
| Editable `.docx` Report | `docs/submission/SmartBI_Final_Project_Report.docx` | **UNAVAILABLE** | `python-docx`, `pandoc`, `LibreOffice`, and MS Word COM are absent on host; `.md` + `.pdf` provided |
| Source Code & `.env.example` | [`app.py`](../app.py), `services/`, `rag/`, `database/`, `.env.example`, `requirements.txt` | Ready | No committed `.env` secrets or raw/model dumps in Git |
| Automated Tests | `tests/` (`359 passed`) | Ready | Backend unit, security, `AppTest` UI, E2E, & regression |
| Final Presentation / Viva Script | Phase 18 (`docs/PRESENTATION*`, demo script) | **Pending Phase 18** | Intentionally deferred per phased roadmap |

---

## 2. Manual Student Inputs Required Before University Submission
Review [`docs/FINAL_PROJECT_REPORT.md`](FINAL_PROJECT_REPORT.md) and replace clearly marked placeholders with official institutional details:
- `[PLACEHOLDER: University / Institute Name]`
- `[PLACEHOLDER: Department of Computer Science & Engineering]`
- `[PLACEHOLDER: Faculty Guide Name & Designation]`
- `[PLACEHOLDER: Head of Department Name]`
- `[PLACEHOLDER: Academic Session / Submission Month & Year]`
- Official Certificate & Declaration approval pages, student signature, guide signature, and Head of Department signature (according to your university's exact Word/front-matter template).
- Never attach `.env` or `GEMINI_API_KEY` when zipping or uploading submission archives.

*(Verified fields populated directly from approved Project Synopsis PDF: Student Name `Harshit Thakur`, Roll No. `2415001883`, Course `B.Tech CSE, 3rd Year`, Section `NY`, Project Title `Smart Business Intelligence Assistant`, Additional Subject Group `Database for Data Science & Deep Learning-LLM`.)*

---

## 3. Verified Browser Screenshot Manifest (`docs/screenshots/`)

| Filename | Page / Flow | Viewport | Capture Date (UTC) | Demonstrated Functionality | Status |
|---|---|---|---|---|---|
| `01_executive_overview_1440x900.png` | Executive Overview | `1440x900` | `2026-11-29` | Verified KPIs (`$2,297,200.86`, `$286,397.02`), navigation, filter banner | Verified |
| `02_ai_business_copilot_1440x900.png` | AI Business Copilot | `1440x900` | `2026-11-29` | Starter prompt buttons, Gemini toggle, isolated session tag, chat box | Verified |
| `03_business_analytics_1440x900.png` | Business Analytics | `1440x900` | `2026-11-29` | 5 analytics tabs, Top-N slider, trend granularity switcher | Verified |
| `04_sales_forecasting_1440x900.png` | Sales Forecasting | `1440x900` | `2026-11-29` | Historical actuals, post-2017 dashed projection, Seasonal Naive vs LSTM MAE | Verified |
| `05_anomaly_monitor_1440x900.png` | Anomaly Monitor | `1440x900` | `2026-11-29` | Daily scoring chart, candidate flag banner, Investigator handoff button | Verified |
| `06_root_cause_investigator_1440x900.png` | Root Cause Investigator | `1440x900` | `2026-11-29` | Reconciled SQL drill-downs, Bennet Orders × AOV decomposition | Verified |
| `07_knowledge_explorer_1440x900.png` | Knowledge Explorer | `1440x900` | `2026-11-29` | `36` docs / `62` chunks KPIs, semantic search results & citations | Verified |
| `08_model_performance_1440x900.png` | Model Performance | `1440x900` | `2026-11-29` | Phase 16 Consolidated Evaluation KPIs & component table + 6 benchmark tabs | Verified |
| `09_data_explorer_1440x900.png` | Data Explorer | `1440x900` | `2026-11-29` | Approved table counts, paginated preview, read-only SQL sandbox | Verified |
| `10_system_health_1440x900.png` | System Health | `1440x900` | `2026-11-29` | DB, LSTM, CNN, ChromaDB, & redacted Gemini configuration status | Verified |
| `viewport_overview_1440x900.png` | Executive Overview | `1440x900` | `2026-11-29` | Wide desktop viewport (`0 px` horizontal overflow) | Verified |
| `viewport_overview_1280x720.png` | Executive Overview | `1280x720` | `2026-11-29` | Standard laptop viewport (`0 px` horizontal overflow) | Verified |
| `viewport_overview_1024x768.png` | Executive Overview | `1024x768` | `2026-11-29` | Compact tablet/laptop viewport (`0 px` horizontal overflow) | Verified |
| `viewport_overview_390x844.png` | Executive Overview | `390x844` | `2026-11-29` | Mobile stacked KPI cards (`0 px` horizontal overflow) | Verified |
| `interactive_copilot_revenue.png` | AI Business Copilot | `1440x900` | `2026-11-29` | Live click output confirming `$2,297,200.86 USD` + provenance sections | Verified |
