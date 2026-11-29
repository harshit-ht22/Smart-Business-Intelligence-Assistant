# Phase 15: SmartBI Streamlit Dashboard

## 1. Application Architecture
**SmartBI — Smart Business Intelligence Assistant** (`app.py` + `app/`) delivers an interactive light-mode SaaS BI workspace unifying all backend engines built in Phases 1–14 without duplicating SQL, ML, or validation logic in UI code.

```mermaid
flowchart TD
    Entry["app.py (st.set_page_config, init_session_state, inject_smartbi_theme)"] --> Sidebar["app/components/filters.py (Grouped Navigation + Context-Aware Global Filters + Status Badges)"]
    Sidebar --> Registry["app/service_registry.py (@st.cache_resource singletons + @st.cache_data loaders)"]
    Sidebar --> W1["Executive Overview (AnalyticsService + 6 Plotly Charts)"]
    Sidebar --> W2["AI Business Copilot (BusinessAssistantService + Isolated Session History)"]
    Sidebar --> W3["Business Analytics (5 Tabs: Sales, Products, Regions, Customers, Discounts)"]
    Sidebar --> P1["Sales Forecasting (ForecastingService: Seasonal Naive vs LSTM)"]
    Sidebar --> P2["Anomaly Monitor (AnomalyDetectionService -> Investigate Handoff)"]
    Sidebar --> P3["Root Cause Investigator (RootCauseInvestigatorService + Optional AI Summary)"]
    Sidebar --> K1["Knowledge Explorer (RAGService + ChromaDB Search & Doc Viewer)"]
    Sidebar --> K2["Model Performance (Phase 16 Consolidated Matrix + 6 Frozen Benchmark Tabs)"]
    Sidebar --> K3["Data Explorer (Read-Only DatabaseService + SQLSafetyValidator + Masked CSV)"]
    Sidebar --> K4["System Health (Readiness & Explicit Live Gemini Connectivity Probe)"]
```

---

## 2. Design System & Navigation
- **Light Theme Tokens** (`.streamlit/config.toml` & `app/theme.py`): Canvas `#F6F8FC`, Surface `#FFFFFF`, Border `#E2E8F0`, Primary Accent `#244BDB`, Text `#172033`, Secondary `#64748B`, Positive `#15803D`, Negative `#DC2626`, Warning `#D97706`.
- **10 Grouped Pages** (`app/navigation.py`):
  - *Workspace*: `Executive Overview`, `AI Business Copilot`, `Business Analytics`
  - *Predictive Intelligence*: `Sales Forecasting`, `Anomaly Monitor`, `Root Cause Investigator`
  - *Knowledge and System*: `Knowledge Explorer`, `Model Performance`, `Data Explorer`, `System Health`

---

## 3. Caching, State Isolation, & Performance
- **`@st.cache_resource`**: Caches `DatabaseService`, `AnalyticsService`, `ForecastingService` (Keras LSTM), `AnomalyDetectionService` (Keras 1D-CNN), `RAGService` (CPU `all-MiniLM-L6-v2` + ChromaDB client), `RootCauseInvestigatorService`, and `BusinessAssistantService` across Streamlit reruns.
- **`@st.cache_data(ttl=300)`**: Caches deterministic SQLite dropdown options, filtered overview KPI/chart bundles, and frozen evaluation JSON files.
- **Session Isolation**: Copilot conversation state (`copilot_session_id`, `copilot_context`, `copilot_messages`) lives strictly inside per-user `st.session_state` and never re-calls Gemini on ordinary UI reruns.

---

## 4. Security & Analytical Honesty Controls
- Read-only SQLite access enforced via `DatabaseService` + `SQLSafetyValidator`; `DROP`, `DELETE`, `UPDATE`, `PRAGMA` queries are blocked cleanly.
- `customer_name` is excluded/masked in Data Explorer previews and default customer analytics exports.
- Post-2017 forecasts are labeled hypothetical historical-data projections without confidence intervals; Phase 10's honest comparison (`Seasonal Naive` MAE `$15,467.89` vs `LSTM` `$21,434.01`) is preserved.
- Anomaly flags are labeled unverified statistical candidates (never confirmed fraud) with documented drop-detection caveats.
- `.env` credentials are never displayed; System Health separates *Configured* from *Live-Verified* and checks live API connectivity only on explicit user button click.

---

## 5. Launching the Application
```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```
Default local URL: `http://localhost:8501`

---

## 6. Verification Results & Limitations
- **Live Server Probe**: `python -m streamlit run app.py --server.port 8501 --server.headless true` started Uvicorn on `:::8501`; `GET /` returned HTTP `200` and `GET /_stcore/health` returned `ok`.
- **Automated Streamlit `AppTest` + Integration Suite**: `32/32` tests in `tests/test_dashboard.py` plus `26/26` tests in `tests/test_system_integration.py` and `tests/test_system_regression.py` passed (`58/58` combined UI/system tests), covering all 10 pages, sidebar navigation, Overview KPIs (`$2,297,200.86`, `$286,397.02`, `5,009`, `793`), Copilot submission & rerun no-duplicate-API-call guard, fallback sanitization, Forecasting, Anomaly -> Investigator handoff, RAG Explorer, Data Explorer (`customer_name` masked, mutations blocked), Model Performance Phase 16 section, and System Health.
- **Isolated Headless Chrome CDP Verification (Phase 16 Resolved)**: Executed via `scripts/verify_dashboard_browser.py` using an isolated temporary Chrome profile (`HeadlessChrome` SwiftShader compositor) against live localhost Streamlit: `10/10` pages rendered with `0` console errors, `0` page exceptions, and `0 px` horizontal overflow across `1440×900`, `1280×720`, `1024×768`, and `390×844` viewports; verified live Copilot starter prompt click (`$2,297,200.86 USD`, `Verified Grounded Response`) and Anomaly Monitor -> Root Cause Investigator handoff click; saved `15` actual PNG screenshots under `docs/screenshots/` (`data/processed/browser_verification_results.json`). Note: Personal Chrome profile `DevToolsActivePort` (`chrome://inspect`) remains untouched on the host.
