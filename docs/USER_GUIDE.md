# SmartBI User Guide (`USER_GUIDE.md`)

Welcome to **SmartBI — Smart Business Intelligence Assistant**. This guide explains how any manager, analyst, or student reviewer can use all **10 dashboard pages** without writing code or SQL.

---

## 1. Launching & Navigating SmartBI
Start the app from Windows PowerShell inside the project root:
```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser. The left sidebar contains three workflow groups:
- **WORKSPACE:** *Executive Overview*, *AI Business Copilot*, *Business Analytics*
- **PREDICTIVE INTELLIGENCE:** *Sales Forecasting*, *Anomaly Monitor*, *Root Cause Investigator*
- **KNOWLEDGE AND SYSTEM:** *Knowledge Explorer*, *Model Performance*, *Data Explorer*, *System Health*

On analytical pages (`Executive Overview`, `Business Analytics`, `Anomaly Monitor`), the sidebar also displays context-aware **Global Filters** (Date Range `2014-01-03` to `2017-12-30`, Category, Sub-Category, Region, State, Segment) and a one-click **Reset Filters** button.

![Executive Overview](screenshots/01_executive_overview_1440x900.png)
*Figure 1: Executive Overview displaying verified KPI totals (`$2,297,200.86` revenue, `$286,397.02` profit, `12.47%` margin, `5,009` orders) and sidebar navigation.*

---

## 2. Executive Overview & Business Analytics
- **Executive Overview:** Shows high-level KPI cards, monthly revenue & profit trends, category revenue vs profit shares, regional performance, and top/bottom sub-category profit bars. Change sidebar filters to zoom into any year (e.g., `2017`) or slice (`Technology` + `West`).
- **Business Analytics:** Provides 5 dedicated tabs (*Sales Performance*, *Product Analysis*, *Regional Analysis*, *Customer Analysis*, *Profitability & Discounts*) plus a Top-N ranking slider (`5`–`25`). Notice discount tiers (`0%`, `0-20%`, `20-50%`, `>50%`) report observed associations rather than proving causal price elasticity.

![Business Analytics](screenshots/03_business_analytics_1440x900.png)
*Figure 2: Multi-tab Business Analytics page with granularity switcher and ranking controls.*

---

## 3. AI Business Copilot (Natural Language & Follow-Ups)
1. Open **AI Business Copilot**.
2. Click any starter question button (e.g., *"What is our total revenue?"* or *"Which region is most profitable?"*) or type your own business question in the bottom chat box.
3. Ask natural follow-up questions like *"What about profit for that segment?"* — Copilot remembers bounded per-session filters inside your current browser tab without leaking across sessions.
4. Expand **Supporting Evidence, Citations, SQL & Limitations** beneath any reply to inspect:
   - Exact **Database & Investigation Facts** with `Evidence ID`s,
   - **Recommendations** tied to verified metrics,
   - **Knowledge Citations** from the RAG store,
   - **SQL & Validation Audit** (including whether Gemini passed or fell back deterministically),
   - **Limitations**.
5. **Offline Mode:** Toggle off *"Enable Gemini Grounded Narrative Synthesis"* (or run without a Gemini API key) to inspect verified SQL/ML/RAG fallback answers (`Verified Deterministic Fallback`) at zero API cost.

![AI Business Copilot Verified Response](screenshots/interactive_copilot_revenue.png)
*Figure 3: Live Gemini grounded response verifying `$2,297,200.86 USD` alongside separated facts and expandable audit tabs.*

---

## 4. Forecasting, Anomaly Monitor, & Root Cause Investigator
- **Sales Forecasting:** Choose any of the 7 models (`seasonal_naive`, `lstm`, `moving_average_3`, etc.) and horizon (`1`, `3`, or `6` months). Note the explicit scope banner: `seasonal_naive` outperformed `lstm` on `2017` test MAE (`$15,467.89` vs `$21,434.01`), and forecasts past `2017-12` are hypothetical projections without confidence intervals.
- **Anomaly Monitor:** Inspect causal daily scores from `cnn_autoencoder` (`110` historical flags) or `robust_rolling_zscore`. **Flags mark unverified statistical candidates, not confirmed fraud.** Pick any flagged date (e.g., `2014-03-18`) and click **Investigate in Root Cause Investigator**.
- **Root Cause Investigator:** Runs read-only multi-dimension SQL drill-downs, Bennet `Orders × AOV` decomposition, discount-tier margin checks, and RAG citations. Category, Region, Product, and Segment driver tables are displayed strictly one dimension at a time so overlapping factors are never double-counted.

![Sales Forecasting](screenshots/04_sales_forecasting_1440x900.png)
*Figure 4: Sales Forecasting page displaying historical monthly actuals, dashed post-2017 projection, and baseline vs LSTM errors.*

---

## 5. Knowledge Explorer, Model Performance, Data Explorer, & System Health
- **Knowledge Explorer:** Search the 36-document business glossary (`62` chunks, `all-MiniLM-L6-v2`) with category filters and top-K slider.
- **Model Performance:** Review the **Consolidated System Evaluation (Phase 16)** matrix alongside 6 benchmark tabs without blended fake accuracy scores.
- **Data Explorer & CSV Export:** Inspect approved tables (`orders`, `order_items`, `products`, `customers`, `locations`) paginated (`25`–`100` rows) or test read-only `SELECT` / `WITH` queries in the SQL sandbox. On `customers`, `customer_name` PII is excluded from previews and CSV exports; any `DROP`, `DELETE`, `UPDATE`, or `PRAGMA` query is safely blocked.
- **System Health:** Confirms database, Keras artifacts, ChromaDB chunks, and Gemini key status (*Configured* vs *Live-Verified* only on explicit button click).

---

## 6. Interpreting Common Messages & Caveats
- **`start_date cannot be after end_date`:** Fix date ordering in sidebar Global Filters (`Reset Filters` restores defaults).
- **Empty Charts (`No observations match...`):** Your active filter combination (e.g., an unavailable sub-category/state pair) returned zero rows safely.
- **Validation Guardrail Fallback Badge:** Means Gemini's narrative draft failed a numerical/evidence audit and was automatically discarded; only verified SQL/analytics fallback facts are shown.
- **Unrelated Questions Rejected:** Weather forecasts, cryptocurrency prices, and SQL modification prompts are intentionally blocked by `ScopeValidator`.
