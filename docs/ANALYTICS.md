# Business Analytics Engine (Phase 8)

## 1. Architecture Overview

The Business Analytics Engine (`services/analytics/`) provides deterministic, Gemini-independent KPIs, trend series, profitability views, and product/customer/geographic summaries directly over the read-only SQLite database (`data/business_intelligence.db`). Every SQL query runs exclusively through `DatabaseService` + `SQLSafetyValidator`.

```mermaid
flowchart TD
    Caller["CLI / Dashboard / Forecasting / Investigator"] --> Facade["AnalyticsService (service.py)"]
    Facade --> Filters["AnalyticsFilters & Parameterized WHERE (filters.py)"]
    Facade --> KPIs["Core KPIs (kpis.py)"]
    Facade --> Sales["Trends, Categories & Discounts (sales.py)"]
    Facade --> Products["Product Rankings (products.py)"]
    Facade --> Customers["Segments & Retention (customers.py)"]
    Facade --> Regions["Regions, States & Cities (regions.py)"]
    KPIs & Sales & Products & Customers & Regions --> DB["DatabaseService (read-only ?mode=ro, query_only, authorizer)"]
    DB --> Validator["SQLSafetyValidator (SQLGlot AST)"]
    DB --> SQLite[("data/business_intelligence.db")]
```

---

## 2. Module Responsibilities

| Module | Responsibility |
|---|---|
| `services/analytics/models.py` | `KPISummary` and `AnalyticsResult` dataclasses with filter/period/truncation metadata |
| `services/analytics/filters.py` | `AnalyticsFilters` validation, parameterized `WHERE` builder, prior-period helper, filter dropdown options |
| `services/analytics/kpis.py` | Core totals, margin, AOV, growth formulas, and `fetch_kpi_summary()` |
| `services/analytics/sales.py` | Monthly/quarterly/yearly trends, MoM/QoQ/YoY growth, category/sub-category performance, loss-makers, discount tiers, extreme periods |
| `services/analytics/products.py` | Top/bottom product revenue, profit, loss-makers, quantity, and margins grouped by `product_id` |
| `services/analytics/customers.py` | Top customers, segment breakdown, repeat customers (`>1` distinct order), per-customer averages |
| `services/analytics/regions.py` | Region, state, top/bottom rankings, and `(city, state, region)` city analytics |
| `services/analytics/service.py` | `AnalyticsService` unified facade for downstream modules and Phase 15 Streamlit dashboard |

---

## 3. KPI Definitions & Formulas

- **Total Revenue:** $\sum \text{order\_items.sales}$
- **Total Profit:** $\sum \text{order\_items.profit}$
- **Profit Margin (%):** $\frac{\text{Total Profit}}{\text{Total Revenue}} \times 100$ (`0.0` when revenue is `0`)
- **Unique Orders:** `COUNT(DISTINCT order_id)` (never line-item count)
- **Unique Customers:** `COUNT(DISTINCT customer_id)`
- **Repeat Customer:** Customer with `COUNT(DISTINCT order_id) > 1` inside the selected filter scope
- **Average Order Value (AOV):** $\frac{\text{Total Revenue}}{\text{Unique Orders}}$ (`0.0` when orders are `0`)
- **Growth Rate (%):** $\frac{\text{Current} - \text{Previous}}{\text{Previous}} \times 100$ (`None` when previous period is missing or `0`)

---

## 4. SQL Aggregation & Filtering Strategy

- All totals, counts, margins, and shares are computed inside SQL aggregations (`SUM`, `COUNT(DISTINCT ...)`, `GROUP BY`) rather than fetching raw rows into Python and summing over potentially truncated outputs.
- `DatabaseService.execute_query(sql, params=...)` was minimally extended with parameterized `?` bindings while continuing to enforce `SQLSafetyValidator`, URI `?mode=ro`, `PRAGMA query_only = ON`, disabled extensions, restrictive authorizer, row limits, and timeouts.
- User-facing string filters (`category`, `sub_category`, `region`, `state`, `segment`, `start_date`, `end_date`) are always bound via `?` parameters—never concatenated into SQL strings.
- Cities are grouped by `(l.city, l.state, l.region)` so identically named US cities in different states (e.g., Springfield) are never merged.

---

## 5. Product-Name Conflict Handling

Per Phase 3–4 findings, `32` `product_id` values appear with multiple `product_name` strings in the raw CSV. Product-level analytics group strictly by `products.product_id` paired with the deterministic canonical `products.product_name` and break ranking ties by `p.product_id ASC`, keeping all `1,862` products aligned and reconciling cleanly with total revenue and profit.

---

## 6. Actual Verified Business Metrics (`scripts/demo_analytics.py`)

| Metric | Measured Result |
|---|---|
| Total Revenue | `$2,297,200.86` |
| Total Profit | `$286,397.02` |
| Profit Margin | `12.47%` |
| Unique Orders | `5,009` |
| Unique Customers | `793` |
| Repeat Customers (full period) | `781` (`98.49%`) |
| Unique Products Sold | `1,862` |
| Total Quantity Sold | `37,873` |
| Average Order Value | `$458.61` |
| Average Line-Item Discount | `0.1562` |
| Technology / Furniture / Office Supplies Sales | `$836,154.03` / `$741,999.80` / `$719,047.03` |
| West Region Profit | `$108,418.45` (`14.94%` margin) |
| Loss-Making Sub-Categories | `Tables` (`-$17,725.48`), `Bookcases` (`-$3,472.56`), `Supplies` (`-$1,189.10`) |
| 2017 Filtered KPIs | Revenue `$733,215.26`, Profit `$93,439.27`, Orders `1,687`, YoY Rev `+20.36%` |
| 2017 + Technology + West Combined Filter | Revenue `$95,959.15`, Profit `$18,983.80`, Orders `177`, Margin `19.78%` |

---

## 7. API-Independent Execution & Testing

- Zero Gemini API calls or keys are required (`test_analytics_runs_without_gemini_api_key` runs with `GEMINI_API_KEY` unset).
- `tests/test_analytics.py` covers KPI math, zero-denominator/empty-result safety, chronological trend sorting, category/segment/region reconciliation, distinct repeat-customer counting, parameterized SQL-injection safety, and database integrity.

---

## 8. Known Limitations & Future Dashboard Integration

- **Descriptive discount tiers only:** Discount-vs-profit summaries observe correlation across discount bands and do **not** claim causal impact without controlled analysis.
- **Row-limit ceiling on very large product lists:** Default `SQL_MAX_ROWS=1000` caps un-limited queries; `AnalyticsResult.truncated` flags if a result hits the cap, and `AnalyticsService` defaults to top-N rankings (`limit=10` or `limit=100` for loss-making products) plus SQL-side totals.
- **Dashboard Readiness (Phase 15):** `AnalyticsService` methods directly return `KPISummary` and `AnalyticsResult` (with `.data` pandas DataFrames, `applied_filters`, and `empty`/`truncated` flags) ready for Streamlit charts and filter sidebars.
