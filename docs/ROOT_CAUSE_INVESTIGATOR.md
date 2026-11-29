# Phase 13: Intelligent Root Cause Investigator

## 1. Objective & Role in the Connected System
The **Intelligent Root Cause Investigator** (`services/investigator/`) connects our verified read-only SQLite database (Phase 4/6/8), 1D-CNN anomaly detection candidates (Phase 11), and local ChromaDB RAG knowledge base (Phase 12) into an automated, deterministic, **Gemini-independent** diagnostic engine.

Whenever a business anomaly or KPI movement occurs, this module:
1. Plans a bounded set of multi-dimension comparisons (`InvestigationPlanner`).
2. Selects a leakage-free, calendar-complete statistical baseline (`baseline.py`) rather than treating CNN/LSTM point estimates as verified expected baselines.
3. Runs parameterized, read-only SQL queries through `DatabaseService` (`SQLSafetyValidator` + SQLite `query_only`) using lossless keyset pagination (`DrillDownService`) so all **1,862 products** and **9,994 line items** reconcile with **zero row-limit truncation**.
4. Computes reconciled additive contributions, exact two-factor **Revenue = Orders × Average Order Value (AOV)** decomposition, and descriptive discount-band summaries (`contribution.py`).
5. Ranks drivers strictly within each single dimension (`ranking.py`), integrates Phase 11 anomaly metadata + Phase 12 RAG methodology citations (`service.py`), and verifies every figure via `EvidenceValidator` (`evidence.py`) before Phase 14 (Gemini narrative explanation) ever sees the numbers.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    Req["InvestigationRequest"] --> Planner["InvestigationPlanner (10 workflows, bounds & date validation)"]
    Planner --> Totals["DrillDownService: Target & Causal Baseline Totals"]
    Totals --> Baseline["BaselineSummary (calendar-complete zero-day scaling)"]
    Totals --> Decomp["Bennet Order x AOV Decomposition (0 residual)"]
    Totals --> Disc["Discount Band Profitability Breakdown"]
    Planner --> Dims["Single-Dimension SQL Drill-Downs: category, sub_category, region, segment, product (keyset pagination)"]
    Dims --> Contrib["Additive Contribution & Ratio Metric Reconciliation"]
    Contrib --> Rank["RankedContributor (per dimension, offsetting flags)"]
    Planner --> Anom["Phase 11 Anomaly Context (cnn_autoencoder)"]
    Planner --> RAG["Phase 12 RAGService (guideline/KPI/analytics docs)"]
    Totals --> Val["EvidenceValidator: zero truncation, sum reconciliation, AnalyticsService parity, SQL attribution"]
    Dims --> Val
    Contrib --> Val
    Decomp --> Val
    Anom --> Result["InvestigationResult (JSON/Chart/Phase 14 & 15 Ready)"]
    RAG --> Result
    Val --> Result
```

---

## 3. Supported Investigation Workflows (10)
| Workflow (`investigation_type`) | Primary Purpose | Default Causal Baseline |
|---|---|---|
| `historical_anomaly` | Diagnose Phase 11 flagged historical dates | `same_weekday_historical_average` |
| `sales_spike` | Diagnose sudden single-day / period revenue surge | `same_weekday_historical_average` |
| `sales_drop` | Diagnose sudden revenue dip / underperformance | `same_weekday_historical_average` |
| `revenue_growth` | Decompose period revenue increase | `previous_year_same_period` |
| `revenue_decline` | Decompose period revenue drop | `previous_year_same_period` |
| `low_profit_margin` | Audit weak profit margin groups | `previous_year_same_period` |
| `loss_making_products` | Rank net-loss SKUs across all 1,862 products | `previous_year_same_period` |
| `regional_underperformance` | Identify lagging regions/states (`profit` / `sales`) | `previous_year_same_period` |
| `excessive_discounts` | Audit discount-tier profitability erosion | `previous_year_same_period` |
| `category_underperformance` | Deep-dive underperforming category / sub-categories | `previous_year_same_period` |

---

## 4. Mathematical & Statistical Guardrails

### 4.1 Causal Calendar-Complete Baselines (`baseline.py`)
- Superstore sales exhibit severe weekday skew (for example, historical Wednesday mean `$423.35` vs Monday mean `$2,062.20`) and **221 zero-transaction calendar days** out of 1,458 days.
- Single-day anomalies default to `same_weekday_historical_average` strictly prior to the target date, dividing raw totals by **all calendar occurrences** of that weekday (preserving zero-sales days) using `scale_factor = target_days / baseline_days`.
- When requested `previous_year_same_period` precedes `2014-01-03` (for example, `2014-03-18`), the planner falls back deterministically to causal `trailing_28d_average`.
- Phase 11 1D-CNN reconstructions (e.g., `$4,958.10` for `2014-03-18`) are stored solely as advisory anomaly context metadata—never substituted for verified SQLite baselines.

### 4.2 Exact Revenue = Orders × AOV Decomposition (`contribution.py`)
Using the symmetric midpoint (Bennet) identity:
$$\Delta R = R_1 - R_0 = \underbrace{(N_1 - N_0)\cdot \frac{A_0 + A_1}{2}}_{\text{Order Volume Effect}} + \underbrace{(A_1 - A_0)\cdot \frac{N_0 + N_1}{2}}_{\text{AOV Effect}}$$
This guarantees **exact zero residual** without arbitrary leftover interaction terms.

### 4.3 Non-Overlapping Dimension Accounting & Lossless Pagination
- Contributions across `category`, `sub_category`, `region`, `segment`, and `product` each partition **100% of the same period delta**. The engine explicitly warns never to sum ranked drivers across different dimensions.
- Positive and negative drivers (`Offsetting factor`) are preserved with signed percentages (`contribution_pct` can exceed 100% when another segment contracted).
- When `product` cardinality exceeds `settings.sql_max_rows`, `DrillDownService` executes deterministic keyset cursor queries (`p.product_id > ? ORDER BY p.product_id ASC`), preventing silent row truncation (`residual == 0.00`).

---

## 5. Measured Benchmark & Real Investigation Results
Evaluated independently across **17 frozen SQL-verified scenarios** (`data/processed/investigation_benchmark.json`) via `scripts/evaluate_investigator.py`:

| Metric | Measured Result |
|---|---|
| Total Benchmark Scenarios | `17` |
| Status Completion Match Rate (`COMPLETED` & `INSUFFICIENT_DATA`) | `1.0000` (`17/17`) |
| Evidence Validation Pass Rate (`EvidenceValidator`) | `1.0000` (`17/17`) |
| Financial Reconciliation Pass Rate | `1.0000` (`17/17`) |
| Top-1 Contributor Hit Rate (strictly single-dimension) | `1.0000` (`100%`) |
| Top-3 Contributor Hit Rate | `1.0000` (`100%`) |
| Top-3 Contributor Recall | `1.0000` (`100%`) |
| Average Investigation Latency | `0.4411 s` |
| Average Validated SQL Queries Executed | `18.82` |

### Verified Real Sample Investigations (`scripts/demo_investigator.py`)
1. **`2014-03-18` Historical Anomaly (`$28,106.72` vs `$368.26` causal Tuesday baseline)**:
   - CNN Autoencoder context: `score=0.678313`, `severity=high`, advisory model estimate `$4,958.10`.
   - Bennet Decomp (`residual=-0.0`): Order Volume `+$6,719.35`, AOV `+$21,019.10`.
   - Observed drivers: `Technology` (`+$24,654.21`), `Machines` (`+$24,739.75`), `South` (`+$23,392.58`), `TEC-MA-10002412` (`+$22,638.48`).
2. **`2016-10-02` Historical Anomaly (`$18,452.97` vs `$1,467.44` baseline)**:
   - Driven by `Copiers` (`+$17,442.33`), `Central` (`+$17,999.55`), `TEC-CO-10004722` (`+$17,499.95`), AOV effect `+$18,251.74`.
3. **`2017-03-23` Historical Anomaly (`$14,816.07` vs `$1,209.38` baseline)**:
   - Driven by `Copiers` (`+$13,897.15`), `West` (`+$13,880.68`), `TEC-CO-10004722` (`+$13,999.96`).
4. **`2017 vs 2016` YoY Revenue Growth (`$733,215.26` vs `$605,876.61`)**:
   - Driven by `Office Supplies` (`+$62,157.19`), `Technology` (`+$45,366.63`), `West` (`+$62,648.19`), validated against `AnalyticsService`.
5. **2017 Profitability, Loss-Making Products & Discounts**:
   - Furniture profit drop driven by `Tables` (`-$5,197.84` YoY change; `-$8,140.69` total 2017 loss).
   - Lowest 2017 regional profit observed in `Central` (`$7,550.84`) and `South` (`$8,848.91`).
   - Top 2017 product loss SKU across all 1,862 products: `TEC-MA-10004125` (`-$3,839.99`).

---

## 6. Generated Evidence Artifacts & Charts
- `data/processed/investigation_benchmark.json`: 17 independently SQL-verified benchmark scenarios.
- `data/processed/investigation_evaluation_results.json`: Aggregate & per-scenario benchmark metrics.
- `data/processed/investigation_examples.json`: PII-free serialized outputs for 8 representative investigations.
- `data/processed/investigation_evidence.json`: Full evidence records and exact validated SQL query references.
- `data/processed/charts/investigation_anomaly_breakdown.png` & `data/processed/charts/investigation_products_and_discounts.png`: Visual evidence plots (`Agg` Matplotlib backend).

---

## 7. Honest Limitations & Scope Boundaries
- **Observational Correlation Only**: Transaction tables identify *where* sales or profits changed and *which* discount tiers suffered negative margins, never unrecorded external causes (marketing campaigns, competitor pricing, supplier cost hikes, or stockouts).
- **No Unverified Causation**: High discounts coincide with negative margins (`Deep (>40%)` vs `No Discount (0%)`) descriptively without claiming causal elasticity.
- **Customer PII Privacy**: Individual `customer_name` strings are excluded from serialized contributor outputs and JSON artifacts.
- **No Gemini Narrative Yet (Phase 13 Standalone Scope):** Natural-language executive insight synthesis with strict numerical grounding is handled downstream in Phase 14 (`services/insights/`) and rendered in the Phase 15 dashboard.
