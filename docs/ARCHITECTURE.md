# System Architecture — SmartBI (`Smart Business Intelligence Assistant`)

## 1. End-to-End Request Pipeline
SmartBI integrates relational database queries, classical & deep learning time-series models, semantic RAG retrieval, automated SQL root-cause drill-downs, and evidence-checked Gemini narrative generation inside one connected pipeline:

```text
User Question / Dashboard Filter
  └─> Streamlit Presentation Layer (app.py, app/views/*)
        └─> Cache & Session State Layer (app/service_registry.py, app/state.py)
              └─> ScopeValidator & IntentClassifier (services/insights/)
                    └─> ServiceRouter (explicit 17-entry allowlist)
                          ├─> TextToSQLService -> SQLSafetyValidator -> DatabaseService (SQLite ?mode=ro)
                          ├─> AnalyticsService -> DatabaseService
                          ├─> ForecastingService (Seasonal Naive / Baselines / Keras LSTM)
                          ├─> AnomalyDetectionService (Keras 1D-CNN / Rolling Z-Scores)
                          ├─> RootCauseInvestigatorService (SQL Drill-Downs + Bennet Decomp + RAG)
                          └─> RAGService (all-MiniLM-L6-v2 + ChromaDB 62 chunks)
                                └─> EvidenceBuilder & RecommendationEngine
                                      └─> Gemini InsightGenerator (Structured JSON)
                                            └─> ResponseValidator & Sanitized DeterministicFallbackBuilder
                                                  └─> Grounded Dashboard Response (Provenance Separated)
```

Editable Mermaid source diagrams covering every subsystem are stored in [`docs/diagrams/`](diagrams/).

---

## 2. Layered Module Architecture

### 2.1 Presentation Layer (`app.py`, `.streamlit/config.toml`, `app/`)
- **Entry Point:** [`app.py`](../app.py) (`main`, `PAGE_RENDERERS`) sets wide page layout, initializes `st.session_state`, injects light SaaS styling (`app/theme.py`), renders grouped sidebar navigation & context-aware filters (`app/components/filters.py`), and executes strictly the selected page view.
- **10 Grouped Views (`app/views/`):**
  - *Workspace:* `overview.py`, `copilot.py`, `analytics.py`
  - *Predictive Intelligence:* `forecasting.py`, `anomalies.py`, `investigator.py`
  - *Knowledge and System:* `knowledge.py`, `evaluation.py`, `data_explorer.py`, `system_health.py`
- **Charts & Components:** `app/charts.py` builds 10 Plotly chart functions with `_empty_figure` graceful empty states; `app/components/kpi_cards.py` & `app/theme.py` escape dynamic text via `html.escape`; `app/components/evidence_panel.py` separates Database & Investigation Facts, Recommendations, Knowledge Citations, SQL & Validation Audit, and Limitations.

### 2.2 State & Caching Layer (`app/state.py`, `app/service_registry.py`)
- **`@st.cache_resource` Singletons:** `get_database_service()`, `get_analytics_service()`, `get_forecasting_service()`, `get_anomaly_service()`, `get_rag_service()`, `get_investigator_service()`, and `get_assistant_service()` prevent TensorFlow/Keras models, SentenceTransformer, and ChromaDB from reloading across UI reruns.
- **`@st.cache_data(ttl=300)` Bundles:** `get_cached_filter_options()`, `get_cached_overview_bundle()`, and `load_json_artifact()` cache deterministic reads keyed by filter tuples.
- **Session Isolation (`app/state.py`):** Copilot history (`copilot_session_id`, `copilot_messages`, `copilot_context`) stays strictly in per-user `st.session_state` (`ConversationContext(max_turns=5)`).

### 2.3 Business Assistant Orchestration Layer (`services/insights/`)
- **`BusinessAssistantService` & `BusinessAssistantOrchestrator`:** Coordinates bounded request execution (`ExecutionLimits`: `max_service_calls=5`, `max_gemini_calls=4`, `max_sql_queries=45`, `max_output_tokens=2500`, `max_validation_retries=1`).
- **`ScopeValidator` (`scope_validator.py`):** Blocks out-of-scope requests (weather, crypto, stocks), SQL mutation keywords, and secret-extraction prompts before any downstream service or RAG query runs.
- **`IntentClassifier` (`intent_classifier.py`):** Maps questions into 10 intents (`DATABASE_QUERY`, `BUSINESS_ANALYTICS`, `SALES_FORECAST`, `ANOMALY_DETECTION`, `ROOT_CAUSE_INVESTIGATION`, `BUSINESS_KNOWLEDGE`, `BUSINESS_RECOMMENDATION`, `MULTI_STEP_ANALYSIS`, `CLARIFICATION_REQUIRED`, `UNSUPPORTED`), extracting ISO dates, canonical filters, and bounded session follow-ups.
- **`ServiceRouter` (`router.py`):** Dispatches strictly to 17 allowlisted service operations (`ALLOWED_SERVICE_CALLS`), preventing arbitrary tool or OS execution.

### 2.4 Evidence, Insight Generation, & Validation Layer
- **`EvidenceBuilder` (`evidence_builder.py`):** Partitions findings into `DATABASE_EVIDENCE`, `MODEL_ESTIMATES`, `RETRIEVED_KNOWLEDGE`, `INVESTIGATION_EVIDENCE`, and `LIMITATIONS` while indexing exact scalar floats (`numeric_values_index`) and valid dates (`allowed_dates`).
- **`RecommendationEngine` (`recommendations.py`):** Emits qualitative priority actions linked to verified `evidence_id`s without inventing dollar ROI projections.
- **`InsightGenerator` (`generator.py`) & `GeminiClient` (`services/gemini_client.py`):** Calls Google `google-genai` SDK (`gemini-3.5-flash-lite`) enforcing `GeneratedInsightSchema` JSON output and wrapping untrusted inputs & RAG context in explicit tags (`<UNTRUSTED_USER_QUESTION>`, `<RETRIEVED_KNOWLEDGE>`).
- **`ResponseValidator` (`response_validator.py`) & `DeterministicFallbackBuilder` (`fallback.py`):** Audits claim `evidence_id`s, currency/percentage/year scalars, and policy prohibitions (e.g., rejects claiming LSTM beat Seasonal Naive or correlation proves causation), allows at most `1` corrective retry, masks quoted unverified tokens (`'[REDACTED_UNVERIFIED_CLAIM]'`) inside serialized `rejected_reasons`, and returns a sanitized verified fallback when Gemini fails or hallucination checks trigger.

### 2.5 SQL Security & Persistence Layer (`services/sql_safety/`, `database/`)
- **`SQLSafetyValidator` (`services/sql_safety/validator.py`):** Parses SQL with `sqlglot` (`read="sqlite"`), enforces a single non-recursive `SELECT` or `WITH ... SELECT`, walks the entire AST rejecting DDL/DML/`PRAGMA`/`ATTACH`/`VACUUM`/table-valued functions, restricts table nodes to `{customers, products, locations, orders, order_items}` and `Anonymous` functions to an analytical allowlist, and clamps `LIMIT <= SQL_MAX_ROWS (1000)`.
- **`DatabaseService` (`database/db_service.py`):** Opens SQLite with `?mode=ro`, `PRAGMA query_only = ON`, `enable_load_extension(False)`, `_restrictive_authorizer` (blocking writes, `sqlite_master`, and `PRAGMA`), `fetchmany(max_rows)`, and 10k-VM-step timeout progress handler (`SQL_QUERY_TIMEOUT_SECONDS = 5`).

### 2.6 Analytical, Deep Learning, & RAG Subsystems
- **`AnalyticsService` (`services/analytics/`):** Deterministic SQL aggregations grouped safely by `product_id` and `(city, state, region)` with parameterized `AnalyticsFilters`.
- **`ForecastingService` (`services/forecasting/`):** Recursive date-bisection extraction, causal `t-1` lags, training-only `MinMaxScaler`, 6 causal baselines (`seasonal_naive` selected by 2016 Val MAE), and compact `329`-param Keras CPU LSTM (`lstm_sales.keras`).
- **`AnomalyDetectionService` (`services/anomaly_detection/`):** `114`-param undercomplete `1D-CNN` autoencoder (`cnn_autoencoder.keras`, frozen val threshold `0.013993`) + 3 causal statistical baselines (`rolling_zscore`, `robust_rolling_zscore`, `seasonal_residual_zscore`) flagging historical candidates for investigation.
- **`RAGService` (`rag/`):** Indexes `36` Markdown docs into `62` heading-aware chunks (`<= 248` tokens), embeds via CPU `all-MiniLM-L6-v2` (`384`-d), persists to ChromaDB (`rag/chroma_db`), and builds `<UNTRUSTED_REFERENCE_CONTEXT>` citations.
- **`RootCauseInvestigatorService` (`services/investigator/`):** Executes up to 10 read-only diagnostic workflows with lossless keyset SKU pagination (`p.product_id > ?`), zero-day-preserving causal baselines, exact Bennet `Orders × AOV` decomposition (`residual = 0`), single-dimension contributor ranking, descriptive discount audits, and `EvidenceValidator` self-checks.
