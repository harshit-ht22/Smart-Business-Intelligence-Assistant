# Python Service Reference (`SERVICE_REFERENCE.md`)

> **Important Note:** SmartBI modules are in-process Python services consumed directly by the Streamlit dashboard (`app/service_registry.py`) and CLI scripts (`scripts/`). There are **no HTTP REST API endpoints** exposed by these services.

---

## 1. `GeminiClient`
- **Purpose:** Reusable thin wrapper around the official `google-genai` SDK handling model config, timeouts, retries, structured JSON schemas, and secret-safe error mapping.
- **Module:** `services/gemini_client.py`
- **Constructor:** `GeminiClient(api_key=None, model=None, timeout_seconds=None, max_retries=None, app_settings=None, client=None, sleep_fn=time.sleep, base_backoff_seconds=1.0)` (loads defaults from `config/settings.py` / `.env`).
- **Key Public Methods:**
  - `generate_text(prompt, system_instruction=None, temperature=0.0, max_output_tokens=..., response_mime_type=None, response_schema=None) -> str`
- **Error Behavior:** Raises sanitized exceptions (`GeminiConfigurationError`, `GeminiAuthenticationError`, `GeminiModelError`, `GeminiRateLimitError`, `GeminiTimeoutError`, `GeminiNetworkError`, `GeminiEmptyResponseError`, `GeminiAPIError`); retries only transient failures (`429`, timeout, network, `5xx`).
- **Dependencies:** `google-genai`, `config.settings`.
- **Example:**
```python
from services.gemini_client import GeminiClient

client = GeminiClient()
reply = client.generate_text("Reply strictly with OK.", max_output_tokens=16)
```

---

## 2. `SQLSafetyValidator`
- **Purpose:** Defense-in-depth SQLite AST validator permitting only a single read-only `SELECT` or non-recursive `WITH ... SELECT` across approved tables.
- **Module:** `services/sql_safety/validator.py`
- **Constructor:** `SQLSafetyValidator(allowed_tables=None, max_rows=None)` (defaults to `{customers, products, locations, orders, order_items}` and `settings.sql_max_rows=1000`).
- **Key Public Methods:**
  - `validate(sql: str) -> ValidationResult` (`is_valid`, `validated_sql`, `reason`, `referenced_tables`, `applied_limit`).
- **Error Behavior:** Never raises on bad SQL; returns `ValidationResult(is_valid=False, ...)` fail-closed. Raises `ValueError` on invalid constructor config.
- **Dependencies:** `sqlglot`, `config.settings`.
- **Example:**
```python
from services.sql_safety import SQLSafetyValidator

res = SQLSafetyValidator().validate("SELECT COUNT(*) FROM orders")
assert res.is_valid
```

---

## 3. `DatabaseService`
- **Purpose:** Enforced read-only SQLite execution facade combining `SQLSafetyValidator`, `?mode=ro` URI, `PRAGMA query_only = ON`, disabled extension loading, `_restrictive_authorizer`, row caps, and timeout interruption.
- **Module:** `database/db_service.py`
- **Constructor:** `DatabaseService(db_path=None, max_rows=None, timeout_seconds=None, validator=None)`
- **Key Public Methods:**
  - `execute_query(sql: str, params: Sequence[Any] | None = None) -> QueryResult` (with `.to_dataframe()`)
  - `query_to_dataframe(sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame`
- **Error Behavior:** Raises `SQLValidationError`, `QueryTimeoutError`, `QueryExecutionError`, or `DatabaseServiceError`.
- **Limitations:** Progress handler checks timeout every 10,000 SQLite VM steps; integer-literal `LIMIT` stays enforced by AST validator.
- **Example:**
```python
from database import DatabaseService

df = DatabaseService().query_to_dataframe(
    "SELECT segment, COUNT(*) AS cnt FROM customers GROUP BY segment"
)
```

---

## 4. `TextToSQLService`
- **Purpose:** Converts natural-language questions into schema-grounded SQL via Gemini, validates via `SQLSafetyValidator`, and executes read-only against SQLite.
- **Module:** `services/text_to_sql/service.py`
- **Constructor:** `TextToSQLService(gemini_client=None, db_service=None, validator=None, allow_syntax_correction=True, max_question_length=1000)`
- **Key Public Methods:**
  - `ask(question: str) -> TextToSQLResult` (status values include `success`, `empty_result`, `ambiguous`, `unsupported`, `validation_error`, `llm_error`, `execution_error`, `invalid_question`).
- **Error Behavior:** Never retries security validation failures; permits at most `1` SQLite execution syntax correction retry (re-validated by `SQLSafetyValidator`).
- **Dependencies:** `GeminiClient`, `SQLSafetyValidator`, `DatabaseService`.
- **Example:**
```python
from services.text_to_sql import TextToSQLService

res = TextToSQLService().ask("What is total revenue?")
print(res.status, res.rows)
```

---

## 5. `AnalyticsService`
- **Purpose:** Gemini-independent deterministic KPI, trend, category, region, customer, product, and discount-tier aggregation service.
- **Module:** `services/analytics/service.py`
- **Constructor:** `AnalyticsService(db_service: DatabaseService | None = None)`
- **Key Public Methods (all accept optional `filters: AnalyticsFilters | None = None`):**
  - `get_overview_kpis(filters=None) -> KPISummary`
  - `get_sales_trends(filters=None) -> dict[str, Any]` (`monthly`, `quarterly`, `yearly`, `extremes`)
  - `get_category_performance(filters=None) -> dict[str, AnalyticsResult]`
  - `get_profitability_analysis(filters=None) -> dict[str, Any]` (`discount_tiers`, etc.)
  - `get_product_performance(limit=10, filters=None) -> dict[str, AnalyticsResult]`
  - `get_customer_performance(limit=10, filters=None) -> dict[str, Any]`
  - `get_regional_performance(limit=10, filters=None) -> dict[str, Any]`
  - `get_filter_options() -> dict[str, Any]`
- **Error Behavior:** `AnalyticsFilters` raises `ValueError` on invalid ISO dates or `start_date > end_date`; empty slices set `empty=True` with zero totals cleanly.

---

## 6. `ForecastingService`
- **Purpose:** Loads Phase 9–10 series, saved `lstm_sales.keras` + scaler, and runs 6 causal baselines or LSTM projections cleanly.
- **Module:** `services/forecasting/service.py`
- **Constructor:** `ForecastingService(models_dir=None, processed_dir=None, db=None)`
- **Key Public Methods:**
  - `get_available_models() -> list[str]`
  - `get_recommended_model() -> tuple[str, str]`
  - `get_historical_sales() -> pd.DataFrame`
  - `get_evaluation_metrics() -> dict[str, Any]`
  - `get_model_metadata() -> dict[str, Any]`
  - `forecast_horizon(horizon: int, model_name: str | None = None) -> ForecastSeries`
- **Error Behavior:** Raises `FileNotFoundError` when requesting `lstm` without saved `.keras`/scaler; statistical baselines continue running from SQLite fallback.
- **Limitations:** Global total monthly sales only (`n=48`); post-2017 forecasts carry `is_hypothetical_projection=True` without calibrated confidence intervals.

---

## 7. `AnomalyDetectionService`
- **Purpose:** Performs causal daily sales scoring across `cnn_autoencoder` and 3 statistical baselines using frozen validation thresholds.
- **Module:** `services/anomaly_detection/service.py`
- **Constructor:** `AnomalyDetectionService(models_dir=None, processed_dir=None, db=None)`
- **Key Public Methods:**
  - `get_available_models() -> list[str]`
  - `get_recommended_model() -> tuple[str, str]`
  - `detect_anomalies(model_name="cnn_autoencoder", start_date=None, end_date=None) -> pd.DataFrame`
  - `get_anomaly_summary(model_name="cnn_autoencoder", start_date=None, end_date=None) -> dict[str, Any]`
  - `get_model_metrics() -> dict[str, Any]`
- **Error Behavior:** Validates `start_date`/`end_date` (`ValueError`), raises `FileNotFoundError` for missing CNN `.keras` while keeping rolling z-score baselines runnable.
- **Limitations:** Weak downward-drop sensitivity amidst `221` zero-sales days; flagged historical dates are unverified candidates.

---

## 8. `RAGService`
- **Purpose:** Local semantic retrieval over `36` Markdown business/methodology documents indexed in ChromaDB (`all-MiniLM-L6-v2` CPU embeddings).
- **Module:** `rag/service.py`
- **Constructor:** `RAGService(persist_dir=None, knowledge_dir=None, processed_dir=None, embedding_model=None, min_similarity=0.25)`
- **Key Public Methods:**
  - `check_index_health() -> dict[str, Any]`
  - `get_knowledge_base_stats() -> dict[str, Any]`
  - `get_available_categories() -> list[str]`
  - `search_knowledge(query: str, top_k: int = 5, category: str | None = None) -> RetrievalResponse` (results in `.results` list of `RetrievedChunk`)
  - `build_context(query: str, top_k: int = 5, category: str | None = None) -> ContextPackage`
- **Limitations:** Dense cosine similarity alone does not reliably reject non-Superstore queries containing financial keywords; relies on `ScopeValidator` upstream.

---

## 9. `RootCauseInvestigatorService`
- **Purpose:** Deterministic multi-dimension SQL drill-down, Bennet `Orders × AOV` decomposition, discount audit, and evidence validator across 10 workflows.
- **Module:** `services/investigator/service.py`
- **Constructor:** `RootCauseInvestigatorService(db_service=None, analytics_service=None, anomaly_service=None, rag_service=None, processed_dir=None)`
- **Key Public Methods:**
  - `get_supported_investigation_types() -> tuple[str, ...]`
  - `create_investigation_plan(request: InvestigationRequest) -> InvestigationPlan`
  - `investigate(request: InvestigationRequest) -> InvestigationResult`
- **Error Behavior:** Validates date ranges & dimensions cleanly (`INSUFFICIENT_DATA` on zero-observation slices); self-audits via `EvidenceValidator`.
- **Limitations:** Identifies accounting contributors inside Superstore transactions only (no unobserved causal proof); excludes `customer_name` PII.

---

## 10. `BusinessAssistantService`
- **Purpose:** Unified orchestrator connecting `ScopeValidator`, `IntentClassifier`, `ServiceRouter`, `EvidenceBuilder`, `RecommendationEngine`, `InsightGenerator`, `ResponseValidator`, and sanitized `DeterministicFallbackBuilder`.
- **Module:** `services/insights/service.py`
- **Constructor:** `BusinessAssistantService(gemini_client=None, db_service=None, analytics_service=None, forecasting_service=None, anomaly_service=None, investigator_service=None, rag_service=None, text_to_sql_service=None, auto_init_gemini=True)`
- **Key Public Methods:**
  - `ask(question, context=None, session_id=None, start_date=None, end_date=None, ..., use_gemini=True, limits=None) -> AssistantResponse`
  - `classify_intent(question, context=None, use_gemini=False) -> IntentClassification`
  - `get_supported_capabilities() -> dict[str, Any]`
  - `get_service_health() -> dict[str, Any]`
  - `generate_business_summary(...)`, `explain_forecast(...)`, `explain_anomaly(...)`
- **Example:**
```python
from services.insights import BusinessAssistantService

assistant = BusinessAssistantService(auto_init_gemini=False)
resp = assistant.ask("What is our total revenue?", use_gemini=False)
print(resp.response_status, resp.executive_summary)
```
