# Phase 14: AI Insight Generation and Unified Intelligent Business Assistant

## 1. Complete Assistant Architecture
`BusinessAssistantService` (`services/insights/service.py`) provides a single, consistent entry point unifying all upstream Phase 4–13 components: **Text-to-SQL** (`TextToSQLService`), **Deterministic Business Analytics** (`AnalyticsService`), **Sales Forecasting** (`ForecastingService`), **1D-CNN & Statistical Anomaly Detection** (`AnomalyDetectionService`), **Root Cause Investigator** (`RootCauseInvestigatorService`), **ChromaDB RAG** (`RAGService`), and **Google Gemini** (`GeminiClient`).

Deterministic computations vs LLM-generated interpretation remain strictly separated: all verified KPI totals, financial deltas, model predictions, and contributor rankings are computed offline and packed into an auditable `EvidencePackage` before Gemini is ever asked to generate prose, and every Gemini output is audited by `ResponseValidator` before reaching the user.

```mermaid
flowchart TD
    User["User Question + Session Context"] --> ScopePre["ScopeValidator (Inputs, Security/Injection, Out-of-Scope, Ambiguity)"]
    ScopePre -->|Rejected / Ambiguous| Early["Early Guardrail Reply (No SQL/Model Execution)"]
    ScopePre -->|Allowed| Classifier["IntentClassifier (Gemini JSON / Deterministic + Session Follow-up)"]
    Classifier --> ScopePost["Post-Classification Scope Check"]
    ScopePost -->|Allowed| Router["ServiceRouter (Explicit Allowlist & Budgets)"]
    Router -->|DATABASE_QUERY| T2S["TextToSQLService / Analytics Fallback"]
    Router -->|BUSINESS_ANALYTICS| AN["AnalyticsService"]
    Router -->|SALES_FORECAST| FC["ForecastingService (Seasonal Naive / LSTM)"]
    Router -->|ANOMALY_DETECTION| AD["AnomalyDetectionService (CNN / Rolling Z-Score)"]
    Router -->|ROOT_CAUSE_INVESTIGATION| RCI["RootCauseInvestigatorService (Phase 13)"]
    Router -->|BUSINESS_KNOWLEDGE / MULTI| RAG["RAGService (ChromaDB)"]
    T2S --> EvBuild["EvidenceBuilder (DATABASE_EVIDENCE | MODEL_ESTIMATES | RETRIEVED_KNOWLEDGE | INVESTIGATION_EVIDENCE)"]
    AN --> EvBuild
    FC --> EvBuild
    AD --> EvBuild
    RCI --> EvBuild
    RAG --> EvBuild
    EvBuild --> Recs["RecommendationEngine (Evidence-Cited Actions)"]
    EvBuild --> Gen["InsightGenerator (Gemini Structured JSON)"]
    Recs --> Gen
    Gen --> Val["ResponseValidator (Claims, Currency, %, Dates, IDs, Methodological Rules)"]
    Val -->|Pass| Out["AssistantResponse (SUCCESS)"]
    Val -->|Fail -> <=1 Retry -> Still Fail / Gemini Down| FB["DeterministicFallbackBuilder (FALLBACK_SUCCESS / VALIDATION_FAILED_FALLBACK)"]
    FB --> Out
```

---

## 2. Supported Intents, Scope Validation, & Routing
- **10 Supported Intents** (`SUPPORTED_INTENTS`): `DATABASE_QUERY`, `BUSINESS_ANALYTICS`, `SALES_FORECAST`, `ANOMALY_DETECTION`, `ROOT_CAUSE_INVESTIGATION`, `BUSINESS_KNOWLEDGE`, `BUSINESS_RECOMMENDATION`, `MULTI_STEP_ANALYSIS`, `CLARIFICATION_REQUIRED`, `UNSUPPORTED`.
- **Scope Validation (`ScopeValidator`)**: Addresses Phase 12's dense similarity false-acceptance limitation by combining strong Superstore domain anchoring with explicit deterministic blocking of off-topic queries (weather forecasts, Bitcoin/crypto, live stocks, current news), database modification requests (`DROP TABLE`, `DELETE`, `UPDATE`, SQL bypass requests), secret disclosure (`.env`, `GEMINI_API_KEY`), and prompt-override patterns. Note: this provides prototype defense-in-depth, not complete prompt-injection immunity.
- **Explicit Allowlist Routing (`ServiceRouter`)**: Dispatches strictly against `ALLOWED_SERVICE_CALLS` with bounded `max_service_calls`, `max_gemini_calls`, `max_sql_queries`, and `max_seconds`. No `eval()`, `exec()`, or unrestricted tool loops exist.

---

## 3. Evidence Aggregation & Numerical Hallucination Mitigation
1. **`EvidenceBuilder`**: Segregates every verified datum into `DATABASE_EVIDENCE`, `MODEL_ESTIMATES`, `RETRIEVED_KNOWLEDGE`, and `INVESTIGATION_EVIDENCE`, attaches stable citation IDs (`db_kpi_revenue`, `fc_seasonal_naive_2018-01`, `anom_score_2017_03_23`, `ev_category_Technology`, `rag_kpi_profit_margin`), removes customer PII (`customer_name`, `customer_id`), and stays within `max_context_chars`.
2. **`InsightGenerator` & Prompt Design**: Requests `GeneratedInsightSchema` JSON (`executive_summary`, `detailed_explanation`, `claims: list[InsightClaimSchema]`, `knowledge_citations`, `recommendation_rationales`). Untrusted user queries and `<RETRIEVED_KNOWLEDGE>` sit strictly separate from `<VERIFIED_EVIDENCE>`.
3. **`ResponseValidator`**:
   - Verifies every structured `InsightClaimSchema` against its `evidence_id` and numerical tolerances.
   - Audits inline `$` currency tokens, `%` figures, 4-digit calendar years, and inline IDs across generated prose.
   - Blocks known factual contradictions (claiming LSTM beat Seasonal Naive, definitive causation claims from discount correlation, summing overlapping dimensions, treating synthetic anomalies as real business events).
   - Allows at most `1` bounded corrective generation attempt; if validation still fails, discards unvalidated prose and triggers `DeterministicFallbackBuilder` (`VALIDATION_FAILED_FALLBACK`).

---

## 4. Upstream Model & Investigation Fidelity
- **Forecasting (Phase 10)**: Preserves honest Phase 10 evaluation findings (`Seasonal Naive` MAE `$15,467.89` outperformed `LSTM` `$21,434.01` on 2017 rolling tests) and labels post-2017 outputs strictly as hypothetical projections without calibrated uncertainty bands.
- **Anomaly Detection (Phase 11)**: Marks historical flags (such as `2014-03-18` and `2017-03-23`) as potential candidates requiring SQL verification, preserving Phase 11 synthetic benchmark limitations (stronger spike detection, weak sales-drop sensitivity amidst 221 zero-sales days).
- **Root Cause Investigator (Phase 13)**: Reuses validated single-dimension contributors, Bennet `Orders × AOV` decomposition, and non-CNN causal baselines directly from `InvestigationResult`.
- **Bounded Follow-Up Context**: Explicit per-session `ConversationContext` (max 5 turns) carries forward dates, metrics, and filters safely across turns (`"Show sales for 2017"` → `"What about profit?"` → `"Compare it with 2016"`), while keeping separate sessions strictly isolated.

---

## 5. Phase 15 Dashboard Integration Contract
`BusinessAssistantService.ask()` returns a JSON-serializable `AssistantResponse` containing:
- Narrative sections (`executive_summary`, `detailed_explanation`, `fallback_used`, `clarification_question`)
- Auditability (`supporting_evidence_ids`, `evidence_validation_status`, `sql_references`, `retrieved_knowledge_citations`, `service_execution_metadata`)
- Streamlit-ready visuals (`chart_ready_data`, `model_predictions`, `ranked_business_contributors`, `recommendations`, `limitations`).
