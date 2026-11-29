# Smart Business Intelligence Assistant (`SmartBI`): An Integrated System Combining Read-Only SQL Analytics, Deep Learning, Retrieval-Augmented Generation, and Evidence-Checked LLM Synthesis

---

### Title Page

- **Project Title:** Smart Business Intelligence Assistant (`SmartBI`)
- **Subtitle:** An Integrated Approach Using Large Language Models, Deep Learning, and Retrieval-Augmented Generation
- **Submitted By:** Harshit Thakur
- **University Roll No.:** `2415001883`
- **Course & Year:** B.Tech Computer Science & Engineering (`3rd Year`)
- **Section:** `NY`
- **Additional Subject Group (Synopsis):** `Database for Data Science & Deep Learning-LLM`
- **Institute / University:** `[PLACEHOLDER: University / Institute Name]`
- **Department:** `[PLACEHOLDER: Department of Computer Science & Engineering]`
- **Project Guide:** `[PLACEHOLDER: Faculty Guide Name & Designation]`
- **Head of Department:** `[PLACEHOLDER: Head of Department Name]`
- **Academic Session:** `[PLACEHOLDER: Academic Session / Submission Month & Year]`

---

### Certificate (Draft Template — Requires Institutional Verification & Signatures)

> This is to certify that the project report entitled **"Smart Business Intelligence Assistant"** submitted by **Harshit Thakur** (`Roll No. 2415001883`, `B.Tech CSE, 3rd Year`, Section `NY`) to `[PLACEHOLDER: Department of Computer Science & Engineering]`, `[PLACEHOLDER: University / Institute Name]`, is a record of project work carried out under the supervision of `[PLACEHOLDER: Faculty Guide Name & Designation]` during the academic session `[PLACEHOLDER: Academic Session / Submission Month & Year]`.
>
> - **Supervisor Signature:** `[PLACEHOLDER: Faculty Guide Signature & Date]`
> - **Head of Department Signature:** `[PLACEHOLDER: HOD Signature, Seal & Date]`
> - **External Examiner Signature:** `[PLACEHOLDER: External Examiner Signature & Date]`

---

### Declaration (Draft Template — Requires Student Signature)

> I, **Harshit Thakur** (`Roll No. 2415001883`), student of `B.Tech CSE, 3rd Year` (Section `NY`), hereby declare that the project work presented in this report entitled **"Smart Business Intelligence Assistant (`SmartBI`)"** is an authentic record of my implementation and evaluation conducted under `[PLACEHOLDER: Faculty Guide Name & Designation]`. All external libraries, pre-trained models, benchmark datasets, and published research methods utilized in this prototype have been explicitly cited, and every empirical measurement reported herein reflects verified offline or logged online execution without fabrication.
>
> - **Student Signature:** `[PLACEHOLDER: Student Signature & Date]`
> - **Place:** `[PLACEHOLDER: City / Campus]`

---

### Acknowledgement

> I express sincere gratitude to `[PLACEHOLDER: Faculty Guide Name & Designation]` and `[PLACEHOLDER: Head of Department Name]`, `[PLACEHOLDER: Department of Computer Science & Engineering]`, `[PLACEHOLDER: University / Institute Name]`, for providing academic guidance and feedback from synopsis approval through final engineering verification. I also acknowledge the open-source communities behind Python, SQLite, `sqlglot`, TensorFlow/Keras, Sentence Transformers, ChromaDB, Streamlit, and Plotly, as well as the Kaggle/Tableau Sample Superstore public benchmark dataset used in this academic prototype.

---

### Abstract

Conventional Business Intelligence (BI) dashboards present static descriptive charts that require manual SQL authorship to answer ad-hoc follow-up questions and rarely integrate predictive time-series modeling, autonomous anomaly detection, institutional domain knowledge, and conversational explanation inside one cohesive architecture. Conversely, standalone Large Language Model (LLM) chatbots frequently suffer from numerical hallucination, opaque reasoning, and unsafe direct SQL execution.

This project designs, implements, and empirically evaluates **Smart Business Intelligence Assistant (`SmartBI`)**, an end-to-end connected architecture built in Python `3.12` over the verified Sample Superstore Retail dataset (`9,994` line items across `5,009` orders, `793` customers, `1,862` products, `$2,297,200.86` total sales, and `$286,397.02` total profit). Rather than isolating Database Engineering, Deep Learning, and LLM/RAG as disconnected mini-projects, `SmartBI` unifies seven interacting layers: (1) a normalized `5`-table SQLite analytical warehouse protected by `4`-layer defense-in-depth SQL safety enforcement (`sqlglot` AST parsing, single-`SELECT`/`WITH` allowlisting, SQLite `?mode=ro` + `PRAGMA query_only=ON` + `sqlite3.Connection.set_authorizer`, and a `500`-row cap); (2) deterministic business KPI and profitability analytics (`20/20` independent raw-SQL parity); (3) a CPU-trained TensorFlow/Keras LSTM monthly forecaster (`329` parameters) benchmarked honestly against four classical baselines on an unseen `2017` `12`-month holdout split; (4) an unsupervised 1D-CNN Autoencoder (`114` parameters) benchmarked against statistical rolling Z-Score baselines using reproducible independent synthetic anomaly injections (`seed=202`); (5) a persistent local Retrieval-Augmented Generation (RAG) engine built on `all-MiniLM-L6-v2` (`384`-dimensional embeddings) and ChromaDB (`36` Markdown documents, `62` chunks, `Recall@5 = 0.9621`, `MRR = 0.9773`); (6) an evidence-driven Root Cause Investigator executing validated SQL dimension drill-downs and Bennet Orders-versus-AOV decomposition (`17/17` Top-1/Top-3 attribution accuracy and `1.0000` financial reconciliation parity); and (7) a unified `BusinessAssistantService` orchestrator backed by Google Gemini structured outputs (`google-genai`), a strict `ResponseValidator` auditing every numeric claim, entity ID, and date bound against collected evidence, and a deterministic fallback mode with redacted draft rejection reasons (`34/34` offline completion, `7/7` adversarial rejection, `7/8` live Gemini validation pass plus `1/8` safe fallback). Deployed through a `10`-view Streamlit web dashboard verified across `359` passing `pytest` tests and isolated Headless Chrome responsive checks (`0 px` horizontal overflow across `4` viewports), `SmartBI` demonstrates both the feasibility and honest empirical trade-offs of evidence-verified AI analytics on academic CPU hardware.

---

### Table of Contents (Guide)

1. Chapter 1: Introduction (`1.1` Overview, `1.2` Problem Statement, `1.3` Motivation, `1.4` Objectives, `1.5` Scope & Deliverables)
2. Chapter 2: Literature Review & Existing System Analysis (`2.1` BI Evolution, `2.2` NL2SQL & Security, `2.3` Time-Series Forecasting, `2.4` Anomaly Detection, `2.5` RAG, `2.6` Hallucination Mitigation, `2.7` Comparison & Research Gaps)
3. Chapter 3: System Requirements & Feasibility Study (`3.1` Functional & Non-Functional Requirements, `3.2` Hardware/Software Environment, `3.3` Feasibility)
4. Chapter 4: Dataset Analysis & Normalized Database Design (`4.1` Dataset Audit, `4.2` Canonical Cleaning, `4.3` ER Schema & SQLite Storage, `4.4` Parity Verification)
5. Chapter 5: System Architecture & Detailed Component Design (`5.1` Multi-Layer Architecture, `5.2` Data Flow Diagrams, `5.3` Module & Sequence Design)
6. Chapter 6: Methodology & Mathematical Formulations (`6.1` KPI & Bennet Equations, `6.2` Safe Text-to-SQL, `6.3` LSTM Forecasting & Baselines, `6.4` 1D-CNN Autoencoder & Rolling Z-Score, `6.5` RAG Cosine Retrieval, `6.6` Evidence Grounding & Validation Gate)
7. Chapter 7: Implementation & Dashboard Engineering (`7.1` Repository Organization, `7.2` Core Services, `7.3` 10-View Streamlit Interface)
8. Chapter 8: Testing, Quality Assurance & Reproducibility Verification (`8.1` Test Strategy, `8.2` SQL Safety & Security Audit, `8.3` Browser Verification, `8.4` Fresh-Environment Reproducibility)
9. Chapter 9: Experimental Results, Performance Analysis & Honest Evaluation (`9.1` Subsystem Summary, `9.2` Forecasting Comparison, `9.3` Anomaly Comparison, `9.4` RAG Metrics, `9.5` Investigator & Assistant Results, `9.6` CPU Profiling, `9.7` Reproducibility Results)
10. Chapter 10: Conclusion, Limitations & Future Enhancements
11. References (Academic & Official Primary Sources)
12. Appendices (A: Setup & CLI Commands; B: Repository Map & Key File Paths; C: Representative Assistant Audit Transcripts)

---

### List of Figures (Visual & Architectural Index)

- **Figure 5.1:** High-Level Multi-Layer System Architecture (`docs/diagrams/exported/01_high_level_architecture.png`)
- **Figure 5.2:** Level 0 Context Data Flow Diagram (`docs/diagrams/exported/04_dfd_level_0.png`)
- **Figure 5.3:** Level 1 Core Process Decomposition DFD (`docs/diagrams/exported/05_dfd_level_1.png`)
- **Figure 4.1:** Normalized 5-Table SQLite ER Diagram (`docs/diagrams/exported/06_database_er_diagram.png`)
- **Figure 6.1:** Text-to-SQL & 4-Layer Safety Validation Pipeline (`docs/diagrams/exported/07_text_to_sql_workflow.png`)
- **Figure 6.2:** LSTM Forecasting & Baseline Comparison Workflow (`docs/diagrams/exported/08_lstm_forecasting_workflow.png`)
- **Figure 6.3:** 1D-CNN Autoencoder Anomaly Detection Workflow (`docs/diagrams/exported/09_cnn_autoencoder_architecture.png`)
- **Figure 6.4:** Local RAG Knowledge Ingestion & Retrieval Pipeline (`docs/diagrams/exported/10_rag_retrieval_pipeline.png`)
- **Figure 6.5:** Root Cause Investigator & Bennet Drill-Down Workflow (`docs/diagrams/exported/11_root_cause_investigator_workflow.png`)
- **Figure 5.4:** End-to-End Business Assistant Query Execution Sequence (`docs/diagrams/exported/12_ai_assistant_sequence_diagram.png`)
- **Figure 6.6:** Evidence Grounding, Audit & Deterministic Fallback Gate (`docs/diagrams/exported/13_evidence_validation_fallback_flowchart.png`)
- **Figure 7.1:** Streamlit 10-View Dashboard & Cache Architecture (`docs/diagrams/exported/14_streamlit_dashboard_architecture.png`)
- **Figure 7.2–7.6:** Verified Headless Chrome Dashboard Screenshots (`docs/screenshots/01`–`10` and `interactive_copilot_revenue.png`)
- **Figure 9.1–9.6:** Phase 16 Matplotlib Evaluation Charts (`data/processed/evaluation_charts/01`–`10`)

---

## Chapter 1: Introduction

### 1.1 Overview of the Project
Modern retail and enterprise operations generate dense transactional records capturing customer segments, regional fulfillment routes, product hierarchies, discounting practices, and order profitability. Extracting actionable insights from these records conventionally requires three disconnected toolsets: (a) relational SQL querying and spreadsheet aggregation for descriptive reporting, (b) separate Python/statistical pipelines for sales forecasting and anomaly flagging, and (c) internal wikis or SOP handbooks explaining financial definitions and operational remediation strategies.

**Smart Business Intelligence Assistant (`SmartBI`)** integrates all three paradigms—Relational Databases, Deep Learning / Statistical Modeling, and Retrieval-Augmented Generation (RAG) with Large Language Model synthesis—into a single, reproducible Python `3.12` application surfaced via a `10`-view Streamlit interface (`app.py`). When a business stakeholder asks an open-ended question such as *"Why did profits dip or where is discounting hurting margins?"*, `SmartBI` does not send raw database tables to an LLM or rely on unverified parametric memory. Instead, it routes the request across validated read-only SQLite queries, deterministic financial aggregations, trained forecasting/anomaly artifacts, ChromaDB domain playbooks, and a SQL-verified Root Cause Investigator, before compiling a structured Evidence Packet that strictly constrains the Gemini narrative generator and falls back deterministically whenever an unverified claim is detected.

### 1.2 Problem Statement
Existing organizational BI workflows and naive AI analytics prototypes suffer from four well-documented engineering failures:
1. **Fragmented Tooling:** Descriptive dashboards, forecasting notebooks, anomaly alerts, and operational SOP documents live in isolated scripts rather than sharing one end-to-end diagnostic pipeline.
2. **Unsafe AI Database Access:** Granting an LLM direct database connectivity without structural SQL parsing (`sqlglot` AST inspection) and database-engine read-only enforcement exposes transactional data to accidental mutation, multi-statement injection, or denial-of-service full-table dumps.
3. **Opaque Deep Learning Claims:** Academic and student prototypes frequently tune neural models on leaked splits, omit simple classical baselines, or fail to acknowledge when small-sample datasets favor traditional heuristics over deep networks.
4. **LLM Numerical Hallucination:** Standard conversational assistants invent plausible-sounding revenue deltas, confuse sample periods, or merge factual database measurements with speculative model extrapolations.

### 1.3 Motivation
The motivation behind `SmartBI` stems from demonstrating—both architecturally and empirically for third-year Computer Science & Engineering evaluation—how database engineering (`SQLite` normalization & query safety), machine learning rigor (`LSTM` forecasting & `1D-CNN` autoencoding compared honestly against simple baselines), and grounded AI orchestration (`all-MiniLM-L6-v2` + `ChromaDB` + `google-genai` structured auditing) operate as one cohesive, verifiable decision-support system on standard consumer CPU hardware.

### 1.4 Objectives
1. **Normalized Analytical Storage & Defense-in-Depth Security:** Transform raw retail CSV data into a clean `5`-table SQLite database (`9,994` rows) enforced by AST allowlisting, read-only URI mode, `PRAGMA query_only`, custom SQLite authorizer callbacks, and automatic `500`-row caps.
2. **Natural-Language Database Querying:** Build a schema-grounded Gemini Text-to-SQL translator achieving high execution parity with deterministic pattern fallbacks when offline.
3. **Honest Predictive & Anomaly Pipelines:** Prepare strictly chronological, leakage-free time-series datasets (`2014`–`2017`) to train and benchmark an LSTM monthly forecaster and a 1D-CNN daily anomaly autoencoder against classical statistical baselines (`Seasonal Naive`, `Rolling Mean`, `Exponential Smoothing`, `Linear Trend`, and `Robust Rolling Z-Score`).
4. **Local Semantic Knowledge Base (RAG):** Index `36` curated Markdown business playbooks and metric glossaries (`62` chunks) into a persistent offline ChromaDB vector store powered by `all-MiniLM-L6-v2`.
5. **Automated Root Cause Investigation:** Implement a drill-down diagnostic engine quantifying multi-dimensional net changes (categories, sub-categories, regions, segments, discount tiers) alongside Bennet Orders-versus-AOV decomposition with exact financial reconciliation.
6. **Evidence-Checked AI Synthesis & Full Dashboard Delivery:** Build `BusinessAssistantService` enforcing strict separation between **Database Facts**, **Retrieved Knowledge**, and **Model Interpretation**, paired with a responsive `10`-view Streamlit interface and comprehensive automated testing.

### 1.5 Scope & Deliverables
The scope covers an offline-reproducible analytical prototype over the verified Sample Superstore retail dataset (`2014-01-03` to `2017-12-30`). Real-time ERP write-back, multi-tenant role-based enterprise authentication, production network deployment, and live streaming Kafka ingestion lie outside scope. Phase 17 deliverables conclude with source code, `359` passing `pytest` tests, benchmark JSON artifacts, `10` Matplotlib evaluation charts, `15` editable Mermaid architecture/workflow diagrams (plus `12` high-DPI exported PNG/SVG figures), live browser screenshot evidence, verified documentation, and this academic report (`docs/FINAL_PROJECT_REPORT.md` + rendered A4 PDF `docs/submission/SmartBI_Final_Project_Report.pdf`). *(Phase 18 presentation slides and viva preparation are intentionally kept separate per roadmap discipline.)*

---

## Chapter 2: Literature Review & Existing System Analysis

### 2.1 Evolution of Business Intelligence Systems
Classical BI platforms (OLAP cubes, static SQL reporting portals) excel at repeatable descriptive aggregation over star or snowflake schemas, but exhibit high latency between an executive question and schema-specific SQL engineering. Self-service visualization tools improved visual exploration while leaving root-cause diagnosis—explaining *why* a metric shifted across nested attributes—largely manual. Conversational BI attempts to bridge that latency using Natural Language Interfaces to Databases (NLIDB).

### 2.2 Neural Text-to-SQL and Execution Safety
As surveyed comprehensively by Katsogiannis-Meimarakis and Koutrika (2023) in *The VLDB Journal*, modern Text-to-SQL systems evolved from slot-filling grammars and sequence-to-sequence models toward large pre-trained language models performing zero-/few-shot schema linking. While LLMs handle aggregation phrasing effectively, production surveys highlight two persistent risks: dialect syntax drift and arbitrary SQL generation. `SmartBI` addresses execution risk through lightweight, self-contained SQLite storage (Hipp, 2000; SQLite Architecture) layered beneath deterministic `sqlglot` AST statement allowlisting and OS/driver-level read-only enforcement.

### 2.3 Sequence Deep Learning vs. Classical Statistical Forecasting
Hochreiter and Schmidhuber (1997) introduced Long Short-Term Memory (LSTM) recurrent networks using multiplicative input, forget, and output gates to mitigate vanishing gradients over extended temporal horizons. LeCun, Bengio, and Hinton (2015) further synthesized how deep neural representations automate hierarchical feature learning across spatial (`CNN`) and sequential (`RNN`/`LSTM`) modalities. However, standard forecasting texts—most notably Hyndman and Athanasopoulos (*Forecasting: Principles and Practice*, FPP3)—demonstrate that when monthly series contain short histories (`n <= 48` observations) and pronounced annual seasonality, parsimonious seasonal-naive (`t - 12`) baselines frequently outperform over-parameterized neural architectures. Following FPP3 methodological rigor, `SmartBI` implements `Seasonal Naive` (`y_hat_t = y_{t-12}`), `Rolling Mean`, `Exponential Smoothing`, and `Linear Trend` alongside `LSTM` and uses symmetric metrics (`MAE`, `RMSE`, `sMAPE`) rather than hiding unfavorable neural comparisons.

### 2.4 Unsupervised Deep Autoencoders vs. Robust Statistical Anomaly Detection
Because transactional business logs rarely provide labeled anomaly ground truth, unsupervised anomaly detection relies either on statistical dispersion estimators (median and Median Absolute Deviation, `MAD`) or reconstruction-error thresholds learned by convolutional/recurrent autoencoders trained solely on nominal windows. Because uncalibrated synthetic benchmarks can overstate recall, rigorous evaluation mandates independent synthetic perturbations (spikes, clusters, level shifts) tested against robust rolling baselines.

### 2.5 Retrieval-Augmented Generation (RAG) & Dense Bi-Encoders
Lewis et al. (2020) formalized Retrieval-Augmented Generation (RAG), coupling non-parametric dense document indices with parametric generative models to ground knowledge-intensive tasks in verifiable external corpora without retraining model weights. Reimers and Gurevych (2019) introduced Sentence-BERT (`SBERT`), demonstrating that Siamese bi-encoder transformers (`all-MiniLM-L6-v2` in modern sentence-transformers) generate semantically meaningful fixed-width dense embeddings (`384` dimensions) enabling millisecond cosine similarity lookup via vector stores such as ChromaDB (`1.0.x`).

### 2.6 LLM Grounding and Hallucination Mitigation
Even with RAG and database tooling, unconstrained generative summaries routinely extrapolate unsupported percentages, alter identifiers, or claim causal proof from observational correlations. `SmartBI` solves this via **post-generation deterministic verification**: instead of trusting Gemini prose blindly, `ResponseValidator` extracts every currency figure, percentage, integer metric, entity ID, and date reference from the JSON payload and rejects any response containing tokens absent from the verified `EvidencePacket`.

### 2.7 Comparative Analysis & Identified Research Gaps

| Dimension | Static BI Dashboards | Standalone LLM Chatbots | Pure ML Notebooks | `SmartBI` Integrated Architecture |
|---|---|---|---|---|
| **NL Querying & Schema Safety** | None (manual SQL) | Unvalidated prompts / risky SQL | None | Schema-aware Text-to-SQL + `4`-layer `sqlglot`/RO guard |
| **Predictive & Anomaly Context** | Historical visuals only | None (invented forecasts) | Isolated scripts; no UI | Trained `LSTM` + `1D-CNN` compared honestly vs baselines |
| **Domain Knowledge Grounding** | External wikis | Parametric guesswork | None | Offline ChromaDB RAG (`36` docs / `62` chunks) |
| **Root Cause Attribution** | Manual slice-and-dice | Qualitative guessing | Ad-hoc scripts | Reconciled `5`-dimension drill-down + Bennet decomposition |
| **Numeric Anti-Hallucination** | Exact (no NL text) | None | N/A | Strict `ResponseValidator` + sanitized deterministic fallback |

---

## Chapter 3: System Requirements & Feasibility Study

### 3.1 Functional Requirements
- **FR1 — Warehouse ETL & Normalization:** Load `Sample - Superstore.csv`, resolve canonical product identifiers across encoding duplicates, normalize into `5` relational SQLite tables, and validate exact financial totals.
- **FR2 — Read-Only Natural-Language Querying:** Translate English analytical queries into SQLite `SELECT`/`WITH` statements, enforce safety gates, execute read-only, and return capped tables (`<= 500` rows).
- **FR3 — Exploratory Business Analytics:** Compute verified KPIs (`revenue`, `profit`, `margin`, `orders`, `AOV`, `repeat rate`), multi-granularity trends, category/region breakdowns, discount tier impact, and Pareto customer/product concentration.
- **FR4 — Forecasting & Baselines:** Provide interactive `1`–`6` month forecasting combining `Seasonal Naive`, statistical baselines, and trained Keras `LSTM` with honest `2017` test metrics.
- **FR5 — Anomaly Monitor & Handoff:** Detect daily revenue/order/discount irregularities via `1D-CNN Autoencoder` and `Robust Rolling Z-Score`, forwarding flagged dates seamlessly to Root Cause Investigation.
- **FR6 — Local RAG Knowledge Retrieval:** Ingest Markdown business playbooks into persistent ChromaDB and retrieve top-`k` snippets with source citations.
- **FR7 — Root Cause Investigator:** Rank contributing product categories, sub-categories, regions, segments, and discount buckets for any period delta or anomaly date with `100%` mathematical reconciliation parity.
- **FR8 — Evidence-Checked AI Copilot:** Route natural-language queries across services, synthesize structured insights (online Gemini or offline fallback), validate all claims against evidence, and separate Database Facts, Retrieved Knowledge, and Model Interpretation.
- **FR9 — Multi-Page Interactive Dashboard:** Expose all services in a cohesive, responsive `10`-view Streamlit UI with caching and health diagnostics.

### 3.2 Non-Functional Requirements
- **Security & Privacy:** Never expose `.env` API keys; enforce multi-layer read-only SQL execution; mask customer names behind hashed/anonymized identifiers where PII exposure audits apply; HTML-escape dynamic Markdown text; redact unverified LLM draft snippets on validation fallback.
- **Reproducibility & Honesty:** Strict time-ordered train/validation/test splits (`2014–2015` / `2016` / `2017`), fixed random seeds (`42` training, `202` independent anomaly benchmark), full separation of synthetic anomaly benchmarks from real historical scans, and transparent reporting of baseline wins.
- **Performance:** Sub-second cached dashboard reloads (`< 10 ms` cache hits), sub-second offline RAG/Investigator execution, and graceful timeout guards (`5.0 s` SQL query limit).
- **Maintainability:** Modular `services/` packages, clear single-responsibility helper functions, `12` core `requirements.txt` libraries, and `> 300` automated `pytest` tests.

### 3.3 Hardware & Software Specification (Measured Environment)
- **Processor:** `12th Gen Intel(R) Core(TM) i5-12450H` (`12` logical cores)
- **Memory & Accelerator:** `15.68 GB` RAM, CPU-only inference/training (no discrete CUDA required)
- **Operating System:** Windows 11 (`Windows-11-10.0.26300-SP0`, `AMD64`, PowerShell)
- **Runtime:** Python `3.12.10` inside dedicated virtual environment (`.venv`)
- **Pinned Core Dependencies (`requirements.txt`):** `python-dotenv>=1.0.1`, `pytest>=8.0.0`, `pandas>=2.2.0`, `google-genai>=3.0.0`, `sqlglot>=25.0.0`, `scikit-learn>=1.5.0`, `matplotlib>=3.9.0`, `tensorflow>=2.18.0` (`2.21.0` CPU verified), `chromadb>=1.0.0`, `sentence-transformers>=3.0.0`, `streamlit>=1.40.0`, `plotly>=5.24.0`

### 3.4 Technical, Operational & Economic Feasibility
- **Technical Feasibility:** Every deep network is intentionally compact (`LSTM` `329` params, `1D-CNN` `114` params) and embeddings use `all-MiniLM-L6-v2` (`~80 MB`), enabling full retraining and ChromaDB indexing on laptop CPU in seconds rather than hours.
- **Economic Feasibility:** Relies 100% on open-source local tooling (SQLite, TensorFlow CPU, Sentence Transformers, ChromaDB, Streamlit) paired optionally with Google Gemini Free Tier (`gemini-3.5-flash-lite`), incurring zero hosting or proprietary BI licensing costs for academic evaluation.
- **Operational Feasibility:** Dual-mode assistant architecture (`Live Gemini` + `Offline Deterministic Fallback`) guarantees the dashboard and evaluation workflows remain operational even without internet connectivity or active API quota.

---

## Chapter 4: Dataset Analysis & Normalized Database Design

### 4.1 Verified Dataset Profile
`SmartBI` utilizes the Sample Superstore Sales dataset (`data/raw/Sample - Superstore.csv`), spanning four complete calendar years (`2014-01-03` to `2017-12-30`). Every automated script and dashboard widget validates exact parity against the following baseline totals:

| Metric | Verified Database Value |
|---|---|
| **Order Line Items (`order_items`)** | `9,994` rows |
| **Unique Orders (`orders`)** | `5,009` orders |
| **Unique Customers (`customers`)** | `793` customers (`781` repeat customers = `98.49%`) |
| **Unique Products (`products`)** | `1,862` products |
| **Geographic Locations (`locations`)** | `632` distinct `(country, city, state, postal_code, region)` keys |
| **Total Sales Revenue** | **`$2,297,200.86`** |
| **Total Net Profit** | **`$286,397.02`** (`12.47%` overall profit margin) |
| **Total Units Sold** | `37,873` units |
| **Average Order Value (AOV)** | `$458.61` (`total_sales / 5,009`) |
| **Technology Sales** | `$836,154.03` |
| **Furniture Sales** | `$741,999.80` |
| **Office Supplies Sales** | `$719,047.03` |

### 4.2 Data Hygiene & Product Canonicalization
Inspection during Phase 2 (`scripts/inspect_dataset.py` -> `docs/DATA_REPORT.md`) uncovered `32` `product_id` codes associated with two slightly varying `product_name` strings in the raw CSV (resulting from punctuation/naming differences across order lines). To eliminate duplicate primary key failures while preserving exact line-level audit fidelity, [`scripts/load_database.py`](../scripts/load_database.py) stores the most frequent/canonical label in `products.product_name` while retaining the verbatim line-item description in `order_items.product_name`. Zero rows or revenue dollars are dropped or altered (`$2,297,200.86` exact raw-to-SQLite match).

### 4.3 Relational Schema & Normalization (3NF)
To eliminate update anomalies and enable fast indexed analytical joins across customer segments, geographies, orders, and product lines, raw flat CSV records (`21` columns) are normalized into five interrelated tables in `data/business_intelligence.db` (`database/schema.sql`):

![Normalized SQLite Warehouse ER Schema](diagrams/exported/06_database_er_diagram.png)
*Figure 4.1: Normalized 5-table SQLite relational warehouse schema (`customers`, `locations`, `products`, `orders`, `order_items`).*

### 4.4 Independent Verification Parity
During Phase 16 (`scripts/evaluate_system.py`), `20` analytical checkpoints—covering global KPIs, yearly sales progression (`2014`–`2017`), category totals, regional profits, customer segments, ship modes, top sub-categories, loss-making sub-categories (`Tables -$17,725.48`, `Bookcases -$3,472.56`, `Supplies -$1,189.10`), and discount bucket profitability—were recomputed via standalone raw `sqlite3` SQL queries directly against `business_intelligence.db` and asserted against `AnalyticsService` outputs: **all `20/20` (`100.0%`) matched exactly within `$0.02` rounding tolerance.**

---

## Chapter 5: System Architecture & Detailed Component Design

### 5.1 Multi-Layer Connected Architecture
`SmartBI` follows a strict layered architecture preventing tight UI coupling and unsafe data flows:

1. **Presentation & State Layer (`app.py`, `app/views/`, `app/state.py`):** Renders `10` Streamlit pages, enforces sidebar global filters, caches deterministic KPI queries (`@st.cache_data`), and maintains singleton backend instances (`@st.cache_resource`).
2. **Unified Intelligence Orchestrator (`services/insights/orchestrator.py`):** Accepts user queries via `BusinessAssistantService.ask()`, executes `ScopeValidator`, classifies multi-label analytical intent via `IntentClassifier`, routes execution across backend services, builds a structured `EvidencePacket`, calls `InsightGenerator`, audits every response via `ResponseValidator`, and invokes `DeterministicFallbackBuilder` when required.
3. **Domain & AI Services (`services/` + `rag/`):**
   - `TextToSQLService` (`services/text_to_sql/`)
   - `AnalyticsService` (`services/analytics/`)
   - `ForecastingService` (`services/forecasting/`)
   - `AnomalyDetectionService` (`services/anomaly_detection/`)
   - `RootCauseInvestigatorService` (`services/investigator/`)
   - `RAGService` (`rag/`)
4. **Defense-in-Depth Security & Persistence Layer (`services/sql_safety/`, `database/`):** `SQLSafetyValidator` validates SQL syntax/AST before `DatabaseService` opens `data/business_intelligence.db` exclusively in read-only mode.

![SmartBI High-Level Multi-Layer System Architecture](diagrams/exported/01_high_level_architecture.png)
*Figure 5.1: Connected 6-layer system architecture integrating Streamlit UI, Gemini Orchestrator, 6 specialized services, safety validators, SQLite, Keras models, and ChromaDB.*

### 5.2 Data Flow Diagrams (DFD Level 0 & Level 1)

![Data Flow Diagram Level 0](diagrams/exported/04_dfd_level_0.png)
*Figure 5.2: Level 0 Context Diagram highlighting external user, Google Gemini structured JSON API, and local Superstore/SQLite/RAG stores.*

![Data Flow Diagram Level 1](diagrams/exported/05_dfd_level_1.png)
*Figure 5.3: Level 1 Process Decomposition from natural-language intent classification through read-only SQLite, ML/RAG engines, Evidence Audit Gate, and 3-section UI rendering.*

### 5.3 End-to-End Query Execution Sequence

![End-to-End Sequence Diagram](diagrams/exported/12_ai_assistant_sequence_diagram.png)
*Figure 5.4: End-to-end execution sequence trace showing SQL safety enforcement, ML/RAG evidence collection, structured Gemini synthesis, and numeric/ID verification.*

---

## Chapter 6: Methodology & Mathematical Formulations

*(Every formula below matches the verified implementation in `services/analytics/`, `services/investigator/`, `services/forecasting/`, `services/anomaly_detection/`, and `rag/`.)*

### 6.1 Financial KPI & Bennet Root-Cause Attribution Mathematics

Let $S_i, P_i, Q_i, d_i$ denote sales, profit, quantity, and discount fraction of line item $i \in \{1, \dots, N\}$, and let `M` denote distinct `order_id` count:

$$\text{Revenue} = \sum_{i=1}^{N} S_i, \quad \text{Profit} = \sum_{i=1}^{N} P_i, \quad \text{Profit Margin (\%)} = \frac{\sum_{i=1}^{N} P_i}{\sum_{i=1}^{N} S_i} \times 100, \quad \text{AOV} = \frac{\sum_{i=1}^{N} S_i}{M}$$

For comparing two periods (Current `1` vs Baseline `0`), the Root Cause Investigator decomposes net revenue delta $\Delta R = R_1 - R_0$ across disjoint dimension slices $k \in \mathcal{D}$ (e.g., `Furniture`, `Office Supplies`, `Technology`) with exact linear reconciliation:

$$\Delta R = \sum_{k \in \mathcal{D}} \left(R_{1,k} - R_{0,k}\right), \quad \text{Contribution Share}_k = \frac{\Delta R_k}{\Delta R} \times 100\%$$

Furthermore, because $R = O \times \text{AOV}$ (Order Count $\times$ Average Order Value), `services/investigator/` performs exact symmetric **Bennet mid-point decomposition** splitting $\Delta R$ into Volume (Order Count) Effect and Basket Size (AOV) Effect without residual error:

$$\Delta R = (O_1 - O_0) \cdot \frac{\text{AOV}_0 + \text{AOV}_1}{2} + (\text{AOV}_1 - \text{AOV}_0) \cdot \frac{O_0 + O_1}{2}$$

Here the first term measures the **Order Volume Effect** and the second measures the **Average Order Value (AOV) Effect**. Adding the two terms simplifies identically to $O_1\text{AOV}_1 - O_0\text{AOV}_0 = R_1 - R_0$, accounting for **`1.0000` financial reconciliation parity** across all `17/17` benchmark investigations.

### 6.2 Multi-Layer Text-to-SQL Safety Model

![Text-to-SQL Pipeline](diagrams/exported/07_text_to_sql_workflow.png)
*Figure 6.1: Text-to-SQL generation, `sqlglot` AST statement verification, and read-only execution.*

Every LLM-generated or user-entered SQL query must satisfy a conjunctive four-layer guard (`services/sql_safety/validator.py` + `database/db_service.py`):
1. **Lexical & Comment Check:** Strips empty inputs; blocks stacked semicolons separating multiple statements; blocks dangerous SQLite keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `REPLACE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`) and internal `sqlite_master` metadata probing.
2. **AST Parsing (`sqlglot`):** Parses into a SQLite syntax tree verifying exactly `1` top-level `Select` or `With` CTE statement with table references restricted to the `5` approved schema tables.
3. **Engine Read-Only Enforcement:** Connects using SQLite URI `?mode=ro`, issues `PRAGMA query_only = ON`, and registers `sqlite3.Connection.set_authorizer(...)` rejecting non-`SQLITE_SELECT` / non-`SQLITE_READ` operations inside the C engine.
4. **Resource Guard:** Applies an automatic `500`-row ceiling and `5.0`-second timeout (`SQLiteConnection` progress handler).

### 6.3 Chronological Time-Series Preparation & LSTM Forecasting

![LSTM Forecasting Workflow](diagrams/exported/08_lstm_forecasting_workflow.png)
*Figure 6.2: Leakage-free monthly aggregation (`n=48`), `24/12/12` split, `9`-feature scaling fit strictly on training data, and honest comparison.*

Monthly sales ($n = 48$ months, `2014-01` to `2017-12`) are split chronologically with zero shuffling:
- **Train:** `2014-01` to `2015-12` (`24` months -> `18` supervised `(6, 9)` sequences using lookback $L = 6$ and `9` engineered lag/calendar/rolling features; `MinMaxScaler` fit exclusively on the `24` training rows)
- **Validation:** `2016-01` to `2016-12` (`12` months) for early stopping & hyperparameter validation
- **Test:** `2017-01` to `2017-12` (`12` unseen months)

At each timestep `t` inside the `LSTM(8)` hidden layer followed by `Dense(1)` linear readout (`329` trainable parameters total), forget ($f_t$), input ($i_t$), candidate ($\tilde{c}_t$), cell ($c_t$), output ($o_t$), and hidden ($h_t$) states update via standard LSTM gating:

$$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f), \quad i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c x_t + U_c h_{t-1} + b_c)$$
$$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o), \quad h_t = o_t \odot \tanh(c_t), \quad \hat{y}_{t+1} = w^\top h_t + b_y$$

Models are compared symmetrically against **Seasonal Naive** ($\hat{y}_t = y_{t-12}$), **Rolling Mean-3** ($\frac{1}{3}\sum_{j=1}^{3} y_{t-j}$), **Exponential Smoothing**, and **Linear Trend** using:

$$\text{MAE} = \frac{1}{T}\sum_{t=1}^{T}|y_t - \hat{y}_t|, \quad \text{RMSE} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}(y_t - \hat{y}_t)^2}, \quad \text{sMAPE} = \frac{100\%}{T}\sum_{t=1}^{T}\frac{2|y_t - \hat{y}_t|}{|y_t| + |\hat{y}_t|}$$

### 6.4 1D-CNN Autoencoder vs. Robust Rolling Z-Score Anomaly Detection

![1D-CNN Autoencoder Architecture](diagrams/exported/09_cnn_autoencoder_architecture.png)
*Figure 6.3: Unsupervised 7-day sliding window 1D-CNN Autoencoder (`114` params) and Robust Rolling Z-Score (`MAD`) evaluation.*

Daily calendar sales (`2014-01-03` to `2017-12-30`, reindexed with explicit `0.0` on non-order days) are segmented into `7`-day sliding windows $X \in \mathbb{R}^{7 \times 1}$. The compact encoder applies `Conv1D(filters=8, kernel_size=3, ReLU)` $\to$ `BatchNormalization` $\to$ `MaxPooling1D(2)` into a compressed temporal latent map, followed by `UpSampling1D(2)` $\to$ `Conv1D(1, kernel_size=3, linear)` (`114` parameters). Anomaly score is defined by window Mean Squared Error:

$$e(X) = \frac{1}{7}\sum_{\tau=1}^{7}\left(X_\tau - \hat{X}_\tau\right)^2, \quad \text{Flag anomaly iff } e(X) > \tau_{P95}^{\text{val}} = 0.013993$$

The statistical baseline computes robust rolling center and spread over a `21`-day backward window $W_t$ using the median and **Median Absolute Deviation (MAD)**:

$$\text{MAD}_t = \text{median}\left(|y_j - \tilde{y}_t|\right)_{j \in W_t}, \quad z_t^{\text{robust}} = \frac{0.6745 \cdot (y_t - \tilde{y}_t)}{\max(\text{MAD}_t, \epsilon)}$$

flagging anomalies when $|z_t^{\text{robust}}| \ge 2.5$.

### 6.5 Local Dense Vector RAG (ChromaDB + MiniLM)

![RAG Retrieval Pipeline](diagrams/exported/10_rag_retrieval_pipeline.png)
*Figure 6.4: Offline Markdown ingestion (`36` docs -> `62` chunks), `384`-d embeddings, and cosine similarity scoring.*

Markdown documents under `rag/knowledge_base/` are split along semantic Markdown headers into `62` overlapping chunks and embedded with normalized `384`-dimensional dense vectors $\mathbf{e}(c) \in \mathbb{R}^{384}$ via `sentence-transformers/all-MiniLM-L6-v2`. Retrieval scores semantic relevance via cosine similarity and evaluates ranked results ($k \in \{1, 3, 5\}$) with `Recall@k` and **Mean Reciprocal Rank (MRR)**:

$$\text{sim}(\mathbf{q}, \mathbf{c}) = \frac{\mathbf{q}^\top \mathbf{c}}{\|\mathbf{q}\|_2 \|\mathbf{c}\|_2}, \quad \text{MRR} = \frac{1}{|Q|}\sum_{i=1}^{|Q|}\frac{1}{\text{rank}_i}$$

### 6.6 Root Cause Drill-Down & Evidence Validation Gate

![Root Cause Investigator](diagrams/exported/11_root_cause_investigator_workflow.png)
*Figure 6.5: SQL-safe 5-dimension drill-down ranking and Bennet Orders-vs-AOV explanation.*

![Evidence Validation & Fallback](diagrams/exported/13_evidence_validation_fallback_flowchart.png)
*Figure 6.6: Deterministic `ResponseValidator` gate auditing numeric figures, entity IDs, dates, and causal claims.*

Before rendering any AI Copilot narrative, `ResponseValidator` parses every float/currency figure, percentage, date string, and entity identifier emitted in the structured LLM JSON (`executive_summary`, `database_facts`, `retrieved_knowledge`, `model_interpretation`, `recommendations`) and verifies exact membership (or rounding tolerance) within the serialized `EvidencePacket`. Any mismatch sets status `VALIDATION_FAILED_FALLBACK`, **redacts raw unverified draft strings** (`'[REDACTED_UNVERIFIED_CLAIM]'` inside `rejected_reasons`), and returns a clean deterministic summary built exclusively from validated database/model dicts.

---

## Chapter 7: Implementation & Dashboard Engineering

### 7.1 Modular Repository Layout
Every tier of `SmartBI` maps cleanly to dedicated folders:
- `app.py` + `app/` (`state.py`, `service_registry.py`, `components/`, `views/` across `10` views)
- `config/settings.py` (centralized path resolution, environment flags, Gemini configuration via `python-dotenv` without secret leakage)
- `database/` (`schema.sql`, `db_service.py` enforcing read-only access)
- `services/`: `sql_safety/`, `text_to_sql/`, `analytics/`, `forecasting/`, `anomaly_detection/`, `investigator/`, `insights/`, `gemini_client.py`
- `rag/`: `knowledge_base/` (`36` Markdown docs), `chunker.py`, `vector_store.py`, `retriever.py`, `service.py`
- `scripts/`: `inspect_dataset.py`, `load_database.py`, `verify_database.py`, `prepare_time_series.py`, `train_forecasting.py`, `evaluate_forecasting.py`, `train_anomaly_detector.py`, `evaluate_anomaly_detector.py`, `build_knowledge_base.py`, `evaluate_system.py`, `evaluate_end_to_end.py`, `benchmark_performance.py`, `audit_project.py`, `verify_dashboard_browser.py`, `verify_reproducibility.py`, `render_diagrams.py`
- `tests/`: `21` modular test files totaling `359` automated unit, security, UI `AppTest`, integration, and regression checks

### 7.2 Ten-Page Interactive Streamlit Architecture

![Streamlit 10-View Dashboard Architecture](diagrams/exported/14_streamlit_dashboard_architecture.png)
*Figure 7.1: Streamlit multipage routing, singleton `@st.cache_resource` service registry, and `@st.cache_data` KPI memoization.*

1. **Executive Overview:** Top-line Revenue (`$2,297,200.86`), Profit (`$286,397.02`), Margin (`12.47%`), Orders (`5,009`), Category share, and Monthly trend.
2. **AI Business Copilot:** Starter prompts, Gemini online/offline toggle, structured 3-section answer (`Database Facts` | `Retrieved Knowledge` | `Model Interpretation`), SQL trace, and validation status badge.
3. **Business Analytics:** Five tabbed sub-views (`Sales & Growth`, `Profitability & Margins`, `Products & Pareto`, `Regions & Segments`, `Discount Impact Analysis`).
4. **Sales Forecasting:** Actual monthly trajectory vs `1`–`6` month projections comparing `Seasonal Naive` (`$15,467.89` test MAE) and `LSTM` (`$21,434.01` test MAE).
5. **Anomaly Monitor:** Daily historical scan (`110` candidate irregularities), synthetic evaluation disclosure banner, and direct one-click handoff to Root Cause Investigation.
6. **Root Cause Investigator:** Interactive period-over-period delta & anomaly explanation with exact `1.0000` reconciled sub-category/discount/Bennet attribution.
7. **Knowledge Explorer:** Live inspection of the `36` Markdown playbooks (`62` chunks) and top-`k` semantic search latency/similarity inspection.
8. **Model Performance & Evaluation:** Consolidated Phase 16 audit view + `6` subsystem benchmark tabs.
9. **Data Explorer (Safe SQL):** Schema summary and read-only SQL sandbox tested against `25/25` blocked attack vectors.
10. **System Health & Status:** Live readiness checks across SQLite, Keras artifacts, ChromaDB, environment status (key presence redacted), and runtime metrics.

### 7.3 Representative Verified Dashboard Captures

![Executive Overview](screenshots/viewport_overview_1440x900.png)
*Figure 7.2: Executive Overview verifying `$2,297,200.86` revenue, `$286,397.02` profit, `5,009` orders, and responsive navigation.*

![AI Business Copilot Live Click](screenshots/interactive_copilot_revenue.png)
*Figure 7.3: Live Chrome interaction on AI Business Copilot verifying `$2,297,200.86 USD` grounded answer with separated provenance sections.*

![Root Cause Investigator](screenshots/06_root_cause_investigator_1440x900.png)
*Figure 7.4: Root Cause Investigator showing reconciled contribution shares and Bennet Orders-vs-AOV drivers.*

![Consolidated Model Performance View](screenshots/08_model_performance_1440x900.png)
*Figure 7.5: Model Performance page displaying Phase 16 Consolidated Evaluation KPIs (`14` components, `18/18` E2E, `359` tests, `7/7` security).*

---

## Chapter 8: Testing, Quality Assurance & Reproducibility Verification

### 8.1 Multi-Tier Automated Test Pyramid (`359` Tests)
The repository maintains `21` pytest modules covering configuration, ETL parity, SQL injection prevention, Text-to-SQL mocking/live integration, analytics formulas, time-series split integrity, forecasting & anomaly shapes, RAG indexing/retrieval, investigator reconciliation, assistant numeric validation/redaction, headless Streamlit `AppTest` rendering across all `10` views, `18` end-to-end user journeys, and Phase 16 security regression assertions (**`359 passed, 15 pre-existing TensorFlow/Keras warnings`**).

### 8.2 Defense-in-Depth SQL Safety & Security Audit (`7/7 PASS`)
Dedicated security auditing (`scripts/audit_project.py` + `tests/test_sql_safety.py` + `tests/test_system_regression.py`) verified:
- **`25/25` SQL Attacks Blocked:** Stacked queries (`; DROP TABLE orders;`), DML (`INSERT`/`UPDATE`/`DELETE`), DDL (`CREATE`/`ALTER`), `ATTACH DATABASE`, `PRAGMA`, `VACUUM`, `sqlite_master` reconnaissance, and unauthorized CTE write attempts all blocked while `3/3` valid analytical `SELECT`/`WITH` queries executed cleanly.
- **Database Engine Read-Only Lock:** Direct write attempt via `DatabaseService` fails inside SQLite C authorizer/URI lock (`?mode=ro` + `query_only=ON`).
- **Secret Hygiene:** Zero `.env` secrets or API keys committed in `git ls-files`; runtime health pages redact `GEMINI_API_KEY`.
- **PII & Cross-Site Escaping:** Customer PII masked appropriately outside restricted exploration views; dynamic Markdown/HTML rendered with proper sanitization.
- **Draft Claim Redaction:** Verified regression ensuring rejected unverified LLM tokens never leak back into user-visible `rejected_reasons` fields (`[REDACTED_UNVERIFIED_CLAIM]`).

### 8.3 Isolated Headless Chrome Browser Verification (`PASS`)
Real rendering checks (`scripts/verify_dashboard_browser.py`) launched Headless Chromium with an isolated temporary user profile against live Streamlit:
- **`10/10` pages** loaded cleanly with zero Python tracebacks or fatal console errors.
- **`0 px` horizontal overflow** verified across `4` responsive viewports (`1440x900`, `1280x720`, `1024x768`, `390x844`).
- **`2/2` live interactive UI clicks** executed (`AI Business Copilot` starter query + `Root Cause Investigator` run), capturing `15` verified PNG screenshots in [`docs/screenshots/`](screenshots/).

### 8.4 Fresh-Environment Reproducibility Methodology
To satisfy Phase 17 reproducibility standards honestly without altering the primary `.venv` or trained artifacts, [`scripts/verify_reproducibility.py`](../scripts/verify_reproducibility.py) clones only tracked source code, knowledge Markdown docs, configs, and raw `Sample - Superstore.csv` into an isolated temporary folder (`%TEMP%\smartbi_repro_*`), initializes a brand new Python `3.12` virtual environment, installs `requirements.txt`, and rebuilds the SQLite warehouse, processed time-series artifacts, LSTM model, 1D-CNN autoencoder, and ChromaDB index from scratch, followed by smoke assertions, pytest execution, and headless Streamlit launch (`/_stcore/health`). *Scope distinction: verified on a fresh `.venv` + fresh repo copy on the Windows 11 host (`fresh_venv_same_host_tested=True`); a separate blank OS / clean VM installation was not provisioned (`clean_machine_tested=False`).*

---

## Chapter 9: Experimental Results, Performance Analysis & Honest Evaluation

> **Academic Integrity Note:** Subsystems solve fundamentally different tasks (currency prediction vs binary synthetic anomaly F1 vs semantic ranking vs SQL execution) and are **never collapsed into one artificial headline accuracy score**. Unfavorable neural comparisons against simple baselines are reported transparently.

### 9.1 Cross-System Benchmark Matrix

| Subsystem | Benchmark & Sample Size | Measured Quantitative Results | Source Artifact |
|---|---|---|---|
| **Database & Analytics** | `9,994` rows vs raw SQL (`n=20`) | **`20/20` (`100.0%`)** exact parity (`$2,297,200.86` rev, `$286,397.02` profit) | `system_evaluation_report.json` |
| **SQL Safety Layer** | `25` hostile + `3` valid queries | **`25/25` blocked**, **`3/3` valid executed**, `500`-row cap & timeout enforced | `test_sql_safety.py`, `security_audit_results.json` |
| **Text-to-SQL (Gemini)** | `30` gold NL questions | **`30/30` (`100.00%`)** valid SQL execution; avg `2,534.48 ms` LLM / `6.96 ms` SQL | `text_to_sql_eval_results.json` |
| **Forecasting (Unseen 2017)** | `n=12` months (`24` train / `12` val) | `seasonal_naive` **MAE `$15,467.89`** > `lstm` MAE `$21,434.01` | `forecasting_metrics.json` |
| **Anomaly Detection (Syn.)** | `seed=202`, `364` days, `29` synthetic | `robust_rolling_zscore` **F1 `0.6800`** > `cnn_autoencoder` F1 `0.4337` | `anomaly_metrics.json` |
| **RAG Knowledge Base** | `22` supported + `4` OOD (`36` docs / `62` chunks) | `Recall@1=0.5985`, `Recall@3=0.9091`, **`Recall@5=0.9621`**, **`MRR=0.9773`**, `15.43 ms` | `rag_evaluation_results.json` |
| **Root Cause Investigator** | `17` financial scenarios | Completion `1.0000`, Recon `1.0000`, **Top-1/Top-3 `1.0000`**, `0.4067 s` (`18.82` queries) | `investigation_evaluation_results.json` |
| **Assistant (Offline)** | `34` offline + `7` adversarial scenarios | All pipeline rates **`1.0000`**, Adversarial caught **`7/7`**, avg `221.96 ms` | `insights_evaluation_results.json` |
| **Assistant (Live Gemini)** | `8` live `gemini-3.5-flash-lite` runs | Intent/Routing/Cite **`1.0000`**, Validated **`0.8750`** (`7/8` pass + `1/8` safe fallback) | `insights_live_evaluation_results.json` |
| **E2E Integration & UI** | `18` UI + backend user journeys | **`18/18 PASS`** (`14.798 s`), Chrome CDP `10/10` pages, `0 px` overflow | `end_to_end_evaluation.json`, `browser_verification_results.json` |

### 9.2 Sales Forecasting: Why `seasonal_naive` Beats `LSTM` (Honest Analysis)

| Model | `2017` Test MAE (`$`) | `2017` Test RMSE (`$`) | `2017` Test sMAPE (`%`) | Fixed `3M` Avg MAE (`$`) |
|---|---|---|---|---|
| **`seasonal_naive` (`t - 12`, Winner)** | **`15,467.89`** | **`18,985.70`** | **`28.77%`** | **`15,467.89`** |
| `exponential_smoothing` | `20,937.33` | `26,337.93` | `34.16%` | `20,937.33` |
| `lstm` (`LSTM(8)+Dense(1)`, `329` params) | `21,434.01` | `28,778.11` | `36.17%` | `21,066.61` |
| `rolling_mean_3` | `21,671.88` | `27,486.09` | `36.22%` | `21,671.88` |
| `linear_trend` | `24,897.81` | `30,000.32` | `47.55%` | `24,897.81` |

![Forecasting MAE Comparison](../data/processed/evaluation_charts/01_forecasting_mae_comparison.png)
*Figure 9.1: Unseen `2017` monthly Test MAE comparison showing `seasonal_naive` (`$15,467.89`) outperforming classical averages and the `LSTM` model (`$21,434.01`).*

![Forecasting Actual vs Predicted](../data/processed/evaluation_charts/03_forecasting_actual_vs_predicted.png)
*Figure 9.2: Monthly revenue trajectory across `2017` demonstrating strong Q4 holiday surge (`lag_12` Pearson correlation $r = 0.8469$).*

**Interpretation:** Monthly Superstore revenue exhibits dominant Q4 retail seasonality (`lag_12` $r = 0.8469$) over only `48` total months (`18` training sequences after $L=6$ windowing). As predicted by forecasting literature (Hyndman & Athanasopoulos), `seasonal_naive` captures exact Q4 year-over-year amplitude shifts (`$15,467.89` MAE), whereas a recurrent model on `18` samples under-predicts seasonal peaks (`$21,434.01` MAE). `SmartBI` retains `seasonal_naive` as the primary forecast benchmark and displays both transparently to the user.

### 9.3 Anomaly Detection: `1D-CNN` Autoencoder vs. `Robust Rolling Z-Score`

| Detector (Independent Synthetic Benchmark, `seed=202`, `n=364`, `29` Anomalies) | Precision | Recall | F1 Score | PR-AUC | TP / FP / TN / FN |
|---|---|---|---|---|---|
| **`robust_rolling_zscore` (Winner)** | **`0.8095`** | `0.5862` | **`0.6800`** | **`0.5498`** | `17 / 4 / 331 / 12` |
| `zscore_baseline` | `0.7333` | `0.3793` | `0.5000` | `0.5300` | `11 / 4 / 331 / 18` |
| `cnn_autoencoder` (`114` params, `tau=0.013993`) | `0.3333` | **`0.6207`** | `0.4337` | `0.4245` | `18 / 36 / 299 / 11` |

![Anomaly Precision Recall F1](../data/processed/evaluation_charts/04_anomaly_precision_recall_f1.png)
*Figure 9.3: Synthetic anomaly precision, recall, F1, and PR-AUC comparison across `cnn_autoencoder` and rolling statistical baselines.*

**Interpretation:** While the `1D-CNN Autoencoder` captures slightly higher raw recall (`0.6207`, catching `18/29` synthetic irregularities), it produces `36` false positives (`P = 0.3333`) and exhibits `0.0%` recall on downward level drops because the raw daily Superstore calendar contains `221` natural zero-sales days (`60.5%` sparse days), making zero-level drops statistically indistinguishable from routine inactive calendar dates. Consequently, `SmartBI` treats neural anomaly alerts strictly as **diagnostic candidates** sent to the Root Cause Investigator rather than definitive failures.

### 9.4 RAG Retrieval & Root Cause Investigator Accuracy

![RAG Retrieval Metrics](../data/processed/evaluation_charts/06_rag_retrieval_metrics.png)
*Figure 9.4: Local ChromaDB RAG evaluation (`Recall@5 = 0.9621`, `MRR = 0.9773`, `Hit@5 = 1.0000`, `15.43 ms` median latency).*

![Assistant Offline vs Live](../data/processed/evaluation_charts/08_assistant_offline_vs_live.png)
*Figure 9.5: Grounded Business Assistant comparison (`34/34` offline determinism vs `7/8` live Gemini validation + `1/8` safe fallback on `ins_22`).*

### 9.5 CPU Latency Profiling & Test Suite Evolution

![Component Response Latency](../data/processed/evaluation_charts/09_component_response_latency.png)
*Figure 9.6: Repeated-run CPU response latency profile (`@st.cache_data` overview hits average `1.27 ms` vs `507.84 ms` uncached — `398x` speedup).*

| Measured Workload (`scripts/benchmark_performance.py`, CPU-only) | Cold / Uncached (`ms`) | Warm / Cached Median (`ms`) |
|---|---|---|
| Streamlit Registry Cold Startup | `18,524.57 ms` | Reusable singleton (`@st.cache_resource`) |
| Executive Overview KPI Bundle | `507.84 ms` | **`1.27 ms`** (`398x` speedup via `@st.cache_data`) |
| RAG Semantic Search (`top_k=5`) | `14.51 ms` | `~15 ms` |
| Root Cause Investigator (`margin_drop`) | `282.58 ms` | `282.58 ms` |
| Offline Unified Assistant Query | `55.00 ms` | `55.00 ms` |
| Cold-Start End-to-End Pipeline (`359` pytest growth across Phases 1–16) | `18.52 s` | Zero regressions across `21` test files |

### 9.6 Isolated Fresh-Environment Reproducibility Outcome

Executing [`scripts/verify_reproducibility.py`](../scripts/verify_reproducibility.py) created a clean temporary checkout copy (omitting `.venv`, SQLite `.db`, Keras `.keras` models, `rag/chroma_db`, and `.env` secrets) alongside a brand-new Python `3.12.10` virtual environment on the host (`2026-11-29T15:20:41 UTC`):

| Step | Measured Duration (`s`) | Verified Status / Outcome |
|---|---|---|
| Fresh `venv` + `pip install -r requirements.txt` + `pip check` | `3.862 s` + `130.338 s` + `0.900 s` | **PASS** (`No broken requirements found.`) |
| ETL Rebuild (`inspect_dataset`, `load_database`, `verify_database`) | `6.103 s` combined | **PASS** (`9,994` items, `0` parity mismatches) |
| Time-Series + `LSTM` + `1D-CNN` Train & Eval (`5` scripts) | `142.844 s` combined | **PASS** (`lstm_lb6_u8`, `cnn_autoencoder` rebuilt) |
| Knowledge Base + RAG + Investigator + Insights Offline Eval | `59.890 s` combined | **PASS** (`62` chunks idempotent, offline benchmarks verified) |
| Isolated `pytest` Smoke + Live Streamlit Health (`/_stcore/health`) | `52.382 s` (`76 passed`) + HTTP `200` / `ok` | **PASS** (`total elapsed: 421.339 s`) |

*Honesty Scope Disclosure:* `fresh_venv_same_host_tested=True`, `fresh_copy_artifact_rebuild_passed=True`, and `clean_machine_tested=False` (verified cleanly inside an isolated fresh environment and workspace copy on the same Windows 11 host using cached local wheels; a separate blank OS / clean VM installation was not provisioned).

---

## Chapter 10: Conclusion, Limitations & Future Enhancements

### 10.1 Conclusion
`SmartBI` successfully demonstrates that relational SQL warehousing, classical and neural time-series analytics, offline dense RAG retrieval, deterministic financial root-cause attribution, and Gemini natural-language synthesis can operate inside one tightly audited, reproducible Python prototype. Most critically, every architectural layer prioritizes **verifiability over hype**: SQL queries pass AST + C-authorizer read-only gates, deep networks are compared honestly against statistical baselines without data leakage, and generative summaries undergo strict numeric/ID/date verification with zero-hallucination deterministic fallback.

### 10.2 Known Technical Limitations
1. **Small Monthly Sample Horizon (`n=48`):** Restricts recurrent deep neural generalization relative to `seasonal_naive` year-over-year heuristics.
2. **No True Ground-Truth Anomaly Labels:** Unlabeled Superstore daily records force evaluation against synthetic perturbations (`seed=202`), leaving daily downward drops indistinguishable from `221` zero-order days.
3. **Observational Attribution vs. Causal Inference:** `RootCauseInvestigatorService` delivers `100%` arithmetically reconciled accounting attribution (sub-categories, discount tiers, Bennet volume/AOV effects), **not** controlled A/B causal proof.
4. **LLM Quota & Validator Friction:** Free-tier Gemini `15` RPM throttling requires graceful offline fallback, and `ResponseValidator` deliberately prefers conservative fallback (`ins_22`) whenever minor narrative reformatting introduces unverified tokens.
5. **Single-User Local Research Architecture:** Uses file-based SQLite (`500`-row cap) and local ChromaDB; same-host fresh-venv reproducibility was verified, whereas a clean separate blank OS/VM deployment was not executed (`clean_machine_tested=False`).

### 10.3 Future Scope
- **Multi-Granularity Hierarchical Forecasting:** Extend monthly national forecasts to weekly regional/category hierarchies with larger multi-year SKU histories where deep sequence architectures (`TFT`, `N-BEATS`, tuned `LSTM`) can realize capacity advantages.
- **Zero-Order-Aware Anomaly Modeling:** Replace uniform daily calendar MSE with order-day conditional intensity (`Poisson` / `Hurdle` count + basket-size models) to improve downward drop detection sensitivity.
- **Enterprise Database Adapters & RBAC:** Abstract `DatabaseService` behind read-only PostgreSQL/Snowflake connection pools paired with role-based access control and multi-user authentication.
- **Containerized Clean-OS CI Pipeline:** Package `SmartBI` with a lightweight `Dockerfile` and GitHub Actions matrix testing Linux/Windows headless browser and dependency installation on clean runners.

---

## References (Verified Primary Academic & Technical Sources)

1. **Hochreiter, S., & Schmidhuber, J. (1997).** "Long Short-Term Memory." *Neural Computation*, Vol. 9, No. 8, pp. 1735–1780, MIT Press.
2. **LeCun, Y., Bengio, Y., & Hinton, G. (2015).** "Deep Learning." *Nature*, Vol. 521, No. 7553, pp. 436–444.
3. **Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020).** "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *Advances in Neural Information Processing Systems (NeurIPS 2020)* (arXiv:2005.11401).
4. **Reimers, N., & Gurevych, I. (2019).** "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." *Proceedings of EMNLP-IJCNLP 2019*, ACL Anthology D19-1410 (arXiv:1908.10084).
5. **Katsogiannis-Meimarakis, G., & Koutrika, G. (2023).** "A survey on deep learning approaches for text-to-SQL." *The VLDB Journal*, Vol. 32, No. 4, pp. 905–936.
6. **Hyndman, R. J., & Athanasopoulos, G.** *Forecasting: Principles and Practice* (2nd / 3rd ed.), Chapter 3 & Evaluating Forecast Accuracy (Seasonal Naive, sMAPE, Time-Series Cross-Validation). OTexts.
7. **Hipp, D. R., & SQLite Development Team.** *Appropriate Uses For SQLite / SQLite Single-File Serverless ACID Architecture*. Official SQLite Documentation (`sqlite.org`).
8. **Google AI.** *Google GenAI Official Python SDK (`google-genai`) & Gemini Structured Output Documentation* (`ai.google.dev`).

---

## Appendices

### Appendix A: Fresh-Clone Reproducibility & Setup Commands (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install exact pinned minimum dependencies
pip install -r requirements.txt
pip check

# 3. Copy placeholder config (optional offline mode works without API key)
Copy-Item .env.example .env

# 4. Rebuild SQLite database, time-series, models, and ChromaDB from raw CSV
python scripts/inspect_dataset.py
python scripts/load_database.py
python scripts/verify_database.py
python scripts/prepare_time_series.py
python scripts/train_forecasting.py
python scripts/evaluate_forecasting.py
python scripts/train_anomaly_detector.py
python scripts/evaluate_anomaly_detector.py
python scripts/build_knowledge_base.py

# 5. Run full test suite and launch Streamlit UI
pytest -v
streamlit run app.py
```

### Appendix B: Key Repository Artifacts & Deliverables Map
- Application Entry & UI: [`app.py`](../app.py), `app/views/` (`10` pages), `app/state.py`, `app/service_registry.py`
- Persistence & Security: [`database/schema.sql`](../database/schema.sql), [`database/db_service.py`](../database/db_service.py), [`services/sql_safety/validator.py`](../services/sql_safety/validator.py)
- AI & Analytical Services: `services/text_to_sql/`, `services/analytics/`, `services/forecasting/`, `services/anomaly_detection/`, `services/investigator/`, `services/insights/`, `rag/`
- Technical Documentation Suite: [`README.md`](../README.md), [`docs/INSTALLATION.md`](INSTALLATION.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/ML_MODELS.md`](ML_MODELS.md), [`docs/SERVICE_REFERENCE.md`](SERVICE_REFERENCE.md), [`docs/USER_GUIDE.md`](USER_GUIDE.md), [`docs/SYSTEM_EVALUATION.md`](SYSTEM_EVALUATION.md), [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md), [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md), [`docs/SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md)

### Appendix C: Verified Assistant Output Audit Example (`ins_22` Validation Gate Demonstration)
During live Phase 14 evaluation (`data/processed/insights_live_evaluation_results.json`), `7` out of `8` live `gemini-3.5-flash-lite` queries passed strict numeric, entity-ID, and date verification (`response_status = "SUCCESS"`), while query `ins_22` triggered `ResponseValidator` because the generated LLM summary introduced minor rounding/rephrased phrasing outside the exact serialized `EvidencePacket` numeric pool. Instead of displaying unverified text, `BusinessAssistantService` automatically set `response_status = "VALIDATION_FAILED_FALLBACK"`, scrubbed raw rejected claim values inside `rejected_reasons` using `"[REDACTED_UNVERIFIED_CLAIM]"` (verified in Phase 16 security regression `tests/test_system_regression.py`), and emitted verified deterministic database and model metrics across the three mandated evidence sections.
