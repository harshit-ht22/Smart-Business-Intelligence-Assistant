# Phase 12: RAG Knowledge Base, Sentence Transformers & ChromaDB Documentation

## 1. Architecture Overview

Phase 12 implements an offline, Gemini-independent **Retrieval-Augmented Generation (RAG)** knowledge layer under `rag/` combining local CPU embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with persistent vector storage (`ChromaDB`).

```mermaid
flowchart TD
    DOCS["rag/knowledge_base/ (36 Markdown Docs, 5 Categories)"] --> LOAD["document_loader.py (UTF-8, Frontmatter, Duplicate & Hash Check)"]
    LOAD --> MF["rag/knowledge_manifest.json"]
    LOAD --> CHUNK["chunker.py (Coalescing Heading-Aware Chunker: 62 Chunks <= 248 Tokens)"]
    CHUNK --> EMB["embeddings.py (all-MiniLM-L6-v2, CPU, Normalized 384-d)"]
    EMB --> VS["vector_store.py (ChromaDB PersistentClient: rag/chroma_db)"]
    QUERY["User / Phase 13 / Phase 14 Query"] --> EMBQ["Embed Query (384-d Normalized Vector)"]
    EMBQ --> RET["retriever.py (Cosine Top-K Search + Category Filter + Threshold)"]
    VS --> RET
    RET --> |"Top Hits + Cosine Sim"| CTX["context_builder.py (<UNTRUSTED_REFERENCE_CONTEXT> + Citations + Budget)"]
    RET & CTX & VS --> SVC["RAGService (service.py)"]
    SVC --> NEXT["Phase 13 Root-Cause Investigator / Phase 14 Insights / Phase 15 Streamlit"]
```

---

## 2. Why RAG Is Required in Smart BI Assistant

- **Structured SQL vs Domain Semantics:** SQLite stores transaction values (`$2,297,200.86` revenue, `$286,397.02` profit), NOT KPI definitions, model evaluation caveats, or root-cause drill-down procedures.
- **Preventing Hallucination:** Retrieving explicit cited definitions and verified limitations keeps downstream explanations grounded instead of relying on unverified LLM memory.
- **Zero External Embedding Leaks:** All documents and user queries are embedded locally on CPU; no local business knowledge is sent to any external embedding API.

---

## 3. Knowledge Document Organization & Chunking Statistics

36 original Markdown documents (`rag/knowledge_base/`) span 5 categories (`rag/knowledge_manifest.json`):

| Category | Documents | Persisted Chunks |
| --- | --- | --- |
| `business_kpi_definitions` | `8` | `18` |
| `business_analytics` | `8` | `10` |
| `forecasting` | `6` | `13` |
| `anomaly_detection` | `7` | `13` |
| `investigation_guidelines` | `7` | `8` |
| **Total** | **`36`** | **`62`** |

### Chunking Strategy (`chunker.py`)
- Consecutive short `##` sub-sections within the same document are coalesced up to `target_words = 145` (`overlap_words = 25`) with real tokenizer enforcement (`max_tokens = 248 <= 256` MiniLM sequence ceiling) so **zero** chunk is silently truncated.
- Measured chunk statistics (`data/processed/rag_index_metadata.json`): `62` chunks, mean **`86.48` words** / **`191.47` tokens** (`max = 248` tokens), `100.0%` metadata coverage, deterministic IDs (`{document_id}__chunk_{idx:03d}`), and obsolete-chunk cleanup on rebuild paired with idempotent upserts (`count = 62` across Pass 1 & Pass 2).

---

## 4. Sentence Transformer Embeddings & ChromaDB Persistence

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace snapshot revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, local snapshot cache `931.69 MB`, PyTorch `2.15.0+cpu` execution).
- **384-Dimensional Normalized Vectors:** Each text maps to a unit-norm `384`-float dense semantic vector (`normalize_embeddings=True`, `||v||_2 = 1.0`). Warm offline cached loading takes `~0.433s`, and `EmbeddingService` caches the loaded model per process while supporting `local_files_only=True` offline-first resolution.
- **Vector Store (`rag/vector_store.py`):** Uses `chromadb.PersistentClient` (`rag/chroma_db`, collection `smartbi_business_knowledge`, HNSW metric `hnsw:space = "cosine"`). Stores explicit `EmbeddingService` vectors (`embedding_function=None`) and detects incompatible model names, vector dimensions, or index versions before querying.
- **Cosine Similarity Interpretation:** `cosine_distance = 1 - cos_sim` (`lower distance` / `higher similarity` = closer semantic orientation). Cosine similarity is a geometric alignment score, **not** a calibrated probability.

---

## 5. Retrieval Evaluation Methodology & Honest Results

Predefined offline benchmark (`data/processed/rag_evaluation_questions.json`): **`22` business questions** with predefined `relevant_document_ids` plus **`4` off-topic unsupported queries**.

### Deduplication & Metric Definitions
To prevent multiple chunks from one document inflating metrics, retrieved chunks are collapsed to unique ordered `document_id`s at their best rank before calculating:
- **Recall@K:** Proportion of `relevant_document_ids` present in top `K` unique retrieved docs.
- **Precision@K:** Proportion of top `K` unique retrieved slots matching `relevant_document_ids`.
- **Hit Rate@K:** `1.0` if at least one relevant document appears in top `K`, else `0.0`.
- **MRR:** Mean of `1 / first_relevant_rank` across benchmark questions.

### Actual Measured Evaluation Results (`scripts/evaluate_rag.py`)

| Metric | Measured Result |
| --- | --- |
| Supported Benchmark Questions | `22` |
| **Recall@1** | **`0.5985`** |
| **Recall@3** | **`0.9091`** |
| **Recall@5** | **`0.9621`** |
| **Precision@5** | **`0.3364`** |
| **Hit Rate@5** | **`1.0000`** (`22/22`) |
| **MRR** | **`0.9773`** |
| Avg / Median / P95 Query Latency | **`27.09 ms`** / **`15.43 ms`** / **`20.99 ms`** |
| Unsupported Query Rejection (`threshold = 0.25`) | `0.50` (`2/4` rejected; see analysis below) |

### Actual Retrieval Examples & Partial/Weak Cases
- **Strong Retrieval (`demo_rag.py`):**
  - *"What is profit margin and how is it calculated?"* -> Rank 1 `kpi_profit_margin` (`cos_sim = 0.6768`, `dist = 0.3232`).
  - *"How do discounts affect profitability?"* -> Rank 1 `analytics_discount_vs_profitability` (`cos_sim = 0.6278`), Rank 2 `kpi_average_discount` (`0.6228`), Rank 3 `investigate_excessive_discounts` (`0.5857`).
  - Category-filtered (`business_analytics`): *"Which sub-categories are losing money?"* -> `analytics_subcategory_performance` (`0.6253`), `analytics_product_categories` (`0.3946`), `analytics_top_and_loss_products` (`0.3764`).
- **Partial Recall@5 Cases (`2` of `22`):**
  - `rag_q04` (*"Why can high revenue coexist with low profit?"*, Recall@5 `0.6667`): retrieved `kpi_profit_margin` & `investigate_low_profit_margins` in top 4, while `analytics_discount_vs_profitability` ranked slightly outside top 5.
  - `rag_q18` (*"What does a high 1D-CNN reconstruction error indicate..."*, Recall@5 `0.5000`): retrieved `anomaly_cnn_autoencoder` & `anomaly_false_positives_and_candidates`, pushing `anomaly_reconstruction_and_thresholds` past rank 5.
- **Unsupported Rejection Tradeoff (`min_similarity = 0.25`):** Off-domain cricket (`0.1140`) and pasta (`0.1064`) queries were cleanly rejected (`has_sufficient_context = False`), whereas *"weather forecast in Mumbai"* (`0.3527`) and *"Bitcoin cryptocurrency exchange rate"* (`0.3132`) crossed `0.25` due to surface word overlap (`"forecast"`, `"seasonality"`, `"rate"`). We keep `min_similarity = 0.25` without tuning thresholds on test queries; Phase 14 will pair RAG similarity checks with LLM scope verification.

---

## 6. Security, Prompt-Injection Isolation & Offline Design

- **Untrusted Reference Isolation (`context_builder.py`):** `ContextBuilder` sanitizes tag-breakout attempts (`[filtered-tag]`) and wraps snippets inside explicit `<UNTRUSTED_REFERENCE_CONTEXT>` boundaries labelled passive reference text only.
- **Separation of Concerns:** Downstream Phase 14 prompts must enforce separate evidence sections:
  - `DATABASE_EVIDENCE` (verified read-only SQLite / `AnalyticsService` numbers)
  - `RETRIEVED_KNOWLEDGE` (cited RAG definitions & investigation procedures)
  - `MODEL_INTERPRETATION` (forecasting / anomaly interpretations with known caveats)
- **Offline Operation:** After initial HuggingFace snapshot download (`sentence-transformers/all-MiniLM-L6-v2`), `build_knowledge_base.py`, `evaluate_rag.py`, `demo_rag.py`, `RAGService`, and all 26 RAG tests run offline with `GEMINI_API_KEY` unset.

---

## 7. Future Integration Plan (Phases 13, 14 & 15)

- **Phase 13 (Root-Cause Investigator):** Queries `RAGService.retrieve_context(..., category="investigation_guidelines")` to retrieve standardized SQL drill-down rules for flagged spikes, drops, and discount losses.
- **Phase 14 (AI Insight Generation):** Merges SQLite `DATABASE_EVIDENCE` + `ForecastingService` + `AnomalyDetectionService` + `RAGService` citations into structured evidence-verified executive explanations.
- **Phase 15 (Streamlit Dashboard):** Exposes knowledge search, category filters, and source citation panels backed by `RAGService`.
