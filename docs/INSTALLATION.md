# Installation and Setup Guide — SmartBI

This guide provides exact **Windows PowerShell** instructions to set up and run the **Smart Business Intelligence Assistant (`SmartBI`)** from scratch or from an existing workspace checkout.

---

## 1. Prerequisites & Measured Resource Profile
- **Operating System:** Windows 11 / Windows 10 (`AMD64` tested on `Windows-11-10.0.26300-SP0`).
- **Python Version:** Python **3.12.x** (verified on Python `3.12.10` inside `.venv`).
- **Hardware Profile (Observed Local Environment):** `12th Gen Intel(R) Core(TM) i5-12450H` (`12` logical cores), `15.68 GB` RAM, CPU-only TensorFlow & PyTorch execution (`CPU:/physical_device:CPU:0`).
- **Approximate Local Artifact Sizes:**
  - Raw Superstore CSV: `2.18 MB` (`2,287,806` bytes)
  - SQLite Database (`data/business_intelligence.db`): `2.61 MB` (`2,740,224` bytes)
  - Trained LSTM (`models/forecasting/lstm_sales.keras`): `28 KB` (`28,269` bytes)
  - Trained 1D-CNN (`models/anomaly/cnn_autoencoder.keras`): `39 KB` (`39,989` bytes)
  - Persistent ChromaDB (`rag/chroma_db/chroma.sqlite3`): `2.27 MB` (`2,375,680` bytes)
  - HuggingFace `all-MiniLM-L6-v2` cache + Python packages (`tensorflow`, `torch`, `chromadb`, `streamlit`): allow several GB of free disk space (`231.42 GB` free on test host).

---

## 2. Step-by-Step Windows PowerShell Setup

### Step 1: Verify Python 3.12
```powershell
python --version
# Expected: Python 3.12.x
```

### Step 2: Create & Activate Virtual Environment (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python hello_env.py
# Expected: Venv active : True
```

### Step 3: Install & Verify Dependencies
```powershell
python -m pip install -r requirements.txt
python -m pip check
# Expected: No broken requirements found.
```
Core packages declared in [`requirements.txt`](../requirements.txt): `python-dotenv`, `pytest`, `pandas`, `google-genai`, `sqlglot`, `scikit-learn`, `matplotlib`, `tensorflow`, `chromadb`, `sentence-transformers`, `streamlit`, `plotly`.

### Step 4: Configure Environment Variables (Required vs Optional)
```powershell
Copy-Item .env.example .env
```
Open `.env` and review:
- **Required for Live Gemini Mode Only:** Set `GEMINI_API_KEY=<your_google_ai_studio_key>` and `GEMINI_MODEL=gemini-3.5-flash-lite`.
- **Offline Operation (Without an API Key):** Leave the placeholder `GEMINI_API_KEY=your_gemini_api_key_here` as-is if testing offline! Every SQL analytics view, KPI card, forecasting baseline & LSTM projection, 1D-CNN anomaly detection, ChromaDB RAG search, Root Cause Investigator drill-down, Data Explorer, and deterministic Copilot fallback (`FALLBACK_SUCCESS`) works cleanly without calling Gemini.
- **Never commit `.env` to Git.** Keep `.env.example` strictly with placeholder values.

### Step 5: Place the Raw Dataset CSV
Download the **Sample - Superstore** dataset CSV manually and save it at:
```text
data/raw/Sample - Superstore.csv
```
Verify row counts (`9,994` rows, `0` missing values) and totals (`\$2,297,200.86` sales, `\$286,397.02` profit):
```powershell
python scripts/inspect_dataset.py
```

### Step 6: Build & Verify Normalized SQLite Database (Required)
Because `data/business_intelligence.db` is git-ignored, recreate it from the raw CSV:
```powershell
python scripts/load_database.py
python scripts/verify_database.py
```
Expected verification summary: `customers: 793`, `locations: 632`, `products: 1,862`, `orders: 5,009`, `order_items: 9,994`, `PRAGMA integrity_check: ok`, `0` FK violations, `ALL DATABASE VERIFICATION CHECKS PASSED.`

### Step 7: Prepare Time-Series Artifacts & Train/Evaluate Local Models (Required on Fresh Checkout)
All `.keras` weights and `data/processed/` CSV/NPZ artifacts are git-ignored. Recreate them deterministically:
```powershell
python scripts/prepare_time_series.py
python scripts/train_forecasting.py
python scripts/evaluate_forecasting.py
python scripts/train_anomaly_detector.py
python scripts/evaluate_anomaly_detector.py
```
*(No Gemini API key is required for any time-series, LSTM, or 1D-CNN step.)*

### Step 8: Build ChromaDB Vector Knowledge Base (Required on Fresh Checkout)
```powershell
python scripts/build_knowledge_base.py
python scripts/evaluate_rag.py
```
Expected result: `36` Markdown docs indexed idempotently into `62` chunks under `rag/chroma_db/` using `sentence-transformers/all-MiniLM-L6-v2` (`384`-d embeddings). *(First run downloads `all-MiniLM-L6-v2` weights from HuggingFace if not already cached locally.)*

---

## 3. Optional Live Gemini Setup & Evaluation Commands
Skip these if working offline or conserving Gemini Free Tier quota (`15` RPM):
```powershell
# Quick API connectivity test
python scripts/test_gemini_connection.py

# Single Text-to-SQL CLI query
python scripts/ask_business.py --question "What is the total revenue?"

# Frozen benchmark re-runs (ONLY run if intentionally re-testing live API quota)
python scripts/evaluate_text_to_sql.py --resume --delay 4.5
python scripts/evaluate_insights.py --live --delay 4.5
```

---

## 4. Launch the Application & Run Tests
### Launch Streamlit Dashboard
```powershell
python -m streamlit run app.py
```
Open browser at `http://localhost:8501`.

### Run Automated Verification Suite
```powershell
# Complete regression & integration test suite
python -m pytest -v

# Re-run deterministic offline system evaluation & security audit
python scripts/audit_project.py
python scripts/evaluate_end_to_end.py
python scripts/evaluate_system.py
```
