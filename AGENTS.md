# AGENTS.md: Smart Business Intelligence Assistant

## 1. Who I am and how to talk to me
- I am Harshit, a beginner 3rd-year B.Tech CSE student. I will write to you in Hinglish.
- Reply in simple Hinglish (Hindi in Roman script + English technical terms).
- Keep code, comments, docstrings, commit messages and file names in English.
- After each task, explain briefly WHAT you built and WHY, in plain language, so I can explain it in my viva. No long lectures.

## 2. The project
Smart Business Intelligence Assistant: a user asks a business question in natural language, and the system:
question -> Gemini Text-to-SQL -> SQL safety validation -> read-only SQLite -> analytics
-> (LSTM forecasting + 1D-CNN anomaly detection + RAG with ChromaDB)
-> root-cause investigator (safe SQL drill-downs) -> Gemini explanation (checked against evidence)
-> Streamlit dashboard.

Academic goal: show Database + Deep Learning + LLM/RAG working together as ONE connected system, not separate mini-projects.
Differentiator: the system detects anomalies itself and investigates the likely cause with validated SQL, and every number in the final explanation is checked against evidence.

## 3. Fixed tech stack (do not change without asking me)
- Windows, PowerShell, Python 3.12, virtual environment in `.venv`
- SQLite database; pandas for analysis
- Google Gemini API using the current official Python SDK; LangChain only where it clearly helps (prefer thin, simple code)
- Keras/TensorFlow (CPU) for the 1D-CNN and LSTM. If installation fails on Windows, STOP and propose an alternative; do not switch silently
- ChromaDB + sentence-transformers `all-MiniLM-L6-v2` for RAG
- Streamlit for the UI; pytest for tests
- python-dotenv with `.env` for secrets

## 4. Data facts (verified; never invent other dataset numbers)
Dataset: Sample Superstore Sales. Database file: `data/business_intelligence.db`.
Tables: customers, products, locations, orders, order_items.
Rows (order items): 9,994 | Orders: 5,009 | Customers: 793 | Products: 1,862 | Total sales: $2,297,200.86 | Total profit: $286,397.02.
Category sales: Technology $836,154.03; Furniture $741,999.80; Office Supplies $719,047.03.
If the real data disagrees with these numbers, STOP and tell me.

## 5. Repository layout (create folders only when a phase needs them)
```
app.py            Streamlit entry point
app/              UI pages and components
config/           settings loading
data/raw|processed
database/         schema and database service
services/         text_to_sql/, sql_safety/, analytics/, forecasting/, anomaly_detection/, investigator/, insights/
models/           forecasting/, anomaly/ (saved models)
rag/              knowledge documents and retrieval
scripts/          one-off scripts
tests/
docs/             ROADMAP.md, PROGRESS.md
```

## 6. How we work (follow this every time)
1. At the start of every task, read `docs/ROADMAP.md` and `docs/PROGRESS.md`.
2. Do ONLY the phase I name. Never start a later phase on your own.
3. Inspect the existing repo first. Reuse existing code. Do not overwrite working code.
4. When the phase is done: run the tests, update `docs/PROGRESS.md` (tick the phase, add short notes), then STOP and report.
5. In your report, show each acceptance criterion as PASS or FAIL with the real command output.
6. If a requirement is unclear or a decision truly needs me, ask one short question. Never invent requirements.
7. If something fails, show the exact error, explain the likely cause simply, and apply the smallest fix. Do not keep going past a failure.
8. Do not change files outside the current phase's scope.

## 7. Security rules (strict)
- Never read, print, log or commit `.env` or any API key. Never hard-code secrets. Keep `.env.example` with placeholder values only.
- All LLM-generated SQL must pass the SQL safety validator before execution.
- Allow only a single SELECT or WITH...SELECT statement. Block DROP, DELETE, UPDATE, INSERT, ALTER, CREATE, REPLACE, ATTACH, DETACH, PRAGMA, VACUUM and multiple chained statements. Apply row limits. Open SQLite in read-only/query_only mode.
- Do not describe this as "completely secure". It is defense-in-depth for a prototype.
- Do not install system software or change machine-wide settings. Do not use destructive commands (no `rm -rf`, no `git reset --hard`, no force push).
- Never commit data dumps, `.venv`, or model files larger than a few MB without asking.

## 8. Machine-learning honesty rules
- Never fabricate metrics, accuracy, or results. Report only numbers you actually measured.
- Always build simple baselines first (seasonal-naive/ARIMA for forecasting, z-score/STL residual for anomalies) and compare the deep model against them honestly, even if the deep model loses.
- Use time-ordered train/test splits only (no shuffling for time series). Avoid data leakage.
- The dataset has no anomaly labels: anomalies must be injected synthetically and always labelled "synthetic" in code, charts and docs.
- The final explanation must separate: Database facts, Retrieved knowledge, and Model interpretation. Do not present unsupported conclusions as facts.

## 9. Code quality
- Beginner-readable, modular, PEP 8, clear names, short docstrings, comments only where they help.
- Prefer simple code over clever abstractions. Add no dependency unless needed (list it in `requirements.txt`).
- Every phase gets tests in `tests/`. Keep functions small and testable.

## 10. Definition of done for any phase
Code works, tests pass, `docs/PROGRESS.md` updated, nothing outside scope changed, no secrets exposed, and a short Hinglish summary written for me.
