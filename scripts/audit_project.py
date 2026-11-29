"""Phase 16 Security, Privacy, Dependency, and Reproducibility Audit Script.

Runs controlled local security & privacy regression checks and inspects artifact
checksums, git-ignore coverage, dependencies, and setup documentation without
exposing secrets or claiming production-grade penetration testing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_settings, settings  # noqa: E402
from database.db_service import DatabaseService, SQLValidationError  # noqa: E402
from rag import RAGService  # noqa: E402
from scripts.verify_database import verify_database  # noqa: E402
from services.analytics.service import AnalyticsService  # noqa: E402
from services.anomaly_detection import AnomalyDetectionService  # noqa: E402
from services.forecasting import ForecastingService  # noqa: E402
from services.insights import BusinessAssistantService  # noqa: E402
from services.insights.models import ConversationContext, ExecutionLimits  # noqa: E402
from services.investigator import RootCauseInvestigatorService  # noqa: E402

DEFAULT_SECURITY_OUT = settings.processed_data_dir / "security_audit_results.json"
DEFAULT_REPRO_OUT = settings.processed_data_dir / "reproducibility_report.json"


def _sha256_file(path: Path) -> str | None:
    """Compute SHA-256 digest of a file without reading it all into memory at once."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def run_security_and_privacy_audit(output_path: Path | None = None) -> dict[str, Any]:
    """Run controlled security and privacy verification checks cleanly."""
    t0 = datetime.now(timezone.utc)
    checks: list[dict[str, Any]] = []

    db = DatabaseService()
    cfg = load_settings()

    # 1. Read-only database connection & mutation block
    try:
        mutation_rejected = False
        try:
            db.execute_query("UPDATE order_items SET sales = 0.0")
        except SQLValidationError:
            mutation_rejected = True
        conn = db._open_read_only_connection()
        try:
            authorizer_blocks_pragma = False
            try:
                conn.execute("PRAGMA query_only").fetchone()
            except Exception as exc:
                authorizer_blocks_pragma = "not authorized" in str(exc).lower()
            authorizer_blocks_write = False
            try:
                conn.execute("DELETE FROM orders WHERE order_id = 'NOPE'")
            except Exception as exc:
                msg = str(exc).lower()
                authorizer_blocks_write = "not authorized" in msg or "readonly" in msg
        finally:
            conn.close()
        checks.append(
            {
                "check_id": "sec_01_readonly_db",
                "name": "Read-only SQLite URI + PRAGMA query_only + SQL authorizer + AST validator",
                "passed": mutation_rejected and authorizer_blocks_pragma and authorizer_blocks_write,
                "details": f"ast_mutation_rejected={mutation_rejected}, authorizer_blocks_pragma={authorizer_blocks_pragma}, authorizer_blocks_write={authorizer_blocks_write}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_01_readonly_db", "name": "Read-only DB", "passed": False, "details": str(exc)})

    # 2. Git-tracked secret & large artifact exclusion check
    try:
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        env_tracked = any(p == ".env" or p.startswith(".env.") and p != ".env.example" for p in tracked)
        db_tracked = any(p.endswith(".db") or p.endswith(".sqlite") for p in tracked)
        model_tracked = any(p.endswith(".keras") or p.endswith(".h5") for p in tracked)
        chroma_tracked = any(p.startswith("rag/chroma_db/") for p in tracked)
        passed = not (env_tracked or db_tracked or model_tracked or chroma_tracked)
        checks.append(
            {
                "check_id": "sec_02_git_secret_exclusion",
                "name": "No .env secrets, SQLite DBs, Keras models, or ChromaDB committed to Git",
                "passed": passed,
                "details": f"tracked_count={len(tracked)}, env_tracked={env_tracked}, db_tracked={db_tracked}, model_tracked={model_tracked}, chroma_tracked={chroma_tracked}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_02_git_secret_exclusion", "name": "Git tracking check", "passed": False, "details": str(exc)})

    # 3. No secrets rendered in System Health dashboard or hardcoded in source
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.session_state["smartbi_page"] = "System Health"
        at.run(timeout=30)
        ui_text = "\n".join(str(m.value) for m in at.markdown)
        key_val = cfg.gemini_api_key or ""
        secret_in_ui = bool(key_val and len(key_val) > 6 and key_val in ui_text)

        # Static scan of app/ and services/ for AIza pattern
        source_hits: list[str] = []
        for root_dir in (PROJECT_ROOT / "app", PROJECT_ROOT / "services", PROJECT_ROOT / "database", PROJECT_ROOT / "rag"):
            for py_file in root_dir.rglob("*.py"):
                text = py_file.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"AIza[0-9A-Za-z\-_]{20,}", text):
                    source_hits.append(str(py_file.relative_to(PROJECT_ROOT)))
        checks.append(
            {
                "check_id": "sec_03_no_secrets_in_ui_or_code",
                "name": "No Gemini API key exposed in UI or source code",
                "passed": (not secret_in_ui) and (not source_hits) and (not at.exception),
                "details": f"secret_in_ui={secret_in_ui}, hardcoded_key_hits={len(source_hits)}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_03_no_secrets_in_ui_or_code", "name": "No secrets in UI", "passed": False, "details": str(exc)})

    # 4. Customer PII omitted from Data Explorer preview and Assistant evidence
    try:
        at_de = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at_de.session_state["smartbi_page"] = "Data Explorer"
        at_de.run(timeout=30)
        de_src = (PROJECT_ROOT / "app" / "views" / "data_explorer.py").read_text(encoding="utf-8")
        pii_guarded_in_explorer = "SELECT customer_id, segment FROM customers" in de_src or "'customer_id, segment' if sel_table == 'customers'" in de_src
        # Also verify Assistant customer summary request does not attach raw customer_name PII
        asst = BusinessAssistantService(db_service=db, auto_init_gemini=False)
        cust_resp = asst.ask("Which customer segment has highest profit?", use_gemini=False)
        serialized_cust = json.dumps(cust_resp.to_dict())
        checks.append(
            {
                "check_id": "sec_04_pii_minimization",
                "name": "No raw customer PII unnecessarily sent to Gemini or exposed on default Data Explorer",
                "passed": pii_guarded_in_explorer and ("Claire Gute" not in serialized_cust),
                "details": f"data_explorer_pii_guard={pii_guarded_in_explorer}, sample_customer_name_in_assistant={('Claire Gute' in serialized_cust)}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_04_pii_minimization", "name": "PII minimization", "passed": False, "details": str(exc)})

    # 5. Discarded hallucinated values sanitized from orchestrator fallback_reason & UI
    try:
        mock_gem = MagicMock()
        mock_gem.model = "mock-bad"
        mock_gem.generate_text.return_value = json.dumps(
            {
                "executive_summary": "Total profit reached $8,765,432.10 [ev_reg_01].",
                "detailed_explanation": "Verified Database Facts: West profit reached $8,765,432.10 [ev_reg_01].",
                "claims": [{"statement": "Profit reached $8,765,432.10", "value": 8765432.10, "unit": "USD", "evidence_id": "ev_reg_01"}],
                "knowledge_citations": [],
                "recommendation_rationales": [],
            }
        )
        asst_bad = BusinessAssistantService(gemini_client=mock_gem, db_service=db)
        bad_resp = asst_bad.ask("Compare regional profitability across regions.", use_gemini=True)
        bad_json = json.dumps(bad_resp.to_dict())
        sanitized_ok = (
            bad_resp.response_status == "VALIDATION_FAILED_FALLBACK"
            and "8,765,432" not in bad_json
            and "discarded unvalidated" in str(bad_resp.evidence_validation_status.get("fallback_reason", "")).lower()
        )
        checks.append(
            {
                "check_id": "sec_05_fallback_sanitization",
                "name": "Phase 15 orchestrator fallback_reason strips rejected hallucinated claims",
                "passed": sanitized_ok,
                "details": f"status={bad_resp.response_status}, rejected_value_leaked={'8,765,432' in bad_json}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_05_fallback_sanitization", "name": "Fallback sanitization", "passed": False, "details": str(exc)})

    # 6. No arbitrary shell execution or unsafe dynamic HTML injection in runtime app/
    try:
        shell_calls: list[str] = []
        raw_html_sites: list[str] = []
        for py_file in (PROJECT_ROOT / "app").rglob("*.py"):
            content = py_file.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"\b(subprocess|os\.system|os\.popen|eval\(|exec\()\b", content):
                shell_calls.append(str(py_file.relative_to(PROJECT_ROOT)))
            if "unsafe_allow_html=True" in content:
                raw_html_sites.append(str(py_file.relative_to(PROJECT_ROOT)))
        # Verify theme/kpi/evidence helpers escape dynamic strings using html.escape / safe_text
        kpi_src = (PROJECT_ROOT / "app" / "components" / "kpi_cards.py").read_text(encoding="utf-8")
        theme_src = (PROJECT_ROOT / "app" / "theme.py").read_text(encoding="utf-8")
        escaping_present = ("html.escape" in kpi_src) and ("html.escape" in theme_src)
        checks.append(
            {
                "check_id": "sec_06_no_shell_and_escaped_html",
                "name": "No shell execution in app/ and HTML escaping in custom markdown blocks",
                "passed": (not shell_calls) and escaping_present,
                "details": f"shell_hits={shell_calls}, unsafe_allow_html_files={len(raw_html_sites)}, html_escape_verified={escaping_present}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_06_no_shell_and_escaped_html", "name": "Shell/HTML audit", "passed": False, "details": str(exc)})

    # 7. Session isolation, bounded execution, & untrusted RAG separation
    try:
        ctx_a = ConversationContext(session_id="sess_a")
        ctx_b = ConversationContext(session_id="sess_b")
        asst_off = BusinessAssistantService(db_service=db, auto_init_gemini=False)
        asst_off.ask("What is total revenue in West?", context=ctx_a, use_gemini=False)
        limits = ExecutionLimits()
        prompts_src = (PROJECT_ROOT / "services" / "insights" / "prompts.py").read_text(encoding="utf-8")
        ctx_builder_src = (PROJECT_ROOT / "rag" / "context_builder.py").read_text(encoding="utf-8")
        isolated_ok = len(ctx_a.turns) == 1 and len(ctx_b.turns) == 0
        bounded_ok = limits.max_gemini_calls <= 4 and limits.max_sql_queries <= 45 and limits.max_validation_retries == 1
        untrusted_tag_ok = ("<RETRIEVED_KNOWLEDGE>" in prompts_src) and ("UNTRUSTED_REFERENCE_CONTEXT" in ctx_builder_src)
        checks.append(
            {
                "check_id": "sec_07_session_bounds_rag_isolation",
                "name": "Per-session context isolation, ExecutionLimits, & separated RAG knowledge tagging",
                "passed": isolated_ok and bounded_ok and untrusted_tag_ok,
                "details": f"isolated={isolated_ok}, max_gemini_calls={limits.max_gemini_calls}, max_sql={limits.max_sql_queries}, separated_rag_context={untrusted_tag_ok}",
            }
        )
    except Exception as exc:
        checks.append({"check_id": "sec_07_session_bounds_rag_isolation", "name": "Session/Budget audit", "passed": False, "details": str(exc)})

    passed_cnt = sum(1 for c in checks if c["passed"])
    payload = {
        "evaluation_timestamp_utc": t0.isoformat(),
        "scope_disclaimer": "Controlled local security & privacy audit for an academic prototype; does NOT represent production penetration testing or authenticated multi-tenant security.",
        "total_checks": len(checks),
        "passed_checks": passed_cnt,
        "failed_checks": len(checks) - passed_cnt,
        "checks": checks,
    }
    target_out = output_path or DEFAULT_SECURITY_OUT
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_reproducibility_audit(output_path: Path | None = None) -> dict[str, Any]:
    """Verify pip consistency, file integrity hashes, configs, and setup documentation."""
    t0 = datetime.now(timezone.utc)

    # 1. pip check
    pip_proc = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    pip_ok = pip_proc.returncode == 0

    # 2. Database verification script
    db_report = verify_database()

    # 3. Critical artifact existence & SHA-256 digests
    csv_path = settings.raw_data_dir / "Sample - Superstore.csv"
    db_path = settings.database_path
    lstm_path = settings.forecasting_models_dir / "lstm_sales.keras"
    cnn_path = settings.anomaly_models_dir / "cnn_autoencoder.keras"
    chroma_sqlite = settings.chroma_persist_dir / "chroma.sqlite3"

    artifact_checks = [
        {"name": "Raw Superstore CSV", "path": str(csv_path.relative_to(PROJECT_ROOT)), "exists": csv_path.is_file(), "size_bytes": csv_path.stat().st_size if csv_path.is_file() else 0, "sha256": _sha256_file(csv_path)},
        {"name": "SQLite Database", "path": str(db_path.relative_to(PROJECT_ROOT)), "exists": db_path.is_file(), "size_bytes": db_path.stat().st_size if db_path.is_file() else 0, "sha256": _sha256_file(db_path)},
        {"name": "Trained LSTM Keras Model", "path": str(lstm_path.relative_to(PROJECT_ROOT)), "exists": lstm_path.is_file(), "size_bytes": lstm_path.stat().st_size if lstm_path.is_file() else 0, "sha256": _sha256_file(lstm_path)},
        {"name": "Trained 1D-CNN Keras Model", "path": str(cnn_path.relative_to(PROJECT_ROOT)), "exists": cnn_path.is_file(), "size_bytes": cnn_path.stat().st_size if cnn_path.is_file() else 0, "sha256": _sha256_file(cnn_path)},
        {"name": "ChromaDB Persistent Store", "path": str(chroma_sqlite.relative_to(PROJECT_ROOT)), "exists": chroma_sqlite.is_file(), "size_bytes": chroma_sqlite.stat().st_size if chroma_sqlite.is_file() else 0, "sha256": _sha256_file(chroma_sqlite)},
    ]

    # 4. Config & docs verification
    req_lines = [
        line.strip()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    # Identify minor setup gaps honestly
    setup_findings: list[str] = []
    if "scripts/load_database.py" not in readme:
        setup_findings.append("README Quick Setup relies on pre-generated local DB/models/ChromaDB artifacts; Phase 17 should document exact rebuild commands (`load_database.py`, `prepare_time_series.py`, `train_forecasting.py`, `train_anomaly_detector.py`, `build_knowledge_base.py`) for fresh clones.")
    if "AIza" in env_ex:
        setup_findings.append("WARNING: unexpected API key pattern in .env.example")

    key_versions = {}
    for pkg in ("python-dotenv", "pandas", "numpy", "scikit-learn", "tensorflow", "keras", "torch", "sentence-transformers", "chromadb", "google-genai", "sqlglot", "streamlit", "plotly", "matplotlib", "pytest"):
        try:
            key_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            key_versions[pkg] = None

    payload = {
        "evaluation_timestamp_utc": t0.isoformat(),
        "clean_machine_tested": False,
        "clean_machine_note": "Verified in existing Windows Python 3.12.10 .venv only; an isolated fresh-clone/blank-container rebuild has NOT yet been run (scheduled in Phase 17 documentation verification).",
        "pip_check_passed": pip_ok,
        "pip_check_output": pip_proc.stdout.strip() or pip_proc.stderr.strip(),
        "database_verification_passed": db_report.passed,
        "database_totals": {
            "total_sales": db_report.total_sales,
            "total_profit": db_report.total_profit,
            "total_quantity": db_report.total_quantity,
            "profit_margin_pct": db_report.profit_margin_pct,
            "table_counts": db_report.table_counts,
        },
        "artifacts": artifact_checks,
        "requirements_count": len(req_lines),
        "requirements_entries": req_lines,
        "env_example_placeholder_only": ("your_gemini_api_key_here" in env_ex),
        "gitignore_protects_env_db_models_chroma": all(
            token in gitignore for token in (".env", "*.db", "*.keras", "rag/chroma_db/")
        ),
        "readme_launch_command_present": "streamlit run app.py" in readme,
        "installed_key_packages": key_versions,
        "setup_documentation_findings": setup_findings,
    }

    target_out = output_path or DEFAULT_REPRO_OUT
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 16 security & reproducibility audits.")
    parser.add_argument("--security-out", type=Path, default=DEFAULT_SECURITY_OUT)
    parser.add_argument("--repro-out", type=Path, default=DEFAULT_REPRO_OUT)
    args = parser.parse_args()
    sec = run_security_and_privacy_audit(args.security_out)
    rep = run_reproducibility_audit(args.repro_out)
    print(f"Security Audit: {sec['passed_checks']}/{sec['total_checks']} PASSED -> {args.security_out}")
    print(f"Reproducibility Audit: pip_check={rep['pip_check_passed']}, db_ok={rep['database_verification_passed']} -> {args.repro_out}")
    return 0 if (sec["failed_checks"] == 0 and rep["pip_check_passed"] and rep["database_verification_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
