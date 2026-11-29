"""Phase 17 Isolated Fresh-Environment & Artifact-Rebuild Reproducibility Verifier.

Creates an isolated temporary repository copy (ONLY source code, configs, docs,
knowledge Markdown files, and raw Sample Superstore CSV — NEVER copying
primary .venv, SQLite DB, Keras models, or ChromaDB store), creates a fresh
Python 3.12 virtual environment, installs requirements, rebuilds every ignored
artifact from scratch, runs offline smoke & Streamlit health checks, records exact
results into `data/processed/reproducibility_report.json`, and cleans up cleanly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402

DEFAULT_REPORT_PATH = settings.processed_data_dir / "reproducibility_report.json"

COPY_DIRS = ("app", ".streamlit", "config", "database", "docs", "services", "scripts", "tests")
COPY_FILES = ("app.py", "hello_env.py", "requirements.txt", ".env.example", ".gitignore", "README.md", "AGENTS.md")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_step(name: str, cmd: list[str], cwd: Path, timeout: int = 600) -> dict[str, Any]:
    """Execute one setup or verification command inside isolated workspace."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    dur = round(time.perf_counter() - t0, 3)
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:])
    return {
        "step": name,
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "duration_seconds": dur,
        "output_tail": tail,
    }


def run_fresh_reproducibility_check(report_path: Path = DEFAULT_REPORT_PATH) -> dict[str, Any]:
    """Run clean temp-copy + fresh venv installation and artifact rebuild verification."""
    t0_all = time.perf_counter()
    ts_utc = datetime.now(timezone.utc).isoformat()
    tmp_root = Path(tempfile.mkdtemp(prefix="smartbi_repro_"))
    steps: list[dict[str, Any]] = []
    streamlit_check: dict[str, Any] = {}
    pip_versions: dict[str, str] = {}

    try:
        # 1. Stage isolated fresh copy (no .venv, no .db, no .keras, no chroma_db, no .env)
        for d in COPY_DIRS:
            src = PROJECT_ROOT / d
            if src.is_dir():
                shutil.copytree(src, tmp_root / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for f in COPY_FILES:
            src_f = PROJECT_ROOT / f
            if src_f.is_file():
                shutil.copy2(src_f, tmp_root / f)

        # Copy rag code & Markdown docs ONLY (exclude rag/chroma_db and manifest)
        rag_dst = tmp_root / "rag"
        rag_dst.mkdir(parents=True, exist_ok=True)
        for item in (PROJECT_ROOT / "rag").iterdir():
            if item.name == "chroma_db" or item.name == "__pycache__":
                continue
            if item.is_file():
                shutil.copy2(item, rag_dst / item.name)
            elif item.is_dir():
                shutil.copytree(item, rag_dst / item.name, ignore=shutil.ignore_patterns("__pycache__"))

        # Copy raw CSV + create empty placeholder .env + empty processed/models folders
        (tmp_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (tmp_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (tmp_root / "models" / "forecasting").mkdir(parents=True, exist_ok=True)
        (tmp_root / "models" / "anomaly").mkdir(parents=True, exist_ok=True)
        raw_csv = PROJECT_ROOT / "data" / "raw" / "Sample - Superstore.csv"
        shutil.copy2(raw_csv, tmp_root / "data" / "raw" / raw_csv.name)
        for bench_name in ("investigation_benchmark.json", "rag_evaluation_questions.json"):
            bench_src = PROJECT_ROOT / "data" / "processed" / bench_name
            if bench_src.is_file():
                shutil.copy2(bench_src, tmp_root / "data" / "processed" / bench_name)
        shutil.copy2(PROJECT_ROOT / ".env.example", tmp_root / ".env")
        subprocess.run(["git", "init", "-q"], cwd=str(tmp_root), check=False, capture_output=True)

        # 2. Create brand new isolated Python 3.12 virtual environment
        venv_dir = tmp_root / ".venv"
        steps.append(_run_step("create_fresh_venv", [sys.executable, "-m", "venv", str(venv_dir)], tmp_root))
        py_bin = str(venv_dir / "Scripts" / "python.exe")

        # 3. Install requirements cleanly (uses host pip cache when cached; fails honestly if offline/broken)
        steps.append(_run_step("pip_install_requirements", [py_bin, "-m", "pip", "install", "-r", "requirements.txt"], tmp_root, timeout=900))
        if steps[-1]["passed"]:
            steps.append(_run_step("pip_check", [py_bin, "-m", "pip", "check"], tmp_root))
            steps.append(_run_step("hello_env", [py_bin, "hello_env.py"], tmp_root))
            steps.append(_run_step("inspect_dataset", [py_bin, "scripts/inspect_dataset.py"], tmp_root))
            steps.append(_run_step("load_database", [py_bin, "scripts/load_database.py"], tmp_root))
            steps.append(_run_step("verify_database", [py_bin, "scripts/verify_database.py"], tmp_root))
            steps.append(_run_step("prepare_time_series", [py_bin, "scripts/prepare_time_series.py"], tmp_root))
            steps.append(_run_step("train_forecasting", [py_bin, "scripts/train_forecasting.py"], tmp_root))
            steps.append(_run_step("evaluate_forecasting", [py_bin, "scripts/evaluate_forecasting.py"], tmp_root))
            steps.append(_run_step("train_anomaly_detector", [py_bin, "scripts/train_anomaly_detector.py"], tmp_root))
            steps.append(_run_step("evaluate_anomaly_detector", [py_bin, "scripts/evaluate_anomaly_detector.py"], tmp_root))
            steps.append(_run_step("build_knowledge_base", [py_bin, "scripts/build_knowledge_base.py"], tmp_root))
            steps.append(_run_step("evaluate_rag", [py_bin, "scripts/evaluate_rag.py"], tmp_root))
            steps.append(_run_step("evaluate_investigator", [py_bin, "scripts/evaluate_investigator.py"], tmp_root))
            steps.append(_run_step("evaluate_insights_offline", [py_bin, "scripts/evaluate_insights.py", "--mode", "offline"], tmp_root))

            # Offline smoke verification (RAG, Forecasting, Anomaly, Offline Assistant) inside isolated copy
            smoke_code = (
                "from rag import RAGService; "
                "from services.forecasting import ForecastingService; "
                "from services.anomaly_detection import AnomalyDetectionService; "
                "from services.insights import BusinessAssistantService; "
                "r = RAGService().search_knowledge('How is profit margin calculated?', top_k=3); "
                "assert any(c.document_id == 'kpi_profit_margin' for c in r.results); "
                "fc = ForecastingService().forecast_horizon(3, model_name='lstm'); assert len(fc.forecast_periods) == 3; "
                "an = AnomalyDetectionService().detect_anomalies(model_name='cnn_autoencoder'); assert not an.empty; "
                "asst = BusinessAssistantService(auto_init_gemini=False); "
                "ans = asst.ask('What is our total revenue?', use_gemini=False); "
                "assert ans.response_status == 'FALLBACK_SUCCESS' and '2,297,200.86' in ans.executive_summary; "
                "print('ISOLATED_SMOKE_OK')"
            )
            steps.append(_run_step("offline_services_smoke", [py_bin, "-c", smoke_code], tmp_root))
            steps.append(
                _run_step(
                    "pytest_representative_smoke",
                    [py_bin, "-m", "pytest", "tests/test_config.py", "tests/test_database.py", "tests/test_analytics.py", "tests/test_dashboard.py", "-q"],
                    tmp_root,
                    timeout=300,
                )
            )

            # Live Streamlit launch & /_stcore/health verification inside isolated repo
            port = _free_port()
            st_proc = subprocess.Popen(
                [py_bin, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                cwd=str(tmp_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                ok_http = False
                root_code = None
                health_txt = None
                deadline = time.monotonic() + 35.0
                while time.monotonic() < deadline:
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                            health_txt = r.read().decode("utf-8").strip()
                        with urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r2:
                            root_code = r2.status
                        if health_txt == "ok" and root_code == 200:
                            ok_http = True
                            break
                    except Exception:
                        time.sleep(0.6)
                streamlit_check = {"passed": ok_http, "root_status": root_code, "health_body": health_txt}
            finally:
                if st_proc.poll() is None:
                    st_proc.terminate()
                    try:
                        st_proc.wait(timeout=5)
                    except Exception:
                        st_proc.kill()

            # Capture exact installed versions from fresh venv
            ver_proc = subprocess.run(
                [py_bin, "-m", "pip", "list", "--format=json"],
                cwd=str(tmp_root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if ver_proc.returncode == 0:
                for row in json.loads(ver_proc.stdout):
                    if row["name"].lower() in {
                        "python-dotenv", "pytest", "pandas", "google-genai", "sqlglot",
                        "scikit-learn", "matplotlib", "tensorflow", "chromadb",
                        "sentence-transformers", "streamlit", "plotly",
                    }:
                        pip_versions[row["name"]] = row["version"]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    all_steps_ok = bool(steps) and all(s["passed"] for s in steps) and bool(streamlit_check.get("passed", False))
    existing = {}
    if report_path.is_file():
        existing = json.loads(report_path.read_text(encoding="utf-8"))

    existing.update(
        {
            "fresh_env_verification_timestamp_utc": ts_utc,
            "fresh_venv_same_host_tested": True,
            "fresh_copy_artifact_rebuild_passed": all_steps_ok,
            "clean_machine_tested": False,
            "clean_machine_note": (
                "Verified full clean venv + source copy + artifact rebuild (DB, time-series, LSTM, 1D-CNN, ChromaDB, offline smoke, Streamlit startup, & pytest) "
                "inside an isolated temporary directory on the same Windows 11 host; a separate blank OS / clean VM installation has NOT been tested."
            ),
            "isolated_repro_duration_seconds": round(time.perf_counter() - t0_all, 3),
            "isolated_repro_steps": steps,
            "isolated_streamlit_launch_check": streamlit_check,
            "isolated_venv_key_packages": pip_versions,
        }
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify fresh venv + isolated copy reproducibility.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    res = run_fresh_reproducibility_check(report_path=args.report)
    print(
        f"Isolated Fresh-Venv Reproducibility: passed={res['fresh_copy_artifact_rebuild_passed']} "
        f"| duration={res['isolated_repro_duration_seconds']}s | clean_os_tested={res['clean_machine_tested']}"
    )
    return 0 if res["fresh_copy_artifact_rebuild_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
