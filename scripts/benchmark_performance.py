"""Phase 16 Performance Benchmarking & Hardware Environment Profiler.

Measures repeated-run timings across cold initialization, warm calls, cached vs
uncached analytics, Keras model loading/inference, RAG retrieval, investigator,
offline assistant, and Streamlit Overview AppTest without touching production data.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from database.db_service import DatabaseService  # noqa: E402
from rag import RAGService  # noqa: E402
from services.analytics.filters import AnalyticsFilters  # noqa: E402
from services.analytics.service import AnalyticsService  # noqa: E402
from services.anomaly_detection import AnomalyDetectionService  # noqa: E402
from services.forecasting import ForecastingService  # noqa: E402
from services.insights import BusinessAssistantService  # noqa: E402
from services.investigator import InvestigationRequest, RootCauseInvestigatorService  # noqa: E402

DEFAULT_OUTPUT_PATH = settings.processed_data_dir / "performance_benchmark.json"


def _get_windows_ram_gb() -> float | None:
    """Query actual physical RAM via Windows GlobalMemoryStatusEx without extra packages."""
    if platform.system() != "Windows":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / (1024**3), 2)
    except Exception:
        return None
    return None


def _get_cpu_brand() -> str:
    """Return actual OS-reported processor string safely."""
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def collect_environment_profile() -> dict[str, Any]:
    """Inspect real OS, Python, CPU, RAM, execution device, and key package versions."""
    packages = [
        "pandas",
        "numpy",
        "scikit-learn",
        "tensorflow",
        "keras",
        "torch",
        "sentence-transformers",
        "chromadb",
        "google-genai",
        "sqlglot",
        "streamlit",
        "plotly",
        "matplotlib",
        "pytest",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    tf_devices: list[str] = []
    try:
        import tensorflow as tf

        tf_devices = [f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()]
    except Exception:
        tf_devices = ["unavailable"]

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": _get_cpu_brand(),
        "logical_cpu_cores": os.cpu_count(),
        "total_ram_gb": _get_windows_ram_gb(),
        "tensorflow_devices": tf_devices,
        "execution_mode": "CPU-only" if not any("GPU" in d for d in tf_devices) else "GPU-enabled",
        "package_versions": versions,
    }


def _summarize_timings(timings_ms: list[float]) -> dict[str, Any]:
    """Compute exact run summary statistics honestly from measured samples."""
    ordered = sorted(timings_ms)
    n = len(ordered)
    if n == 0:
        return {"runs": 0, "mean_ms": None, "median_ms": None, "min_ms": None, "max_ms": None, "p95_ms": None}
    p95_val: float | None = None
    if n >= 5:
        idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
        p95_val = round(ordered[idx], 3)
    return {
        "runs": n,
        "mean_ms": round(statistics.mean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "p95_ms": p95_val,
    }


def _measure_repeated(fn: Callable[[], Any], runs: int) -> dict[str, Any]:
    """Execute `fn` repeatedly and return statistical millisecond distribution."""
    timings: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_timings(timings)


def _measure_cold_subprocess_import() -> float:
    """Measure true fresh-process Python startup + backend service module imports (ms)."""
    code = (
        "import time; t0=time.perf_counter(); "
        "from database.db_service import DatabaseService; "
        "from services.analytics.service import AnalyticsService; "
        "from services.forecasting import ForecastingService; "
        "from services.anomaly_detection import AnomalyDetectionService; "
        "from rag import RAGService; "
        "from services.investigator import RootCauseInvestigatorService; "
        "from services.insights import BusinessAssistantService; "
        "print(round((time.perf_counter()-t0)*1000.0, 3))"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    try:
        inner_ms = float(proc.stdout.strip().splitlines()[-1])
        return inner_ms
    except Exception:
        return total_ms


def run_performance_benchmark(
    runs: int = 5,
    include_live_gemini: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run controlled cold vs warm, cached vs uncached, and component latency benchmarks."""
    bench_t0 = time.perf_counter()
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    env = collect_environment_profile()

    # 1. Cold subprocess import (fresh Python process -> true cold module import)
    cold_import_ms = _measure_cold_subprocess_import()

    # 2. Cold singleton service + model loading timings (once inside this clean process)
    t0 = time.perf_counter()
    db = DatabaseService()
    analytics = AnalyticsService(db_service=db)
    db_analytics_init_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t0 = time.perf_counter()
    fc = ForecastingService(db=db)
    _ = fc.load_lstm_artifacts()
    lstm_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t0 = time.perf_counter()
    anom = AnomalyDetectionService(db=db)
    _ = anom.load_cnn_artifacts()
    cnn_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t0 = time.perf_counter()
    rag = RAGService()
    _ = rag.check_index_health()
    rag_cold_init_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    inv = RootCauseInvestigatorService(
        db_service=db, analytics_service=analytics, anomaly_service=anom, rag_service=rag
    )
    asst_offline = BusinessAssistantService(
        db_service=db,
        analytics_service=analytics,
        forecasting_service=fc,
        anomaly_service=anom,
        investigator_service=inv,
        rag_service=rag,
        auto_init_gemini=False,
    )

    # 3. Repeated warm component operations
    measurements: list[dict[str, Any]] = []

    measurements.append(
        {
            "benchmark_name": "cold_subprocess_imports",
            "category": "cold_start",
            **_summarize_timings([cold_import_ms]),
            "notes": "Fresh Python subprocess importing all backend service modules (cold start).",
        }
    )
    measurements.append(
        {
            "benchmark_name": "cold_lstm_artifact_load",
            "category": "model_loading",
            **_summarize_timings([lstm_load_ms]),
            "notes": "Single cold load of models/forecasting/lstm_sales.keras + MinMaxScaler.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "cold_cnn_artifact_load",
            "category": "model_loading",
            **_summarize_timings([cnn_load_ms]),
            "notes": "Single cold load of models/anomaly/cnn_autoencoder.keras + threshold config.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "cold_rag_chromadb_embedder_init",
            "category": "model_loading",
            **_summarize_timings([rag_cold_init_ms]),
            "notes": "Single cold load of CPU all-MiniLM-L6-v2 embedder + ChromaDB persistent client (not rebuilt).",
        }
    )

    measurements.append(
        {
            "benchmark_name": "analytics_overview_kpis_uncached",
            "category": "analytics",
            **_measure_repeated(lambda: analytics.get_overview_kpis(), runs=runs),
            "notes": "Direct SQLite read-only KPI computation without @st.cache_data.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "analytics_filtered_bundle_uncached",
            "category": "analytics",
            **_measure_repeated(
                lambda: {
                    "kpi": analytics.get_overview_kpis(AnalyticsFilters(category="Technology", region="West")),
                    "trend": analytics.get_sales_trends(AnalyticsFilters(category="Technology", region="West")),
                },
                runs=runs,
            ),
            "notes": "Uncached multi-query analytics slice (Technology + West).",
        }
    )

    # Cached vs uncached UI bundle simulation using app.service_registry.get_cached_overview_bundle
    from app.service_registry import get_cached_overview_bundle

    get_cached_overview_bundle.clear()
    t0 = time.perf_counter()
    get_cached_overview_bundle("2014-01-03", "2017-12-30", "All", "All", "All", "All", "All")
    bundle_uncached_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    bundle_cached_stats = _measure_repeated(
        lambda: get_cached_overview_bundle("2014-01-03", "2017-12-30", "All", "All", "All", "All", "All"),
        runs=runs,
    )
    measurements.append(
        {
            "benchmark_name": "overview_bundle_first_uncached",
            "category": "caching",
            **_summarize_timings([bundle_uncached_ms]),
            "notes": "First cold cache-miss populate of get_cached_overview_bundle.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "overview_bundle_cached_hit",
            "category": "caching",
            **bundle_cached_stats,
            "notes": "Repeated @st.cache_data hits for get_cached_overview_bundle.",
        }
    )

    measurements.append(
        {
            "benchmark_name": "forecasting_seasonal_naive_3m",
            "category": "forecasting",
            **_measure_repeated(lambda: fc.forecast_horizon(horizon=3, model_name="seasonal_naive"), runs=runs),
            "notes": "Recommended baseline 3-month future projection.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "forecasting_lstm_3m",
            "category": "forecasting",
            **_measure_repeated(lambda: fc.forecast_horizon(horizon=3, model_name="lstm"), runs=runs),
            "notes": "Keras CPU LSTM 3-month recursive projection (includes artifact read).",
        }
    )
    measurements.append(
        {
            "benchmark_name": "anomaly_cnn_scoring_full_history",
            "category": "anomaly_detection",
            **_measure_repeated(lambda: anom.detect_anomalies(model_name="cnn_autoencoder"), runs=runs),
            "notes": "Causal sliding-window CNN scoring across full daily Superstore history.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "anomaly_robust_zscore_full_history",
            "category": "anomaly_detection",
            **_measure_repeated(lambda: anom.detect_anomalies(model_name="robust_rolling_zscore"), runs=runs),
            "notes": "Statistical robust rolling z-score scoring across full daily series.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "rag_semantic_retrieval_top5",
            "category": "rag",
            **_measure_repeated(lambda: rag.search_knowledge("Why can high revenue coexist with low profit?", top_k=5), runs=runs),
            "notes": "SentenceTransformer CPU query embedding + ChromaDB cosine top-5 retrieval.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "investigator_historical_anomaly",
            "category": "investigator",
            **_measure_repeated(
                lambda: inv.investigate(
                    InvestigationRequest(investigation_type="historical_anomaly", anomaly_date="2014-03-18")
                ),
                runs=runs,
            ),
            "notes": "Full multi-dimension SQL drill-down + Bennet decomposition + RAG lookup on 2014-03-18.",
        }
    )
    measurements.append(
        {
            "benchmark_name": "assistant_offline_overview",
            "category": "assistant",
            **_measure_repeated(
                lambda: asst_offline.ask("What is our total revenue and profit margin?", use_gemini=False),
                runs=runs,
            ),
            "notes": "Unified BusinessAssistantService offline deterministic orchestration (0 Gemini calls).",
        }
    )

    # Overview AppTest full Streamlit page render warm timing
    from streamlit.testing.v1 import AppTest

    app_path = str(PROJECT_ROOT / "app.py")
    measurements.append(
        {
            "benchmark_name": "streamlit_overview_page_render_warm",
            "category": "dashboard_ui",
            **_measure_repeated(
                lambda: AppTest.from_file(app_path, default_timeout=30).run(timeout=30),
                runs=min(3, runs),
            ),
            "notes": "Warm Streamlit AppTest full render of Executive Overview (singletons cached inside process).",
        }
    )

    # Optional bounded live Gemini smoke timing (1 single call ONLY if explicitly requested)
    live_probe_note = "Skipped to preserve Gemini quota; frozen 8-scenario live metrics are in insights_live_evaluation_results.json."
    if include_live_gemini and settings.has_gemini_api_key():
        asst_live = BusinessAssistantService(
            db_service=db,
            analytics_service=analytics,
            forecasting_service=fc,
            anomaly_service=anom,
            investigator_service=inv,
            rag_service=rag,
            auto_init_gemini=True,
        )
        live_timings: list[float] = []
        live_status = "UNKNOWN"
        t0 = time.perf_counter()
        live_resp = asst_live.ask("What is our total revenue across all orders?", use_gemini=True)
        live_timings.append((time.perf_counter() - t0) * 1000.0)
        live_status = live_resp.status
        measurements.append(
            {
                "benchmark_name": "assistant_live_gemini_single_smoke",
                "category": "assistant_live",
                **_summarize_timings(live_timings),
                "notes": f"Single bounded live Gemini call (model={settings.gemini_model}, status={live_status}).",
            }
        )
        live_probe_note = f"Executed 1 bounded live query (status={live_status}, {live_timings[0]:.1f} ms)."

    payload = {
        "evaluation_timestamp_utc": timestamp_utc,
        "runs_per_metric": runs,
        "total_benchmark_duration_seconds": round(time.perf_counter() - bench_t0, 3),
        "environment": env,
        "live_gemini_note": live_probe_note,
        "init_breakdown_ms": {
            "db_and_analytics_init_ms": db_analytics_init_ms,
            "lstm_artifact_load_ms": lstm_load_ms,
            "cnn_artifact_load_ms": cnn_load_ms,
            "rag_cold_init_ms": rag_cold_init_ms,
        },
        "benchmarks": measurements,
    }

    target_out = output_path or DEFAULT_OUTPUT_PATH
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 16 performance benchmark.")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--include-live", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    res = run_performance_benchmark(
        runs=args.runs,
        include_live_gemini=args.include_live,
        output_path=args.output,
    )
    print(f"Performance benchmark completed ({len(res['benchmarks'])} series in {res['total_benchmark_duration_seconds']}s)")
    print(f"Environment: {res['environment']['os']} | Python {res['environment']['python_version']} | {res['environment']['cpu_model']} | RAM {res['environment']['total_ram_gb']} GB")
    print(f"Saved -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
