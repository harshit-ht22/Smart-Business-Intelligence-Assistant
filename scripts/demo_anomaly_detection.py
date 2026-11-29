"""End-to-end offline demonstration of Phase 11 Anomaly Detection Engine."""

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.anomaly_detection import (  # noqa: E402
    AnomalyDetectionService,
    inject_synthetic_anomalies,
)


def main() -> None:
    """Print complete 12-item Phase 11 anomaly detection demonstration."""
    svc = AnomalyDetectionService()
    daily = svc.get_historical_series()
    meta = svc.get_model_metadata()
    metrics = svc.get_model_metrics()
    thrs = svc.get_thresholds()
    rec_model, rationale = svc.get_recommended_model()

    print("1. HISTORICAL DAILY SALES SUMMARY")
    print(
        f"   Days={len(daily)} ({daily['order_date'].iloc[0]}..{daily['order_date'].iloc[-1]}), "
        f"Total=${daily['sales'].sum():,.2f}, ZeroDays={int((daily['sales'] == 0).sum())}"
    )

    print("\n2. STATISTICAL BASELINE DETECTION CHECK (rolling_zscore)")
    z_summary = svc.get_anomaly_summary(model_name="rolling_zscore")
    print(f"   ScoredDays={z_summary['n_scored_days']}, Flagged={z_summary['n_potential_anomalies']}, Threshold={z_summary['threshold']}")

    print("\n3 & 4. 1D-CNN AUTOENCODER ARCHITECTURE & TRAINING RESULTS")
    arch = meta.get("model_architecture", {})
    tr = meta.get("training_results", {})
    print(
        f"   Config={arch.get('selected_config_name')}, Params={arch.get('trainable_parameters')}, "
        f"Epochs={tr.get('best_epoch')}/{tr.get('epochs_completed')}, ValLoss={tr.get('best_val_loss')}, "
        f"ValPR_AUC={tr.get('val_pr_auc')}, Duration={tr.get('training_duration_seconds')}s"
    )
    for layer in arch.get("layers", []):
        print(f"   - {layer['name']} ({layer['type']}): out={layer['output_shape']}, params={layer['param_count']}")

    print("\n5. SYNTHETIC ANOMALY INJECTION SAMPLE (NON-MUTATING COPY)")
    syn_copy, syn_info = inject_synthetic_anomalies(
        daily, seed=999, scenario_name="demo_synth", target_start_date="2017-01-01", target_end_date="2017-12-30"
    )
    print(f"   InjectedDays={syn_info['total_injected_days']} | Types={syn_info['counts_by_type']}")

    print("\n6 & 7. RECONSTRUCTION ERROR & THRESHOLD CALIBRATION")
    cnn_thr = thrs.get("models", {}).get("cnn_autoencoder", {})
    print(f"   CNN Threshold Strategies: {cnn_thr.get('comparison_strategies')}")
    print(f"   Selected CNN Threshold  : {cnn_thr.get('selected_threshold')} ({cnn_thr.get('selected_strategy')})")

    print("\n8. MODEL COMPARISON ON SYNTHETIC TEST (SEED=202)")
    import pandas as pd
    comp_df = pd.DataFrame(metrics.get("primary_comparison_table", []))
    print(comp_df.to_string(index=False))

    print("\n9. POTENTIAL HISTORICAL ANOMALIES (TOP 5 BY RECOMMENDED DETECTOR)")
    top5 = svc.get_anomaly_details(top_n=5)
    for row in top5:
        print(
            f"   {row['order_date']} | Sales=${row['actual_sales']:,.2f} | "
            f"Score={row['anomaly_score']:.3f} | Severity={row['severity']} | {row['direction']}"
        )

    print("\n10. RECOMMENDED MODEL")
    print(f"    Winner: {rec_model}")
    print(f"    Reason: {rationale}")

    print("\n11. DATE-FILTERED ANOMALY RESULTS (2017-01-01 to 2017-12-30)")
    filtered_summary = svc.get_anomaly_summary(start_date="2017-01-01", end_date="2017-12-30")
    print(f"    {filtered_summary}")

    print("\n12. GRACEFUL MISSING-MODEL HANDLING CHECK")
    with tempfile.TemporaryDirectory() as tmp_dir:
        missing_svc = AnomalyDetectionService(models_dir=Path(tmp_dir), processed_dir=Path(tmp_dir))
        print(f"    Available models without .keras: {missing_svc.get_available_models()}")
        try:
            missing_svc.load_cnn_artifacts()
        except FileNotFoundError as exc:
            print(f"    Handled missing CNN cleanly: {exc}")


if __name__ == "__main__":
    main()
