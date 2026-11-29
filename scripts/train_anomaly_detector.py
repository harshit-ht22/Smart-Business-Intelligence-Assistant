"""Reproducible Phase 11 1D-CNN Autoencoder training & validation-only calibration."""

import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from services.anomaly_detection import (  # noqa: E402
    DEFAULT_CNN_CANDIDATES,
    DEFAULT_DAILY_TRAIN_END,
    DEFAULT_DAILY_VAL_END,
    AnomalyEvaluationMetrics,
    build_causal_trailing_windows,
    calibrate_baselines_on_validation,
    calibrate_unsupervised_thresholds,
    compute_binary_classification_metrics,
    compute_cnn_reconstruction_errors,
    compute_dow_median_profile,
    describe_cnn_architecture,
    inject_synthetic_anomalies,
    save_cnn_model,
    select_best_cnn_candidate,
    select_recommended_anomaly_detector,
    select_validation_optimal_threshold,
    split_daily_chronologically,
)
from services.forecasting.lstm_model import get_tensorflow_runtime_info  # noqa: E402


def validate_phase9_daily_artifacts(processed_dir: Path) -> dict[str, object]:
    """Verify existing Phase 9 daily, weekly, monthly, and window artifacts before Phase 11."""
    required = [
        processed_dir / "daily_business_series.csv",
        processed_dir / "weekly_business_series.csv",
        processed_dir / "monthly_business_series.csv",
        processed_dir / "anomaly_daily_clean_windows_w14.npz",
        processed_dir / "time_series_metadata.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 9 artifacts: {missing}.")

    daily_df = pd.read_csv(processed_dir / "daily_business_series.csv")
    daily_df["order_date"] = daily_df["order_date"].astype(str).str.slice(0, 10)
    daily_df = daily_df.sort_values("order_date").reset_index(drop=True)
    if len(daily_df) != 1458:
        raise ValueError(f"Expected 1,458 daily observations, got {len(daily_df)}.")

    npz = np.load(processed_dir / "anomaly_daily_clean_windows_w14.npz")
    if npz["windows"].shape != (1445, 14, 1):
        raise ValueError(
            f"Expected clean anomaly windows (1445, 14, 1), got {npz['windows'].shape}."
        )

    meta = json.loads((processed_dir / "time_series_metadata.json").read_text(encoding="utf-8"))
    return {"daily_df": daily_df, "phase9_metadata": meta}


def train_anomaly_detection_pipeline(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    val_seed: int = 101,
) -> dict[str, object]:
    """Train CNN candidates strictly on 2014-2015 and calibrate models/thresholds on 2016 val only."""
    proc_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
    out_models_dir = Path(models_dir) if models_dir else settings.anomaly_models_dir
    out_models_dir.mkdir(parents=True, exist_ok=True)

    verified = validate_phase9_daily_artifacts(proc_dir)
    daily_df: pd.DataFrame = verified["daily_df"]  # type: ignore[assignment]
    phase9_meta: dict[str, object] = verified["phase9_metadata"]  # type: ignore[assignment]

    split = split_daily_chronologically(
        daily_df, train_end=DEFAULT_DAILY_TRAIN_END, val_end=DEFAULT_DAILY_VAL_END
    )

    # Strictly exclude 2017 test split before synthetic validation injection & calibration
    clean_tv_df = daily_df[daily_df["order_date"] <= DEFAULT_DAILY_VAL_END].reset_index(drop=True)
    val_syn_df, val_syn_meta = inject_synthetic_anomalies(
        clean_tv_df,
        seed=val_seed,
        scenario_name="validation_synthetic",
        target_start_date="2016-01-01",
        target_end_date="2016-12-31",
    )
    val_syn_path = proc_dir / "anomaly_validation_synthetic.csv"
    val_syn_df.to_csv(val_syn_path, index=False)

    # Train & select winning CNN strictly on 2014-2015 training windows + 2016 validation
    cnn_model, preproc, best_res, all_results = select_best_cnn_candidate(
        clean_daily_df=daily_df,
        val_synthetic_df=val_syn_df,
        candidates=DEFAULT_CNN_CANDIDATES,
        train_end=DEFAULT_DAILY_TRAIN_END,
        val_end=DEFAULT_DAILY_VAL_END,
    )

    # Save .keras model and training-only scaler
    model_path = save_cnn_model(cnn_model, out_models_dir / "cnn_autoencoder.keras")
    scaler_path = out_models_dir / "anomaly_scaler.json"
    preproc.save(scaler_path)

    # Calibrate thresholds strictly on 2014-2015 train errors + 2016 synthetic validation labels
    train_windows, _, _ = build_causal_trailing_windows(
        split.train, preprocessor=preproc, target_dates=None, window_size=best_res.config.window_size
    )
    train_recon = cnn_model.predict(train_windows, verbose=0)
    train_ep_err, _ = compute_cnn_reconstruction_errors(train_windows, train_recon)
    cnn_unsup_thresholds = calibrate_unsupervised_thresholds(train_ep_err)

    val_dates = split.validation["order_date"].astype(str).tolist()
    X_val_syn, end_dates_val, _ = build_causal_trailing_windows(
        val_syn_df,
        preprocessor=preproc,
        target_dates=val_dates,
        window_size=best_res.config.window_size,
    )
    val_recon = cnn_model.predict(X_val_syn, verbose=0)
    val_ep_err, _ = compute_cnn_reconstruction_errors(X_val_syn, val_recon)
    val_label_map = dict(
        zip(
            val_syn_df["order_date"].astype(str).tolist(),
            val_syn_df["is_synthetic_injected"].astype(int).tolist(),
        )
    )
    y_val_cnn = [val_label_map[d] for d in end_dates_val]
    cnn_val_thr, cnn_val_f1 = select_validation_optimal_threshold(val_ep_err, y_val_cnn)
    cnn_val_metrics = compute_binary_classification_metrics(
        model_name="cnn_autoencoder",
        scenario_name="validation_synthetic",
        split_name="validation",
        y_true=y_val_cnn,
        scores=val_ep_err,
        threshold=cnn_val_thr,
    )

    # Calibrate statistical baselines strictly on 2016 validation + 2014-2015 DoW profile
    dow_profile = compute_dow_median_profile(split.train)
    baseline_cfgs = calibrate_baselines_on_validation(
        val_synthetic_df=val_syn_df,
        val_target_dates=val_dates,
        dow_profile=dow_profile,
    )

    val_metrics_for_selection: list[AnomalyEvaluationMetrics] = [cnn_val_metrics]
    for name, bcfg in baseline_cfgs.items():
        val_metrics_for_selection.append(
            AnomalyEvaluationMetrics(
                model_name=name,
                scenario_name="validation_synthetic",
                split_name="validation",
                tp=0,
                fp=0,
                tn=0,
                fn=0,
                precision=bcfg["val_precision"],
                recall=bcfg["val_recall"],
                f1=bcfg["val_f1"],
                fpr=0.0,
                roc_auc=bcfg["val_roc_auc"],
                pr_auc=bcfg["val_pr_auc"],
                n_evaluated=len(val_dates),
                n_positive=int(sum(y_val_cnn)),
                threshold_used=bcfg["threshold"],
            )
        )

    recommended_model, recommendation_rationale = select_recommended_anomaly_detector(
        val_metrics_for_selection
    )

    # Persist frozen thresholds before test evaluation
    thresholds_payload = {
        "calibration_policy": (
            "All window sizes and detection thresholds calibrated strictly on 2014-2015 training "
            "statistics and 2016 synthetic validation labels; frozen prior to 2017 test evaluation."
        ),
        "validation_seed": val_seed,
        "models": {
            "cnn_autoencoder": {
                "window_size": best_res.config.window_size,
                "transform": best_res.config.transform,
                "selected_strategy": "val_f1_optimal",
                "selected_threshold": round(cnn_val_thr, 6),
                "val_f1_at_selected": round(cnn_val_f1, 4),
                "comparison_strategies": {
                    **{k: round(v, 6) for k, v in cnn_unsup_thresholds.items()},
                    "val_f1_optimal": round(cnn_val_thr, 6),
                },
            },
            **{
                name: {
                    "window_size": bcfg["window_size"],
                    "selected_strategy": "val_f1_optimal",
                    "selected_threshold": round(bcfg["threshold"], 6),
                    "val_f1_at_selected": round(bcfg["val_f1"], 4),
                    "val_pr_auc": round(bcfg["val_pr_auc"], 4) if bcfg["val_pr_auc"] else None,
                }
                for name, bcfg in baseline_cfgs.items()
            },
        },
    }
    (out_models_dir / "anomaly_thresholds.json").write_text(
        json.dumps(thresholds_payload, indent=2), encoding="utf-8"
    )

    history_payload = {
        "selected_config_name": best_res.config.config_name,
        "candidates": [r.summary_dict() for r in all_results],
        "selected_history": best_res.history,
    }
    (out_models_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )

    runtime_info = get_tensorflow_runtime_info()
    metadata_payload = {
        "source_csv_hash": phase9_meta.get("source_csv_sha256"),
        "source_database_path": phase9_meta.get("source_database_path"),
        "date_ranges": {
            "train": list(split.train_range),
            "validation": list(split.validation_range),
            "test": list(split.test_range),
        },
        "partition_counts": {
            "train_days": len(split.train),
            "train_windows": len(train_windows),
            "validation_days": len(split.validation),
            "test_days": len(split.test),
        },
        "window_size": best_res.config.window_size,
        "scaling_methodology": preproc.to_metadata(),
        "dow_median_profile": dow_profile,
        "model_architecture": {
            "selected_config_name": best_res.config.config_name,
            "trainable_parameters": best_res.trainable_params,
            "layers": describe_cnn_architecture(cnn_model),
        },
        "hyperparameters": best_res.config.to_dict(),
        "threshold_selection_methodology": thresholds_payload["calibration_policy"],
        "synthetic_validation_config": val_syn_meta,
        "random_seeds": {"training_seed": best_res.config.seed, "validation_injection_seed": val_seed},
        "tensorflow_version": runtime_info["tensorflow_version"],
        "keras_version": runtime_info["keras_version"],
        "physical_devices": runtime_info["physical_devices"],
        "training_results": {
            "epochs_completed": best_res.epochs_completed,
            "best_epoch": best_res.best_epoch,
            "final_train_loss": round(best_res.final_train_loss, 6),
            "best_val_loss": round(best_res.best_val_loss, 6),
            "val_roc_auc": round(cnn_val_metrics.roc_auc, 4) if cnn_val_metrics.roc_auc else None,
            "val_pr_auc": round(cnn_val_metrics.pr_auc, 4) if cnn_val_metrics.pr_auc else None,
            "val_f1": round(cnn_val_metrics.f1, 4),
            "training_duration_seconds": round(best_res.duration_seconds, 3),
        },
        "total_experiment_duration_seconds": round(sum(r.duration_seconds for r in all_results), 3),
        "recommended_model": recommended_model,
        "recommendation_rationale": recommendation_rationale,
        "model_artifact_path": str(model_path),
        "known_limitations": [
            "Training history (2014-2015) is unlabelled and treated as a reference distribution; unknown historical anomalies may contaminate training weights.",
            "Superstore daily series contains 221 zero-transaction days (133 in 2014-2015 train) and strong weekday seasonality (Wednesday mean $423.35 vs Monday $2,062.20).",
            "Synthetic benchmark metrics reflect performance on artificial perturbations only, not verified ground-truth business accuracy.",
        ],
    }
    (out_models_dir / "model_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    return {
        "metadata": metadata_payload,
        "thresholds": thresholds_payload,
        "candidates": [r.summary_dict() for r in all_results],
    }


def main() -> None:
    """CLI entrypoint for Phase 11 CNN training & validation calibration."""
    out = train_anomaly_detection_pipeline()
    meta = out["metadata"]
    thrs = out["thresholds"]["models"]
    print("=== PHASE 11 TRAINING & VALIDATION CALIBRATION SUMMARY ===")
    print(f"Partitions       : train={meta['partition_counts']['train_days']}d ({meta['partition_counts']['train_windows']} win), val={meta['partition_counts']['validation_days']}d, test={meta['partition_counts']['test_days']}d")
    print(f"Selected CNN     : {meta['model_architecture']['selected_config_name']} (transform={meta['hyperparameters']['transform']}, params={meta['model_architecture']['trainable_parameters']}, best_epoch={meta['training_results']['best_epoch']}/{meta['training_results']['epochs_completed']}, time={meta['training_results']['training_duration_seconds']}s)")
    print("CNN Candidate Comparison (2016 Validation):")
    for c in out["candidates"]:
        print(
            f"  - {c['config_name']:20s} transform={c['transform']:5s} params={c['trainable_params']:4d} "
            f"val_loss={c['best_val_loss']:.5f} val_PR_AUC={c['val_pr_auc']} val_F1={c['val_best_f1']:.4f} time={c['duration_seconds']:.2f}s"
        )
    print("\nFrozen Validation Thresholds:")
    for m_name, m_cfg in thrs.items():
        print(f"  - {m_name:24s} win={m_cfg['window_size']:2d} thr={m_cfg['selected_threshold']:.5f} val_F1={m_cfg['val_f1_at_selected']:.4f}")
    print(f"\nRecommended Model: {meta['recommended_model']}")
    print(f"Selection Reason : {meta['recommendation_rationale']}")


if __name__ == "__main__":
    main()
