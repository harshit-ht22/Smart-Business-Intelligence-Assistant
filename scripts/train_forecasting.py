"""Reproducible Phase 10 LSTM training & validation-only hyperparameter selection."""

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
from services.forecasting import (  # noqa: E402
    DEFAULT_LSTM_CANDIDATES,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    TimeSeriesScaler,
    describe_lstm_architecture,
    get_tensorflow_runtime_info,
    save_lstm_model,
    select_best_lstm_candidate,
    select_best_ses_alpha,
)


def validate_phase9_artifacts(processed_dir: Path) -> dict[str, object]:
    """Verify all required Phase 9 artifacts exist and match expected shapes & dates."""
    required = [
        processed_dir / "monthly_business_series.csv",
        processed_dir / "forecasting_train.csv",
        processed_dir / "forecasting_validation.csv",
        processed_dir / "forecasting_test.csv",
        processed_dir / "forecasting_univariate_scaler.json",
        processed_dir / "lstm_univariate_sequences_lb6.npz",
        processed_dir / "time_series_metadata.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Phase 9 artifact(s): {missing}. Run prepare_time_series.py first."
        )

    monthly_df = pd.read_csv(processed_dir / "monthly_business_series.csv")
    train_df = pd.read_csv(processed_dir / "forecasting_train.csv")
    val_df = pd.read_csv(processed_dir / "forecasting_validation.csv")
    test_df = pd.read_csv(processed_dir / "forecasting_test.csv")
    scaler = TimeSeriesScaler.load(processed_dir / "forecasting_univariate_scaler.json")
    meta = json.loads((processed_dir / "time_series_metadata.json").read_text(encoding="utf-8"))
    npz = np.load(processed_dir / "lstm_univariate_sequences_lb6.npz")

    if len(monthly_df) != 48:
        raise ValueError(f"Expected 48 monthly rows, got {len(monthly_df)}.")
    if len(train_df) != 24 or len(val_df) != 12 or len(test_df) != 12:
        raise ValueError(
            f"Unexpected split counts: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}."
        )
    if scaler.train_sample_count != 24 or scaler.train_period_range != ("2014-01", "2015-12"):
        raise ValueError(
            f"Scaler was not fitted strictly on 24 training months: {scaler.to_metadata()}"
        )
    if (
        npz["X_train"].shape != (18, 6, 1)
        or npz["X_validation"].shape != (12, 6, 1)
        or npz["X_test"].shape != (12, 6, 1)
    ):
        raise ValueError("Phase 9 lb6 NPZ sequence shapes do not match expected values.")

    return {
        "monthly_df": monthly_df.sort_values("year_month").reset_index(drop=True),
        "scaler": scaler,
        "phase9_metadata": meta,
    }


def train_forecasting_pipeline(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, object]:
    """Train baselines (SES validation alpha) & LSTM candidates strictly without test access."""
    proc_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
    out_models_dir = Path(models_dir) if models_dir else settings.forecasting_models_dir
    out_models_dir.mkdir(parents=True, exist_ok=True)

    verified = validate_phase9_artifacts(proc_dir)
    monthly_df: pd.DataFrame = verified["monthly_df"]  # type: ignore[assignment]
    scaler: TimeSeriesScaler = verified["scaler"]  # type: ignore[assignment]
    phase9_meta: dict[str, object] = verified["phase9_metadata"]  # type: ignore[assignment]

    # Tune SES alpha strictly on 2016 validation (drop test split first)
    train_val_df = monthly_df[monthly_df["year_month"] <= DEFAULT_VAL_END].reset_index(drop=True)
    val_start_idx = int((train_val_df["year_month"] <= DEFAULT_TRAIN_END).sum())
    best_ses_alpha, ses_val_mae = select_best_ses_alpha(
        train_val_df["sales"].to_numpy(dtype=float),
        val_start_index=val_start_idx,
    )

    # Train & select compact LSTM candidate strictly on train + 2016 validation
    best_model, best_res, all_results = select_best_lstm_candidate(
        monthly_df=monthly_df,
        scaler=scaler,
        candidates=DEFAULT_LSTM_CANDIDATES,
        train_end=DEFAULT_TRAIN_END,
        val_end=DEFAULT_VAL_END,
        target_col="sales",
    )

    model_path = save_lstm_model(best_model, out_models_dir / "lstm_sales.keras")
    runtime_info = get_tensorflow_runtime_info()

    history_payload = {
        "selected_config_name": best_res.config.config_name,
        "candidates": [r.summary_dict() for r in all_results],
        "selected_history": best_res.history,
    }
    history_path = out_models_dir / "training_history.json"
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "source_csv_hash": phase9_meta.get("source_csv_sha256"),
        "source_database_path": phase9_meta.get("source_database_path"),
        "date_ranges": {
            "train": ["2014-01", "2015-12"],
            "validation": ["2016-01", "2016-12"],
            "test": ["2017-01", "2017-12"],
        },
        "selected_lookback": best_res.config.lookback,
        "feature_configuration": {
            "mode": "univariate",
            "feature_cols": ["sales"],
            "target_col": "sales",
        },
        "scaler_identification": scaler.to_metadata(),
        "ses_alpha": best_ses_alpha,
        "ses_validation_mae": round(ses_val_mae, 2),
        "model_architecture": {
            "selected_config_name": best_res.config.config_name,
            "trainable_parameters": best_res.trainable_params,
            "layers": describe_lstm_architecture(best_model),
        },
        "hyperparameters": best_res.config.to_dict(),
        "random_seed": best_res.config.seed,
        "tensorflow_version": runtime_info["tensorflow_version"],
        "keras_version": runtime_info["keras_version"],
        "physical_devices": runtime_info["physical_devices"],
        "training_results": {
            "epochs_completed": best_res.epochs_completed,
            "best_epoch": best_res.best_epoch,
            "final_train_loss": round(best_res.final_train_loss, 6),
            "best_val_loss": round(best_res.best_val_loss, 6),
            "val_mae_usd": round(best_res.val_mae_usd, 2),
            "val_rmse_usd": round(best_res.val_rmse_usd, 2),
            "val_smape": round(best_res.val_smape, 2),
            "training_duration_seconds": round(best_res.duration_seconds, 3),
        },
        "total_experiment_duration_seconds": round(
            sum(r.duration_seconds for r in all_results), 3
        ),
        "model_artifact_path": str(model_path),
        "known_limitations": [
            "Only 48 total monthly observations exist (24 train / 12 validation / 12 test).",
            "Strong annual Q4 seasonality (lag-12 r=0.8469) favors seasonal baselines on small samples.",
            "Future forecasts beyond 2017-12 are hypothetical historical projections without calibrated intervals.",
        ],
    }
    metadata_path = out_models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "metadata": metadata_payload,
        "candidates": [r.summary_dict() for r in all_results],
    }


def main() -> None:
    """CLI entrypoint for Phase 10 LSTM training."""
    output = train_forecasting_pipeline()
    meta = output["metadata"]
    print("=== PHASE 10 TRAINING SUMMARY (VALIDATION-ONLY SELECTION) ===")
    print(f"TensorFlow/Keras : {meta['tensorflow_version']} / {meta['keras_version']}")
    print(f"Devices          : {meta['physical_devices']}")
    print(f"SES Tuned Alpha  : {meta['ses_alpha']} (2016 Val MAE=${meta['ses_validation_mae']:,.2f})")
    print("LSTM Candidate Results (Selected by lowest 2016 Val MAE):")
    for row in output["candidates"]:
        print(
            f"  - {row['config_name']:18s} params={row['trainable_params']:4d} "
            f"epochs={row['epochs_completed']:3d} (best={row['best_epoch']:2d}) "
            f"val_loss={row['best_val_loss']:.5f} val_MAE=${row['val_mae_usd']:,.2f} "
            f"time={row['duration_seconds']:.2f}s"
        )
    tr = meta["training_results"]
    print(
        f"Selected LSTM    : {meta['model_architecture']['selected_config_name']} "
        f"(lookback={meta['selected_lookback']}, params={meta['model_architecture']['trainable_parameters']}, "
        f"best_epoch={tr['best_epoch']}, val_MAE=${tr['val_mae_usd']:,.2f})"
    )


if __name__ == "__main__":
    main()
