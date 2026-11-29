"""Fair two-protocol evaluation, comparison export, future forecast, and charts (Phase 10)."""

import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from services.forecasting import (  # noqa: E402
    BASELINE_MODEL_NAMES,
    DEFAULT_TEST_ORIGINS,
    DEFAULT_VALIDATION_ORIGINS,
    ForecastingService,
    build_comparison_table,
    generate_forecasting_charts,
    run_fixed_origin_recursive_evaluation,
    run_rolling_one_step_evaluation,
    select_recommended_model,
)


def evaluate_forecasting_pipeline(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, object]:
    """Run rolling 1-step & fixed-origin recursive 3M evaluation and write artifacts/charts."""
    proc_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
    out_models_dir = Path(models_dir) if models_dir else settings.forecasting_models_dir

    service = ForecastingService(models_dir=out_models_dir, processed_dir=proc_dir)
    monthly_df = service.get_historical_sales()
    lstm_model, scaler, lookback, metadata = service.load_lstm_artifacts()
    ses_alpha = float(metadata.get("ses_alpha", 0.3))

    val_periods = (
        monthly_df[(monthly_df["year_month"] >= "2016-01") & (monthly_df["year_month"] <= "2016-12")][
            "year_month"
        ]
        .astype(str)
        .tolist()
    )
    test_periods = (
        monthly_df[monthly_df["year_month"] >= "2017-01"]["year_month"].astype(str).tolist()
    )
    all_models = (*BASELINE_MODEL_NAMES, "lstm")

    # 1. Primary Evaluation: Rolling-origin one-step-ahead (12 val + 12 test predictions)
    val_roll_df, val_roll_metrics = run_rolling_one_step_evaluation(
        monthly_df=monthly_df,
        target_periods=val_periods,
        split_name="validation",
        model_names=all_models,
        ses_alpha=ses_alpha,
        lstm_model=lstm_model,
        scaler=scaler,
        lstm_lookback=lookback,
    )
    test_roll_df, test_roll_metrics = run_rolling_one_step_evaluation(
        monthly_df=monthly_df,
        target_periods=test_periods,
        split_name="test",
        model_names=all_models,
        ses_alpha=ses_alpha,
        lstm_model=lstm_model,
        scaler=scaler,
        lstm_lookback=lookback,
    )
    rolling_comp_df = build_comparison_table(
        val_roll_metrics, test_roll_metrics, protocol="rolling_one_step"
    )

    # 2. Secondary Evaluation: Fixed-origin recursive 3-month forecasting (4 quarterly origins -> 12 targets)
    val_rec_df, val_rec_metrics = run_fixed_origin_recursive_evaluation(
        monthly_df=monthly_df,
        origins=DEFAULT_VALIDATION_ORIGINS,
        horizon=3,
        split_name="validation",
        model_names=all_models,
        ses_alpha=ses_alpha,
        lstm_model=lstm_model,
        scaler=scaler,
        lstm_lookback=lookback,
    )
    test_rec_df, test_rec_metrics = run_fixed_origin_recursive_evaluation(
        monthly_df=monthly_df,
        origins=DEFAULT_TEST_ORIGINS,
        horizon=3,
        split_name="test",
        model_names=all_models,
        ses_alpha=ses_alpha,
        lstm_model=lstm_model,
        scaler=scaler,
        lstm_lookback=lookback,
    )
    recursive_comp_df = build_comparison_table(
        val_rec_metrics, test_rec_metrics, protocol="fixed_recursive_3m"
    )

    # Select recommended model STRICTLY from 2016 validation MAE (never inspect test metrics for selection)
    recommended_model, rationale = select_recommended_model(rolling_comp_df)

    # Save prediction CSVs
    val_roll_path = proc_dir / "forecasting_validation_predictions.csv"
    test_roll_path = proc_dir / "forecasting_test_predictions.csv"
    val_roll_df.to_csv(val_roll_path, index=False)
    test_roll_df.to_csv(test_roll_path, index=False)

    # Persist evaluation metrics JSON
    metrics_payload = {
        "selection_rule": "Lowest 2016 validation MAE under rolling_one_step protocol (test split excluded from selection).",
        "recommended_model": recommended_model,
        "recommendation_rationale": rationale,
        "rolling_one_step_comparison": rolling_comp_df.to_dict(orient="records"),
        "fixed_recursive_3m_comparison": recursive_comp_df.to_dict(orient="records"),
        "protocols": {
            "rolling_one_step": {
                "validation_targets": val_periods,
                "test_targets": test_periods,
                "n_predictions_per_split": len(test_periods),
            },
            "fixed_recursive_3m": {
                "validation_origins": list(DEFAULT_VALIDATION_ORIGINS),
                "test_origins": list(DEFAULT_TEST_ORIGINS),
                "horizon_months": 3,
                "n_predictions_per_split": len(test_rec_df),
            },
        },
        "test_recursive_3m_first_quarter_origins": list(DEFAULT_TEST_ORIGINS),
    }
    metrics_path = out_models_dir / "forecasting_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Update model metadata with honest evaluation results & recommendation
    metadata["recommended_model"] = recommended_model
    metadata["recommendation_rationale"] = rationale
    metadata["evaluation_methodology"] = metrics_payload["protocols"]
    metadata["actual_evaluation_metrics"] = {
        "rolling_one_step_test": {k: v.to_dict() for k, v in test_roll_metrics.items()},
        "fixed_recursive_3m_test": {k: v.to_dict() for k, v in test_rec_metrics.items()},
    }
    service.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Generate future projections (1M, 3M, 6M) for recommended model & LSTM
    rec_1m = service.forecast_next_month(model_name=recommended_model)
    rec_3m = service.forecast_next_three_months(model_name=recommended_model)
    rec_6m = service.forecast_horizon(horizon=6, model_name=recommended_model)
    lstm_3m = service.forecast_next_three_months(model_name="lstm")
    lstm_6m = service.forecast_horizon(horizon=6, model_name="lstm")

    future_records = []
    for tag, series in (
        ("recommended_1m", rec_1m),
        ("recommended_3m", rec_3m),
        ("recommended_6m", rec_6m),
        ("lstm_3m", lstm_3m),
        ("lstm_6m", lstm_6m),
    ):
        for row in series.to_records():
            row["forecast_group"] = tag
            future_records.append(row)

    future_df = pd.DataFrame(future_records)
    future_csv_path = proc_dir / "future_sales_forecast.csv"
    future_df.to_csv(future_csv_path, index=False)

    # Generate visualizations
    history_df = service.get_training_history_dataframe()
    rec_3m_df = pd.DataFrame(rec_3m.to_records())
    chart_paths = generate_forecasting_charts(
        monthly_df=monthly_df,
        test_preds_df=test_roll_df,
        comparison_df=rolling_comp_df,
        history_df=history_df,
        future_3m_df=rec_3m_df,
        output_dir=proc_dir / "charts",
        recommended_model=recommended_model,
    )

    return {
        "recommended_model": recommended_model,
        "rationale": rationale,
        "rolling_comparison": rolling_comp_df,
        "recursive_comparison": recursive_comp_df,
        "test_predictions": test_roll_df,
        "rec_1m": rec_1m,
        "rec_3m": rec_3m,
        "lstm_3m": lstm_3m,
        "charts": [str(p) for p in chart_paths],
        "val_rec_count": len(val_rec_df),
    }


def main() -> None:
    """CLI entrypoint for Phase 10 fair evaluation & artifact export."""
    res = evaluate_forecasting_pipeline()
    print("=== PRIMARY EVALUATION: ROLLING ONE-STEP (TEST 2017-01..2017-12) ===")
    print(res["rolling_comparison"].to_string(index=False))
    print("\n=== SECONDARY EVALUATION: FIXED-ORIGIN RECURSIVE 3M (2017 QUARTERS) ===")
    print(res["recursive_comparison"].to_string(index=False))
    print(f"\nRecommended Model : {res['recommended_model']}")
    print(f"Selection Reason  : {res['rationale']}")
    print("\n=== HYPOTHETICAL FUTURE PROJECTIONS (BEYOND 2017-12) ===")
    print("Recommended 1M:", res["rec_1m"].to_records())
    print("Recommended 3M:", res["rec_3m"].to_records())
    print("LSTM 3M       :", res["lstm_3m"].to_records())
    print("Charts saved  :", res["charts"])


if __name__ == "__main__":
    main()
