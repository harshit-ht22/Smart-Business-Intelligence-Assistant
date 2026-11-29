"""End-to-end demonstration of Phase 10 Forecasting Engine (offline, Gemini-free)."""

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

from services.forecasting import ForecastingService  # noqa: E402


def main() -> None:
    """Print complete Phase 10 forecasting demonstration output."""
    service = ForecastingService()
    hist = service.get_historical_sales()
    meta = service.get_model_metadata()
    comp_roll = service.get_comparison_dataframe("rolling_one_step")
    comp_rec = service.get_comparison_dataframe("fixed_recursive_3m")
    test_preds = service.get_test_predictions_dataframe()
    rec_model, rationale = service.get_recommended_model()

    print("1. HISTORICAL SALES SUMMARY")
    print(
        f"   Months={len(hist)} ({hist['year_month'].iloc[0]}..{hist['year_month'].iloc[-1]}), "
        f"Total=${hist['sales'].sum():,.2f}, Monthly Mean=${hist['sales'].mean():,.2f}"
    )

    print("\n2. TRAINED LSTM ARCHITECTURE")
    arch = meta.get("model_architecture", {})
    print(
        f"   Config={arch.get('selected_config_name')}, "
        f"Lookback={meta.get('selected_lookback')}, "
        f"Trainable Params={arch.get('trainable_parameters')}"
    )
    for layer in arch.get("layers", []):
        print(f"   - {layer['name']} ({layer['type']}): out={layer['output_shape']}, params={layer['param_count']}")

    print("\n3 & 5. BASELINE COMPARISON & MAE/RMSE/sMAPE (ROLLING 1-STEP 2017)")
    print(comp_roll.to_string(index=False))

    print("\n   SECONDARY FIXED-ORIGIN RECURSIVE 3M COMPARISON (2017)")
    print(comp_rec.to_string(index=False))

    print("\n4. ACTUAL 2017 TEST PREDICTIONS (SAMPLE COLUMNS)")
    cols = [c for c in ["year_month", "actual_sales", f"pred_{rec_model}", "pred_lstm"] if c in test_preds.columns]
    print(test_preds[cols].to_string(index=False))

    print("\n6. RECOMMENDED MODEL & SELECTION RATIONALE")
    print(f"   Winner: {rec_model}")
    print(f"   Reason: {rationale}")

    print("\n7. NEXT-MONTH HYPOTHETICAL FORECAST (2018-01)")
    f1 = service.forecast_next_month()
    print(f"   Model={f1.model_name}, Prediction={f1.forecast_periods[0]} -> ${f1.predicted_sales[0]:,.2f}")
    print(f"   Note: {f1.warning_message}")

    print("\n8. NEXT-THREE-MONTH HYPOTHETICAL FORECAST (2018-01..2018-03)")
    f3 = service.forecast_next_three_months()
    for p, v in zip(f3.forecast_periods, f3.predicted_sales):
        print(f"   {p} ({f3.model_name}): ${v:,.2f}")

    print("\n9. LSTM ARTIFACT LOADING CHECK")
    _, _, loaded_lb, _ = service.load_lstm_artifacts()
    f3_lstm = service.forecast_next_three_months(model_name="lstm")
    print(f"   Loaded .keras LSTM (lookback={loaded_lb}), 3M predictions={list(zip(f3_lstm.forecast_periods, f3_lstm.predicted_sales))}")

    print("\n10. GRACEFUL MISSING-MODEL HANDLING CHECK")
    with tempfile.TemporaryDirectory() as tmp_empty:
        missing_svc = ForecastingService(models_dir=Path(tmp_empty), processed_dir=Path(tmp_empty))
        print(f"   Available models when artifacts missing: {missing_svc.get_available_models()}")
        try:
            missing_svc.load_lstm_artifacts()
        except FileNotFoundError as exc:
            print(f"   Missing LSTM error handled cleanly: {exc}")


if __name__ == "__main__":
    main()
