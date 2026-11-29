"""Automated unit and integration tests for Phase 10 Forecasting Engine."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import settings
from scripts.verify_database import verify_database
from services.forecasting import (
    EvaluationMetrics,
    ForecastSeries,
    ForecastingService,
    LSTMHyperparams,
    TimeSeriesScaler,
    build_comparison_table,
    build_lstm_model,
    compute_mae,
    compute_mape,
    compute_next_year_months,
    compute_rmse,
    compute_smape,
    count_trainable_parameters,
    generate_future_forecast,
    generate_sliding_windows,
    load_lstm_model,
    predict_baseline_one_step,
    predict_baseline_recursive,
    run_fixed_origin_recursive_evaluation,
    run_rolling_one_step_evaluation,
    save_lstm_model,
    select_best_ses_alpha,
    select_recommended_model,
    train_single_lstm_experiment,
)


def _synthetic_monthly_df(n_months: int = 36) -> pd.DataFrame:
    """Create a deterministic seasonal + linear synthetic monthly series for fast isolated tests."""
    periods = [str(pd.Period("2014-01", freq="M") + i) for i in range(n_months)]
    values = [
        100.0 + 5.0 * i + (50.0 if (i % 12) in (10, 11) else 0.0)
        for i in range(n_months)
    ]
    return pd.DataFrame({"year_month": periods, "sales": values})


def test_naive_baseline_correctness() -> None:
    """Test 1: Naive predicts exact previous month's observed sales."""
    history = [100.0, 250.0, 310.5]
    assert predict_baseline_one_step(history, "naive") == pytest.approx(310.5)


def test_seasonal_naive_correctness_and_short_history_guard() -> None:
    """Test 2: Seasonal naive predicts value from 12 months earlier and rejects <12 months."""
    history = [float(i * 10) for i in range(1, 15)]
    assert predict_baseline_one_step(history, "seasonal_naive") == pytest.approx(30.0)
    with pytest.raises(ValueError, match="at least 12"):
        predict_baseline_one_step([10.0] * 11, "seasonal_naive")


def test_moving_average_3_and_6_correctness() -> None:
    """Test 3: Moving averages average strictly the trailing 3 or 6 observations."""
    history = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 90.0]
    assert predict_baseline_one_step(history, "moving_average_3") == pytest.approx((50.0 + 60.0 + 90.0) / 3.0)
    assert predict_baseline_one_step(history, "moving_average_6") == pytest.approx((20 + 30 + 40 + 50 + 60 + 90) / 6.0)


def test_simple_exponential_smoothing_and_validation_tuning() -> None:
    """Test 4: SES recursion and validation-only alpha selection match manual math."""
    pred = predict_baseline_one_step([100.0, 200.0], "simple_exponential_smoothing", ses_alpha=0.5)
    assert pred == pytest.approx(150.0)
    best_alpha, best_mae = select_best_ses_alpha([10.0] * 12 + [10.0, 10.0, 10.0], val_start_index=12)
    assert 0.1 <= best_alpha <= 0.9
    assert best_mae == pytest.approx(0.0)


def test_linear_regression_baseline_correctness() -> None:
    """Test 5: Exact linear series produces exact linear next-step extrapolation."""
    history = [100.0, 120.0, 140.0, 160.0]
    assert predict_baseline_one_step(history, "linear_regression") == pytest.approx(180.0, abs=1e-4)


def test_forecast_timestamp_alignment() -> None:
    """Test 6: Year transitions after YYYY-12 roll over cleanly to YYYY+1-01."""
    assert compute_next_year_months("2017-12", horizon=3) == ["2018-01", "2018-02", "2018-03"]
    assert compute_next_year_months("2017-11", horizon=2) == ["2017-12", "2018-01"]


def test_lstm_input_output_shapes_and_compact_param_count() -> None:
    """Test 7: Compact LSTM(8) accepts (batch, lookback, 1) -> (batch, 1) with 329 params."""
    model = build_lstm_model(lookback=6, units=8, dropout_rate=0.0, learning_rate=0.001)
    assert model.input_shape == (None, 6, 1)
    assert model.output_shape == (None, 1)
    assert count_trainable_parameters(model) == 329
    out = model.predict(np.zeros((2, 6, 1), dtype=np.float32), verbose=0)
    assert out.shape == (2, 1)


def test_small_synthetic_lstm_training_fast() -> None:
    """Test 8: Synthetic LSTM training completes cleanly with EarlyStopping & USD val MAE."""
    df = _synthetic_monthly_df(30)
    scaler = TimeSeriesScaler(["sales"], "sales").fit(df.iloc[:18])
    scaled = scaler.transform(df)
    train_b = generate_sliding_windows(scaled.iloc[:18], ["sales"], "sales", lookback=3)
    val_b = generate_sliding_windows(scaled.iloc[15:], ["sales"], "sales", lookback=3)

    cfg = LSTMHyperparams(config_name="synth_test", lookback=3, units=8, max_epochs=4, patience=2, batch_size=4)
    model, res = train_single_lstm_experiment(
        train_b.X, train_b.y, val_b.X, val_b.y, scaler=scaler, config=cfg
    )
    assert res.trainable_params == 329
    assert 1 <= res.epochs_completed <= 4
    assert 1 <= res.best_epoch <= res.epochs_completed
    assert res.val_mae_usd >= 0.0
    assert res.duration_seconds >= 0.0
    assert len(res.history["loss"]) == res.epochs_completed
    assert model.input_shape == (None, 3, 1)


def test_lstm_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Test 9: Native `.keras` model save/load reproduces exact numerical predictions."""
    model = build_lstm_model(lookback=3, units=8)
    x = np.ones((2, 3, 1), dtype=np.float32) * 0.5
    pred_before = model.predict(x, verbose=0)

    out_path = tmp_path / "lstm_test.keras"
    save_lstm_model(model, out_path)
    reloaded = load_lstm_model(out_path)
    pred_after = reloaded.predict(x, verbose=0)
    assert np.allclose(pred_before, pred_after, atol=1e-6)

    with pytest.raises(ValueError, match="must end with '.keras'"):
        save_lstm_model(model, tmp_path / "bad.pkl")


def test_training_only_scaler_ignores_test_max() -> None:
    """Test 10: Scaler ignores test maximum when fitted strictly on training partition."""
    train = pd.DataFrame({"year_month": ["2014-01", "2014-02"], "sales": [100.0, 200.0]})
    test = pd.DataFrame({"year_month": ["2017-01"], "sales": [400.0]})
    scaler = TimeSeriesScaler(["sales"], "sales").fit(train)
    scaled_test = scaler.transform(test)
    assert float(scaled_test["sales"].iloc[0]) == pytest.approx(3.0)


def test_scaler_inverse_transform_accuracy() -> None:
    """Test 11: Scaler inverse transformation converts scaled targets accurately back to USD."""
    train = pd.DataFrame({"year_month": ["2014-01", "2014-02"], "sales": [100.0, 200.0]})
    test = pd.DataFrame({"year_month": ["2017-01"], "sales": [400.0]})
    scaler = TimeSeriesScaler(["sales"], "sales").fit(train)
    scaled_test = scaler.transform(test)
    inverted = scaler.inverse_transform_target(scaled_test["sales"].to_numpy())
    assert float(inverted[0]) == pytest.approx(400.0)


def test_mae_correctness() -> None:
    """Test 12: MAE matches exact analytical absolute error mean."""
    assert compute_mae([100.0, 200.0], [110.0, 180.0]) == pytest.approx(15.0)


def test_rmse_correctness() -> None:
    """Test 13: RMSE matches exact analytical root-mean-square error."""
    assert compute_rmse([100.0, 200.0], [110.0, 180.0]) == pytest.approx(np.sqrt((100.0 + 400.0) / 2.0))


def test_smape_correctness() -> None:
    """Test 14: sMAPE matches exact analytical formula."""
    expected_smape = 100.0 * ((10.0 / 105.0) + (20.0 / 190.0)) / 2.0
    assert compute_smape([100.0, 200.0], [110.0, 180.0]) == pytest.approx(expected_smape)


def test_zero_denominator_handling_in_metrics() -> None:
    """Test 15: sMAPE handles 0 vs 0 cleanly without NaN and MAPE returns None on zero actuals."""
    assert compute_smape([0.0, 100.0], [0.0, 100.0]) == pytest.approx(0.0)
    assert compute_mape([0.0, 100.0], [10.0, 110.0]) is None


def test_chronological_evaluation_and_no_future_data_leakage() -> None:
    """Test 16 & 17: Mutating future observations (>= target) does not alter rolling prediction."""
    df_a = _synthetic_monthly_df(30)
    df_b = df_a.copy()
    # Corrupt target & all future months from index 20 onward
    df_b.loc[20:, "sales"] = 999999.0

    target = [str(df_a.loc[20, "year_month"])]
    preds_a, _ = run_rolling_one_step_evaluation(
        df_a, target_periods=target, split_name="test", model_names=("naive", "seasonal_naive", "moving_average_3")
    )
    preds_b, _ = run_rolling_one_step_evaluation(
        df_b, target_periods=target, split_name="test", model_names=("naive", "seasonal_naive", "moving_average_3")
    )
    for col in ("pred_naive", "pred_seasonal_naive", "pred_moving_average_3"):
        assert float(preds_a[col].iloc[0]) == pytest.approx(float(preds_b[col].iloc[0]))


def test_recursive_forecast_ignores_future_actuals() -> None:
    """Test 18 & 19: Fixed-origin recursive rollout never reads future actual observations."""
    df_a = _synthetic_monthly_df(30)
    df_b = df_a.copy()
    origin_idx = 20
    origin_period = str(df_a.loc[origin_idx, "year_month"])
    df_b.loc[origin_idx + 1 :, "sales"] = 888888.0

    out_a, _ = run_fixed_origin_recursive_evaluation(
        df_a, origins=[origin_period], horizon=3, model_names=("naive", "seasonal_naive", "moving_average_3")
    )
    out_b, _ = run_fixed_origin_recursive_evaluation(
        df_b, origins=[origin_period], horizon=3, model_names=("naive", "seasonal_naive", "moving_average_3")
    )
    for col in ("pred_naive", "pred_seasonal_naive", "pred_moving_average_3"):
        assert np.allclose(out_a[col].to_numpy(), out_b[col].to_numpy())

    # Naive recursive must repeat origin sales identically across all 3 future steps
    origin_val = float(df_a.loc[origin_idx, "sales"])
    assert np.allclose(out_a["pred_naive"].to_numpy(), [origin_val, origin_val, origin_val], atol=0.02)

    direct = predict_baseline_recursive([10.0, 20.0, 30.0], horizon=2, model_name="naive")
    assert direct == [30.0, 30.0]


def test_no_test_data_based_model_selection() -> None:
    """Test 20: Recommendation chooses lowest validation MAE even if test MAE is worse."""
    val_m = {
        "model_a": EvaluationMetrics("model_a", "rolling_one_step", "validation", 100.0, 120.0, 10.0, 10.0, 12),
        "model_b": EvaluationMetrics("model_b", "rolling_one_step", "validation", 200.0, 220.0, 20.0, 20.0, 12),
    }
    test_m = {
        "model_a": EvaluationMetrics("model_a", "rolling_one_step", "test", 500.0, 520.0, 40.0, 40.0, 12),
        "model_b": EvaluationMetrics("model_b", "rolling_one_step", "test", 50.0, 60.0, 5.0, 5.0, 12),
    }
    comp = build_comparison_table(val_m, test_m)
    winner, _ = select_recommended_model(comp)
    assert winner == "model_a"
    with pytest.raises(ValueError, match="validation_mae"):
        select_recommended_model(comp, selection_metric="test_mae")


def test_consistent_evaluation_dates_across_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 21 & 27: Evaluation aligns target timestamps uniformly without Gemini API calls."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    df = _synthetic_monthly_df(30)
    targets = [str(p) for p in df["year_month"].iloc[24:28]]
    scaler = TimeSeriesScaler(["sales"], "sales").fit(df.iloc[:18])
    model = build_lstm_model(lookback=3, units=8)

    preds_df, metrics = run_rolling_one_step_evaluation(
        monthly_df=df,
        target_periods=targets,
        split_name="test",
        model_names=("naive", "seasonal_naive", "lstm"),
        lstm_model=model,
        scaler=scaler,
        lstm_lookback=3,
    )
    assert preds_df["year_month"].tolist() == targets
    assert metrics["naive"].n_predictions == metrics["seasonal_naive"].n_predictions == metrics["lstm"].n_predictions == 4


def test_missing_model_artifact_handling(tmp_path: Path) -> None:
    """Test 22: Missing `.keras` raises clear FileNotFoundError while baselines remain listed."""
    svc = ForecastingService(models_dir=tmp_path, processed_dir=tmp_path)
    assert "seasonal_naive" in svc.get_available_models()
    assert "lstm" not in svc.get_available_models()
    with pytest.raises(FileNotFoundError, match="Trained LSTM artifact not found"):
        svc.load_lstm_artifacts()


def test_invalid_forecast_horizon_handling() -> None:
    """Test 23: Invalid or unsupported horizons raise ValueError explicitly."""
    df = _synthetic_monthly_df(24)
    for bad_h in (0, -2, True, 25):
        with pytest.raises(ValueError):
            generate_future_forecast(df, model_name="seasonal_naive", horizon=bad_h)  # type: ignore[arg-type]


def test_forecast_result_structure_and_hypothetical_warning() -> None:
    """Test 24: Future forecast marks hypothetical projection flag and adds 6M warning."""
    df = _synthetic_monthly_df(24)
    f6 = generate_future_forecast(df, model_name="seasonal_naive", horizon=6)
    assert isinstance(f6, ForecastSeries)
    assert f6.horizon == 6
    assert len(f6.forecast_periods) == 6
    assert len(f6.predicted_sales) == 6
    assert f6.is_hypothetical_projection is True
    assert f6.warning_message is not None and "High recursive uncertainty" in f6.warning_message


def test_saved_artifacts_and_metadata_integrity() -> None:
    """Test 25: Generated production Phase 10 metadata, metrics, predictions, and charts are valid."""
    meta_path = settings.forecasting_models_dir / "model_metadata.json"
    metrics_path = settings.forecasting_models_dir / "forecasting_metrics.json"
    assert meta_path.is_file() and metrics_path.is_file()
    assert (settings.forecasting_models_dir / "lstm_sales.keras").is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert meta["date_ranges"]["train"] == ["2014-01", "2015-12"]
    assert meta["date_ranges"]["validation"] == ["2016-01", "2016-12"]
    assert meta["date_ranges"]["test"] == ["2017-01", "2017-12"]
    assert meta["scaler_identification"]["train_sample_count"] == 24
    assert "recommended_model" in meta
    assert len(metrics["rolling_one_step_comparison"]) == 7
    assert (settings.processed_data_dir / "charts" / "lstm_training_loss.png").is_file()
    assert (settings.processed_data_dir / "charts" / "test_actual_vs_predicted_and_baselines.png").is_file()
    assert (settings.processed_data_dir / "charts" / "forecasting_model_comparison_mae_rmse.png").is_file()


def test_forecasting_service_offline_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 26: ForecastingService returns valid historical, evaluation, and future DataFrames offline."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = ForecastingService()
    f1 = svc.forecast_next_month()
    f3 = svc.forecast_next_three_months()
    assert f1.forecast_periods == ["2018-01"]
    assert f3.forecast_periods == ["2018-01", "2018-02", "2018-03"]
    assert not svc.get_comparison_dataframe("rolling_one_step").empty
    assert not svc.get_test_predictions_dataframe().empty
    assert not svc.get_training_history_dataframe().empty


def test_database_integrity_preserved_after_forecasting() -> None:
    """Test 26: Original Superstore SQLite database and CSV parity remain intact."""
    report = verify_database()
    assert report.passed is True
    assert report.table_counts["order_items"] == 9994
