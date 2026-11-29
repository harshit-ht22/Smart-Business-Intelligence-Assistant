"""Automated unit and integration tests for Phase 11 Anomaly Detection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import settings
from scripts.verify_database import verify_database
from services.anomaly_detection import (
    AnomalyDetectionService,
    AnomalyEvaluationMetrics,
    AnomalySalesPreprocessor,
    CNNHyperparams,
    build_causal_trailing_windows,
    build_cnn_autoencoder,
    compute_binary_classification_metrics,
    compute_cnn_reconstruction_errors,
    compute_dow_median_profile,
    inject_synthetic_anomalies,
    load_cnn_model,
    save_cnn_model,
    score_cnn_causal_series,
    score_statistical_baseline,
    select_recommended_anomaly_detector,
    select_validation_optimal_threshold,
    split_daily_chronologically,
    train_single_cnn_experiment,
)


def _synthetic_daily_df(n_days: int = 90) -> pd.DataFrame:
    """Create deterministic seasonal daily series for fast isolated tests."""
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d").tolist()
    sales = [500.0 + 100.0 * (i % 7) for i in range(n_days)]
    return pd.DataFrame({"order_date": dates, "sales": sales})


def test_chronological_daily_splitting_boundaries() -> None:
    """Test 1: Real daily series splits chronologically into 728 / 366 / 364 days."""
    daily_df = pd.read_csv(settings.processed_data_dir / "daily_business_series.csv")
    split = split_daily_chronologically(daily_df)
    assert len(split.train) == 728
    assert len(split.validation) == 366
    assert len(split.test) == 364
    assert split.train_range[1] == "2015-12-31"
    assert split.validation_range == ("2016-01-01", "2016-12-31")
    assert split.test_range == ("2017-01-01", "2017-12-30")


def test_training_only_scaler_fitting_and_inverse() -> None:
    """Test 2: Preprocessor fits strictly on training rows and inverts cleanly to non-negative USD."""
    train = pd.DataFrame({"order_date": ["2015-01-01", "2015-01-02"], "sales": [0.0, 100.0]})
    test = pd.DataFrame({"order_date": ["2017-01-01"], "sales": [500.0]})
    for mode in ("raw", "log1p"):
        pre = AnomalySalesPreprocessor(transform=mode).fit(train)
        scaled_test = pre.transform_values(test["sales"])
        assert float(scaled_test[0]) > 1.0
        recovered = pre.inverse_transform_values(scaled_test)
        assert float(recovered[0]) == pytest.approx(500.0, abs=1e-3)


def test_no_overlapping_training_and_test_targets() -> None:
    """Test 3: Causal training windows strictly precede 2016 validation & 2017 test dates."""
    daily_df = pd.read_csv(settings.processed_data_dir / "daily_business_series.csv")
    split = split_daily_chronologically(daily_df)
    pre = AnomalySalesPreprocessor(transform="log1p").fit(split.train)
    _, train_end_dates, _ = build_causal_trailing_windows(split.train, pre, window_size=14)
    test_dates = set(split.test["order_date"].astype(str).tolist())
    val_dates = set(split.validation["order_date"].astype(str).tolist())
    assert not (set(train_end_dates) & val_dates)
    assert not (set(train_end_dates) & test_dates)
    assert max(train_end_dates) == "2015-12-31"


def test_rolling_zscore_correctness_excludes_target() -> None:
    """Test 4: Rolling Z-score uses strictly [t-W..t-1], never including y[t]."""
    dates = pd.date_range("2015-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    # Past 4 days = [10, 20, 30, 40] -> mean=25, std=sqrt(166.6667)=12.909944; target=50
    df = pd.DataFrame({"order_date": dates, "sales": [10.0, 20.0, 30.0, 40.0, 50.0, 10.0]})
    res = score_statistical_baseline(df, "rolling_zscore", window_size=4, target_dates=[dates[4]])
    expected_std = float(np.std([10.0, 20.0, 30.0, 40.0], ddof=1))
    expected_z = (50.0 - 25.0) / expected_std
    assert float(res["anomaly_score"].iloc[0]) == pytest.approx(expected_z, abs=1e-6)
    assert res["direction"].iloc[0] == "high_spike"


def test_robust_zscore_correctness() -> None:
    """Test 5: Robust rolling Z-score uses median and 1.4826 * MAD accurately."""
    dates = pd.date_range("2015-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    # Past 5 days = [10, 20, 30, 40, 50] -> median=30, MAD=10, scaled_MAD=14.826; target=60
    df = pd.DataFrame({"order_date": dates, "sales": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
    res = score_statistical_baseline(df, "robust_rolling_zscore", window_size=5, target_dates=[dates[5]])
    assert float(res["anomaly_score"].iloc[0]) == pytest.approx(30.0 / 14.826, abs=1e-5)


def test_seasonal_residual_zscore_runs_cleanly() -> None:
    """Test 6: Deseasonalized baseline removes day-of-week profile before scoring."""
    df = _synthetic_daily_df(40)
    dow_profile = compute_dow_median_profile(df.iloc[:21])
    res = score_statistical_baseline(
        df, "seasonal_residual_zscore", window_size=14, dow_profile=dow_profile
    )
    assert len(res) == 40 - 14
    assert float(res["anomaly_score"].max()) < 1e-6


def test_zero_variance_and_zero_mad_handling() -> None:
    """Test 7: Constant reference windows produce finite scores with zero NaN/inf."""
    dates = pd.date_range("2015-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    df = pd.DataFrame({"order_date": dates, "sales": [0.0, 0.0, 0.0, 0.0, 0.0, 500.0]})
    for model_name in ("rolling_zscore", "robust_rolling_zscore"):
        res = score_statistical_baseline(df, model_name, window_size=4)
        assert not res["anomaly_score"].isna().any()
        assert np.isfinite(res["anomaly_score"]).all()
        assert float(res["anomaly_score"].iloc[0]) == pytest.approx(0.0)
        assert float(res["anomaly_score"].iloc[1]) > 0.0


def test_synthetic_anomaly_reproducibility() -> None:
    """Test 8: Same seed reproduces identical synthetic anomalies and event definitions."""
    df = _synthetic_daily_df(160)
    a, meta_a = inject_synthetic_anomalies(df, seed=123, scenario_name="s1", target_start_date="2015-02-01")
    b, meta_b = inject_synthetic_anomalies(df, seed=123, scenario_name="s1", target_start_date="2015-02-01")
    assert a.equals(b)
    assert meta_a == meta_b


def test_synthetic_labels_preserve_originals_and_exclude_unchanged() -> None:
    """Test 9 & 10: Base DataFrame stays untouched and every label==1 day changed meaningfully."""
    df = _synthetic_daily_df(180)
    orig_copy = df.copy()
    syn, _ = inject_synthetic_anomalies(df, seed=456, scenario_name="s2", target_start_date="2015-02-01")
    assert df.equals(orig_copy)
    assert (syn["sales"] >= 0.0).all()
    changed = syn[syn["is_synthetic_injected"] == 1]
    assert not changed.empty
    assert (changed["sales"] != changed["original_sales"]).all()


def test_independent_validation_and_test_injection_seeds() -> None:
    """Test 11: Different seeds generate distinct anomaly positions cleanly."""
    df = _synthetic_daily_df(180)
    s_val, meta_val = inject_synthetic_anomalies(df, seed=101, scenario_name="val", target_start_date="2015-02-01")
    s_test, meta_test = inject_synthetic_anomalies(df, seed=202, scenario_name="test", target_start_date="2015-02-01")
    val_dates = set(s_val[s_val["is_synthetic_injected"] == 1]["order_date"])
    test_dates = set(s_test[s_test["is_synthetic_injected"] == 1]["order_date"])
    assert val_dates != test_dates
    assert meta_val["seed"] != meta_test["seed"]


def test_cnn_input_output_exact_shapes() -> None:
    """Test 12: 1D-CNN Autoencoder reconstructs exact (batch, 14, 1) temporal dimensions."""
    model = build_cnn_autoencoder(window_size=14, filters_1=8, filters_2=1)
    assert model.input_shape == (None, 14, 1)
    assert model.output_shape == (None, 14, 1)
    x = np.zeros((3, 14, 1), dtype=np.float32)
    out = model.predict(x, verbose=0)
    assert out.shape == (3, 14, 1)


def test_small_synthetic_cnn_training_fast() -> None:
    """Test 13: Small synthetic 1D-CNN training completes cleanly with EarlyStopping."""
    x_train = np.random.default_rng(7).normal(0.5, 0.1, size=(24, 14, 1)).astype(np.float32)
    x_val = np.random.default_rng(8).normal(0.5, 0.1, size=(12, 14, 1)).astype(np.float32)
    x_syn = x_val.copy()
    x_syn[0, -1, 0] = 3.0
    y_syn = np.array([1] + [0] * 11, dtype=int)

    cfg = CNNHyperparams(config_name="fast_test", window_size=14, filters_1=8, filters_2=1, max_epochs=3, patience=2)
    model, res = train_single_cnn_experiment(
        X_train=x_train, X_val_clean=x_val, config=cfg, X_val_synthetic=x_syn, y_val_synthetic=y_syn
    )
    assert 1 <= res.epochs_completed <= 3
    assert res.val_roc_auc is not None and res.val_roc_auc >= 0.5
    assert model.output_shape == (None, 14, 1)


def test_cnn_model_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Test 14: Native `.keras` save/load produces bit-consistent reconstructions."""
    model = build_cnn_autoencoder(window_size=14, filters_1=8, filters_2=1)
    x = np.ones((2, 14, 1), dtype=np.float32) * 0.25
    before = model.predict(x, verbose=0)

    out_path = tmp_path / "cnn_test.keras"
    save_cnn_model(model, out_path)
    loaded = load_cnn_model(out_path)
    after = loaded.predict(x, verbose=0)
    assert np.allclose(before, after, atol=1e-6)
    with pytest.raises(ValueError, match="must end with '.keras'"):
        save_cnn_model(model, tmp_path / "bad.h5")


def test_reconstruction_error_calculation() -> None:
    """Test 15: Endpoint squared error focuses on day t while window MSE averages full 14 steps."""
    win = np.zeros((1, 14, 1), dtype=np.float32)
    win[0, -1, 0] = 2.0
    recon = np.zeros((1, 14, 1), dtype=np.float32)
    ep_err, w_mse = compute_cnn_reconstruction_errors(win, recon)
    assert float(ep_err[0]) == pytest.approx(4.0)
    assert float(w_mse[0]) == pytest.approx(4.0 / 14.0)


def test_threshold_calibration_on_synthetic_validation() -> None:
    """Test 16: Validation F1 calibration locates clean threshold separator."""
    thr, best_f1 = select_validation_optimal_threshold([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert best_f1 == pytest.approx(1.0)
    assert 0.2 < thr <= 0.8


def test_no_test_based_threshold_or_model_tuning() -> None:
    """Test 17: Detector selector rejects test-split metrics to prevent test leakage."""
    test_only = [
        AnomalyEvaluationMetrics("m1", "t", "test", 5, 1, 10, 0, 0.8, 1.0, 0.9, 0.1, 0.9, 0.9, 16, 5, 0.5)
    ]
    with pytest.raises(ValueError, match="validation split only"):
        select_recommended_anomaly_detector(test_only)


def test_precision_recall_f1_confusion_matrix_correctness() -> None:
    """Test 18, 19, 20: TP/FP/TN/FN, Precision, Recall, and F1 match exact analytical formulas."""
    m = compute_binary_classification_metrics(
        "m", "sc", "test", y_true=[1, 1, 0, 0], scores=[0.9, 0.2, 0.8, 0.1], threshold=0.5
    )
    assert (m.tp, m.fp, m.tn, m.fn) == (1, 1, 1, 1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.fpr == pytest.approx(0.5)


def test_single_class_metrics_zero_denominator_safety() -> None:
    """Test 21: Single-class evaluation returns None ROC/PR-AUC without dividing by zero."""
    m_single = compute_binary_classification_metrics("m", "sc", "test", [0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert m_single.roc_auc is None and m_single.pr_auc is None and m_single.recall == 0.0


def test_no_future_data_leakage_during_causal_scoring() -> None:
    """Test 22: Mutating sales AFTER date d leaves baseline & CNN score AT date d unchanged."""
    df_a = _synthetic_daily_df(40)
    df_b = df_a.copy()
    target_dt = str(df_a["order_date"].iloc[25])
    df_b.loc[26:, "sales"] = 999999.0

    b_a = score_statistical_baseline(df_a, "rolling_zscore", window_size=14, target_dates=[target_dt])
    b_b = score_statistical_baseline(df_b, "rolling_zscore", window_size=14, target_dates=[target_dt])
    assert float(b_a["anomaly_score"].iloc[0]) == pytest.approx(float(b_b["anomaly_score"].iloc[0]))

    pre = AnomalySalesPreprocessor(transform="log1p").fit(df_a.iloc[:20])
    model = build_cnn_autoencoder(window_size=14, filters_1=8, filters_2=1)
    w_a, d_a, r_a = build_causal_trailing_windows(df_a, pre, target_dates=[target_dt], window_size=14)
    w_b, d_b, r_b = build_causal_trailing_windows(df_b, pre, target_dates=[target_dt], window_size=14)
    sc_a = score_cnn_causal_series(model, pre, w_a, d_a, r_a, threshold=0.1)
    sc_b = score_cnn_causal_series(model, pre, w_b, d_b, r_b, threshold=0.1)
    assert float(sc_a["anomaly_score"].iloc[0]) == pytest.approx(float(sc_b["anomaly_score"].iloc[0]))


def test_consistent_evaluation_dates_on_saved_test_predictions() -> None:
    """Test 23: Saved synthetic test predictions span exact 2017-01-01..2017-12-30 (364 rows)."""
    svc = AnomalyDetectionService()
    test_preds = svc.get_test_predictions_dataframe()
    assert len(test_preds) == 364
    assert test_preds["order_date"].iloc[0] == "2017-01-01"
    assert test_preds["order_date"].iloc[-1] == "2017-12-30"


def test_historical_anomaly_result_structure() -> None:
    """Test 24: Historical candidate details carry required Phase 13 fields & safety flags."""
    svc = AnomalyDetectionService()
    details = svc.get_anomaly_details(top_n=3)
    assert len(details) > 0
    required_keys = {
        "order_date",
        "actual_sales",
        "anomaly_score",
        "threshold",
        "is_anomaly",
        "direction",
        "severity",
        "model_name",
        "is_potential_historical_anomaly",
    }
    assert required_keys.issubset(details[0].keys())
    assert details[0]["is_potential_historical_anomaly"] is True


def test_insufficient_history_and_missing_model_handling(tmp_path: Path) -> None:
    """Test 25: Short series, invalid date ranges, and missing CNN `.keras` fail gracefully."""
    short_df = _synthetic_daily_df(5)
    with pytest.raises(ValueError, match="Insufficient history"):
        score_statistical_baseline(short_df, "rolling_zscore", window_size=14)

    missing_svc = AnomalyDetectionService(models_dir=tmp_path, processed_dir=tmp_path)
    assert "cnn_autoencoder" not in missing_svc.get_available_models()
    with pytest.raises(FileNotFoundError, match="Saved CNN autoencoder artifact not found"):
        missing_svc.load_cnn_artifacts()

    svc = AnomalyDetectionService()
    with pytest.raises(ValueError, match="cannot be after"):
        svc.detect_anomalies(start_date="2017-05-01", end_date="2017-01-01")


def test_offline_date_filtering_preserves_historical_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 26: Date-filtered scoring matches full scoring without Gemini API key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = AnomalyDetectionService()
    full_2017 = svc.detect_anomalies(model_name="seasonal_residual_zscore")
    full_slice = full_2017[full_2017["order_date"] == "2017-01-02"]["anomaly_score"].iloc[0]
    filtered = svc.detect_anomalies(
        model_name="seasonal_residual_zscore", start_date="2017-01-01", end_date="2017-01-10"
    )
    filtered_val = filtered[filtered["order_date"] == "2017-01-02"]["anomaly_score"].iloc[0]
    assert float(full_slice) == pytest.approx(float(filtered_val), abs=1e-6)


def test_database_and_forecasting_artifacts_preserved() -> None:
    """Test 26: Phase 10 LSTM and Superstore SQLite database remain completely untouched."""
    assert (settings.forecasting_models_dir / "lstm_sales.keras").is_file()
    report = verify_database()
    assert report.passed is True and report.table_counts["order_items"] == 9994


def test_event_level_detection_and_delay_calculation() -> None:
    """Test 27: Event-level evaluator computes event hit rate and detection delay accurately."""
    from services.anomaly_detection import evaluate_event_level_detection

    events = [
        {"event_id": "e1", "anomaly_type": "upward_shift", "magnitude_tier": "strong", "start_date": "2017-01-10", "end_date": "2017-01-12"},
        {"event_id": "e2", "anomaly_type": "negative_drop", "magnitude_tier": "moderate", "start_date": "2017-02-01", "end_date": "2017-02-01"},
    ]
    dates = ["2017-01-10", "2017-01-11", "2017-01-12", "2017-02-01"]
    flags = [False, True, True, False]
    out = evaluate_event_level_detection(events, dates, flags)
    assert out["detected_events"] == 1
    assert out["event_recall"] == pytest.approx(0.5)
    assert out["mean_detection_delay_days"] == pytest.approx(1.0)


def test_saved_metadata_and_charts_exist() -> None:
    """Test 28: Phase 11 artifacts, metadata fields, and 6 charts exist cleanly."""
    meta = json.loads((settings.anomaly_models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["partition_counts"] == {"train_days": 728, "train_windows": 715, "validation_days": 366, "test_days": 364}
    assert "recommended_model" in meta
    charts = [
        "anomaly_daily_historical_candidates.png",
        "anomaly_synthetic_examples.png",
        "cnn_original_vs_reconstructed_windows.png",
        "cnn_training_loss.png",
        "anomaly_scores_and_thresholds.png",
        "anomaly_evaluation_comparison_cm_pr.png",
    ]
    for name in charts:
        assert (settings.processed_data_dir / "charts" / name).is_file(), name
