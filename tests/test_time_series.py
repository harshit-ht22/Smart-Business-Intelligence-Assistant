"""Automated unit and integration tests for Phase 9 Time-Series Preparation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from database import DatabaseService
from scripts.prepare_time_series import prepare_all_time_series_artifacts
from scripts.verify_database import verify_database
from services.forecasting import (
    TimeSeriesScaler,
    assert_no_partition_overlap,
    build_complete_daily_index,
    build_weekly_series_from_daily,
    compute_exploratory_statistics,
    engineer_monthly_features,
    extract_daily_series,
    extract_monthly_category_series,
    extract_monthly_region_series,
    extract_monthly_series,
    generate_sliding_windows,
    generate_split_sequences,
    prepare_anomaly_windows,
    split_monthly_chronologically,
    validate_time_series_integrity,
)


@pytest.fixture(scope="module")
def db() -> DatabaseService:
    """Shared read-only DatabaseService."""
    return DatabaseService()


@pytest.fixture(scope="module")
def extracted(db: DatabaseService) -> dict[str, pd.DataFrame]:
    """Extract historical daily, weekly, monthly, category, and region series once."""
    raw_daily = extract_daily_series(db)
    daily = build_complete_daily_index(raw_daily)
    weekly = build_weekly_series_from_daily(daily)
    monthly = extract_monthly_series(db)
    monthly_cat = extract_monthly_category_series(db)
    monthly_reg = extract_monthly_region_series(db)
    return {
        "raw_daily": raw_daily,
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "monthly_cat": monthly_cat,
        "monthly_reg": monthly_reg,
    }


def test_monthly_observation_count_and_date_range(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 1 & 2: Monthly series has exactly 48 chronological observations (2014-01..2017-12)."""
    m = extracted["monthly"]
    assert len(m) == 48
    assert m["year_month"].iloc[0] == "2014-01"
    assert m["year_month"].iloc[-1] == "2017-12"
    assert m["period_start"].is_monotonic_increasing


def test_daily_extraction_not_truncated_by_sql_max_rows(
    db: DatabaseService,
    extracted: dict[str, pd.DataFrame],
) -> None:
    """Test 3: Daily extraction preserves all 1,237 transaction days (> SQL_MAX_ROWS=1000)."""
    raw_daily = extracted["raw_daily"]
    assert len(raw_daily) == 1237
    # Also verify recursive bisection works even with a tiny max_rows=100 database service
    tiny_db = DatabaseService(max_rows=100)
    tiny_raw = extract_daily_series(tiny_db)
    assert len(tiny_raw) == 1237


def test_financial_totals_reconcile_across_all_frequencies(
    extracted: dict[str, pd.DataFrame],
) -> None:
    """Test 4: Daily, weekly, monthly, category, and region totals match $2,297,200.86 & $286,397.02."""
    for name in ("daily", "weekly", "monthly", "monthly_cat", "monthly_reg"):
        df = extracted[name]
        assert df["sales"].sum() == pytest.approx(2297200.86, abs=0.05), name
        assert df["profit"].sum() == pytest.approx(286397.02, abs=0.05), name


def test_daily_and_weekly_calendar_completeness_and_partial_boundaries(
    extracted: dict[str, pd.DataFrame],
) -> None:
    """Test 5 & 6: Daily calendar has 1,458 days with zero gaps; weekly flags partial boundary weeks."""
    daily = extracted["daily"]
    assert len(daily) == 1458
    assert int(daily["has_transactions"].sum()) == 1237
    assert int((~daily["has_transactions"]).sum()) == 221

    weekly = extracted["weekly"]
    assert bool(weekly["is_partial_period"].iloc[0]) is True
    assert bool(weekly["is_partial_period"].iloc[-1]) is True
    assert int(weekly["is_partial_period"].sum()) == 2


def test_quality_validator_passes_on_clean_series(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 7: Integrity checks pass on daily, weekly, and monthly series."""
    assert validate_time_series_integrity(
        extracted["daily"], "order_date", ["sales", "profit"], expected_freq="D"
    ).is_valid
    assert validate_time_series_integrity(
        extracted["weekly"], "week_end_date", ["sales", "profit"], expected_freq="W-SUN"
    ).is_valid
    assert validate_time_series_integrity(
        extracted["monthly"], "period_start", ["sales", "profit"], expected_freq="MS"
    ).is_valid


def test_quality_validator_detects_duplicates() -> None:
    """Verify duplicate timestamps are flagged."""
    dup_df = pd.DataFrame({"dt": ["2020-01-01", "2020-01-01"], "sales": [10.0, 20.0]})
    assert not validate_time_series_integrity(dup_df, "dt", ["sales"]).is_valid


def test_quality_validator_detects_missing_periods() -> None:
    """Verify missing calendar dates are detected as gaps."""
    gap_df = pd.DataFrame({"dt": ["2020-01-01", "2020-01-03"], "sales": [10.0, 20.0]})
    rep_gap = validate_time_series_integrity(gap_df, "dt", ["sales"], expected_freq="D")
    assert not rep_gap.is_valid
    assert rep_gap.gap_count == 1


def test_quality_validator_detects_nan_and_inf() -> None:
    """Verify NaN and infinite values are counted and rejected."""
    bad_val_df = pd.DataFrame(
        {"dt": ["2020-01-01", "2020-01-02", "2020-01-03"], "sales": [10.0, np.nan, np.inf]}
    )
    rep_bad = validate_time_series_integrity(bad_val_df, "dt", ["sales"])
    assert not rep_bad.is_valid
    assert rep_bad.missing_values == 1
    assert rep_bad.infinite_values == 1


def test_quality_validator_detects_chronological_disorder() -> None:
    """Verify out-of-order timestamps fail chronological validation."""
    unsorted_df = pd.DataFrame({"dt": ["2020-01-02", "2020-01-01"], "sales": [10.0, 20.0]})
    assert not validate_time_series_integrity(unsorted_df, "dt", ["sales"]).is_valid


def test_exploratory_statistics_outputs_real_metrics(extracted: dict[str, pd.DataFrame]) -> None:
    """Verify EDA computes seasonality, volatility, and autocorrelations for 48 months."""
    stats = compute_exploratory_statistics(
        extracted["monthly"], extracted["daily"], extracted["weekly"]
    )
    assert stats["counts"]["monthly_observations"] == 48
    assert stats["monthly_sales_summary"]["total"] == pytest.approx(2297200.86, abs=0.05)
    assert stats["monthly_profit_summary"]["total"] == pytest.approx(286397.02, abs=0.05)
    assert set(stats["quarterly_avg_sales"].keys()) == {"Q1", "Q2", "Q3", "Q4"}
    assert "lag_12" in stats["sales_autocorrelation"]


def test_unfitted_scaler_raises_runtime_error() -> None:
    """Verify transforming or inverse-transforming before fit() raises RuntimeError."""
    scaler = TimeSeriesScaler(feature_cols=["sales"], target_col="sales")
    dummy = pd.DataFrame({"sales": [100.0]})
    with pytest.raises(RuntimeError):
        scaler.transform(dummy)
    with pytest.raises(RuntimeError):
        scaler.inverse_transform_target(np.array([0.5]))


def test_multivariate_features_exclude_contemporaneous_profit_quantity(
    extracted: dict[str, pd.DataFrame],
) -> None:
    """Verify multivariate lag features at t=0 are NaN and do not leak contemporaneous profit[t]."""
    feat_df = engineer_monthly_features(extracted["monthly"], include_multivariate=True)
    assert pd.isna(feat_df.loc[0, "lag_1_profit"])
    assert pd.isna(feat_df.loc[0, "lag_1_order_count"])
    assert pd.isna(feat_df.loc[0, "lag_1_quantity"])
    assert float(feat_df.loc[1, "lag_1_profit"]) == pytest.approx(float(feat_df.loc[0, "profit"]), abs=0.01)


def test_scaler_rejects_nan_training_data() -> None:
    """Verify TimeSeriesScaler refuses to fit on NaN training rows."""
    bad_train = pd.DataFrame({"year_month": ["2014-01", "2014-02"], "sales": [100.0, np.nan]})
    scaler = TimeSeriesScaler(feature_cols=["sales"], target_col="sales")
    with pytest.raises(ValueError, match="NaN"):
        scaler.fit(bad_train)


def test_genuine_historical_spikes_and_losses_preserved(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 12: Genuine high-sales months and negative-profit months are not clipped or removed."""
    m = extracted["monthly"]
    assert float(m["sales"].max()) > 100000.0
    assert float(m["profit"].min()) < 0.0


def test_lag_and_rolling_features_are_strictly_causal(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 13 & 14: Lag and shifted rolling features use only t-1 and earlier (no future leakage)."""
    feat_df = engineer_monthly_features(extracted["monthly"], include_multivariate=True)
    # Row 0 has no prior history -> lags and rolling_mean_3m must be NaN
    assert pd.isna(feat_df.loc[0, "lag_1_sales"])
    assert pd.isna(feat_df.loc[0, "rolling_mean_3m"])
    # Row 3 rolling_mean_3m must equal mean of rows 0, 1, 2 (strictly excluding row 3!)
    expected_r3 = round(float(feat_df.loc[0:2, "sales"].mean()), 2)
    assert float(feat_df.loc[3, "rolling_mean_3m"]) == pytest.approx(expected_r3, abs=0.01)
    assert float(feat_df.loc[12, "lag_12_sales"]) == pytest.approx(float(feat_df.loc[0, "sales"]), abs=0.01)

    # Leakage test: modifying a future sales value (row 10) must NOT alter features at rows 0..9
    modified = extracted["monthly"].copy()
    modified.loc[10, "sales"] = 9999999.0
    mod_feat = engineer_monthly_features(modified, include_multivariate=True)
    pd.testing.assert_frame_equal(feat_df.iloc[:10], mod_feat.iloc[:10])


def test_cyclical_and_calendar_features(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 15: Month, quarter, and sin/cos encodings match target month."""
    feat_df = engineer_monthly_features(extracted["monthly"])
    assert int(feat_df.loc[0, "month_num"]) == 1
    assert int(feat_df.loc[0, "quarter_num"]) == 1
    assert float(feat_df.loc[0, "month_sin"]) == pytest.approx(0.5, abs=1e-4)
    assert float(feat_df.loc[2, "month_sin"]) == pytest.approx(1.0, abs=1e-4)


def test_chronological_split_sizes_and_no_overlap(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 16 & 17: Split produces 24 train / 12 validation / 12 test with zero overlap."""
    split = split_monthly_chronologically(extracted["monthly"])
    assert len(split.train) == 24
    assert len(split.validation) == 12
    assert len(split.test) == 12
    assert split.train_range == ("2014-01", "2015-12")
    assert split.validation_range == ("2016-01", "2016-12")
    assert split.test_range == ("2017-01", "2017-12")
    assert_no_partition_overlap(split.train, split.validation, split.test)


def test_split_overlap_detector_catches_invalid_partitions(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 18: Overlap or out-of-order partitions raise ValueError."""
    split = split_monthly_chronologically(extracted["monthly"])
    with pytest.raises(ValueError):
        assert_no_partition_overlap(split.validation, split.train, split.test)


def test_scaler_fits_only_on_training_data_and_inverts_accurately(
    extracted: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Test 19 & 20: MinMaxScaler fits on training data only (val/test can exceed 1.0) and inverts."""
    split = split_monthly_chronologically(extracted["monthly"])
    scaler = TimeSeriesScaler(feature_cols=["sales"], target_col="sales")
    scaler.fit(split.train)

    assert scaler.train_sample_count == 24
    assert float(scaler.scaler.data_max_[0]) == pytest.approx(float(split.train["sales"].max()), abs=0.01)
    assert float(scaler.scaler.data_max_[0]) < float(split.test["sales"].max())

    scaled_train = scaler.transform(split.train)
    assert float(scaled_train["sales"].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(scaled_train["sales"].max()) == pytest.approx(1.0, abs=1e-6)

    scaled_test = scaler.transform(split.test)
    # 2017-11 peak exceeds 2014-2015 train max -> scaled value > 1.0 proves no test leakage into scaler!
    assert float(scaled_test["sales"].max()) > 1.0

    recovered = scaler.inverse_transform_target(scaled_test["sales"].to_numpy())
    assert np.allclose(recovered, split.test["sales"].to_numpy(), atol=0.01)

    scaler_file = tmp_path / "scaler.json"
    scaler.save(scaler_file)
    reloaded = TimeSeriesScaler.load(scaler_file)
    assert np.allclose(
        reloaded.inverse_transform_target(scaled_test["sales"].to_numpy()),
        split.test["sales"].to_numpy(),
        atol=0.01,
    )


def test_sequence_shapes_target_alignment_and_lookbacks(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 21, 22, 23: Sliding windows produce (samples, lookback, features) with exact alignment."""
    split = split_monthly_chronologically(extracted["monthly"])
    scaler = TimeSeriesScaler(feature_cols=["sales"], target_col="sales").fit(split.train)
    scaled_full = scaler.transform(extracted["monthly"])

    for lb, expected_train_count in ((3, 21), (6, 18), (12, 12)):
        bundles = generate_split_sequences(
            full_scaled_df=scaled_full,
            train_end="2015-12",
            val_end="2016-12",
            feature_cols=["sales"],
            target_col="sales",
            lookback=lb,
        )
        assert bundles["train"].X.shape == (expected_train_count, lb, 1)
        assert bundles["train"].y.shape == (expected_train_count, 1)
        assert bundles["validation"].X.shape == (12, lb, 1)
        assert bundles["test"].X.shape == (12, lb, 1)
        assert bundles["validation"].target_timestamps[0] == "2016-01"
        assert bundles["test"].target_timestamps[0] == "2017-01"
        assert bundles["test"].target_timestamps[-1] == "2017-12"

        # Verify first test window equals the last `lb` months of 2016 (strictly before 2017-01)
        expected_window = scaled_full.iloc[36 - lb : 36]["sales"].to_numpy(dtype=np.float32).reshape(lb, 1)
        assert np.allclose(bundles["test"].X[0], expected_window)


def test_insufficient_history_raises_value_error() -> None:
    """Test 24: Sequence generator rejects lookback >= series length."""
    tiny = pd.DataFrame({"year_month": ["2014-01", "2014-02"], "sales": [10.0, 20.0]})
    with pytest.raises(ValueError, match="Insufficient history"):
        generate_sliding_windows(tiny, ["sales"], "sales", lookback=3)


def test_anomaly_clean_window_preparation(extracted: dict[str, pd.DataFrame]) -> None:
    """Test 25: Clean daily anomaly windows have expected 3D shape without injected labels."""
    windows, end_dates = prepare_anomaly_windows(
        extracted["daily"], feature_cols=["sales"], window_size=14, timestamp_col="order_date"
    )
    assert windows.shape == (1458 - 14 + 1, 14, 1)
    assert end_dates[0] == "2014-01-16"
    assert end_dates[-1] == "2017-12-30"


def test_exploratory_statistics_and_reproducibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 26, 27, 28: Pipeline runs without Gemini, writes all artifacts, is reproducible, and keeps DB intact."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    meta_a = prepare_all_time_series_artifacts(output_dir=dir_a)
    meta_b = prepare_all_time_series_artifacts(output_dir=dir_b)

    expected_files = [
        "daily_business_series.csv",
        "weekly_business_series.csv",
        "monthly_business_series.csv",
        "monthly_category_series.csv",
        "monthly_region_series.csv",
        "forecasting_train.csv",
        "forecasting_validation.csv",
        "forecasting_test.csv",
        "forecasting_univariate_scaler.json",
        "lstm_univariate_sequences_lb6.npz",
        "anomaly_daily_clean_windows_w14.npz",
        "time_series_metadata.json",
        "charts/monthly_sales_profit_splits.png",
        "charts/yearly_and_seasonal_sales.png",
    ]
    for rel in expected_files:
        assert (dir_a / rel).is_file(), f"Missing artifact: {rel}"

    # Reproducibility check on processed monthly CSV & metadata totals
    assert (dir_a / "monthly_business_series.csv").read_text(encoding="utf-8") == (
        dir_b / "monthly_business_series.csv"
    ).read_text(encoding="utf-8")
    assert meta_a["reconciled_totals"] == meta_b["reconciled_totals"]

    report = verify_database()
    assert report.passed, f"Database integrity failed: {report.failures}"
