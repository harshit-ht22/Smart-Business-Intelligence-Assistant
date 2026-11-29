"""Reproducible, leakage-free time-series preparation pipeline (Phase 9)."""

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from database import DatabaseService  # noqa: E402
from services.forecasting import (  # noqa: E402
    CAUSAL_FEATURE_DESCRIPTIONS,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    TimeSeriesScaler,
    build_complete_daily_index,
    build_weekly_series_from_daily,
    compute_exploratory_statistics,
    engineer_monthly_features,
    extract_daily_series,
    extract_monthly_category_series,
    extract_monthly_region_series,
    extract_monthly_series,
    generate_historical_charts,
    generate_split_sequences,
    prepare_anomaly_windows,
    split_monthly_chronologically,
    validate_time_series_integrity,
)

DEFAULT_LOOKBACKS = (3, 6, 12)
RECOMMENDED_LOOKBACK = 6


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def prepare_all_time_series_artifacts(
    db: DatabaseService | None = None,
    output_dir: Path | None = None,
    raw_csv_path: Path | None = None,
    lookbacks: tuple[int, ...] = DEFAULT_LOOKBACKS,
    anomaly_window_size: int = 14,
) -> dict[str, Any]:
    """Run full Phase 9 extraction, validation, feature prep, splitting, scaling, and saving."""
    db_service = db or DatabaseService()
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_csv_path or (settings.raw_data_dir / "Sample - Superstore.csv")

    # 1. Extract historical datasets (read-only SQLite, batched daily query avoids SQL_MAX_ROWS)
    raw_daily_df = extract_daily_series(db_service)
    daily_df = build_complete_daily_index(raw_daily_df)
    weekly_df = build_weekly_series_from_daily(daily_df)
    monthly_df = extract_monthly_series(db_service)
    monthly_cat_df = extract_monthly_category_series(db_service)
    monthly_reg_df = extract_monthly_region_series(db_service)

    # 2. Validate time-series integrity and financial reconciliation
    daily_report = validate_time_series_integrity(
        daily_df, "order_date", ["sales", "profit", "order_count", "quantity"], expected_freq="D"
    )
    weekly_report = validate_time_series_integrity(
        weekly_df, "week_end_date", ["sales", "profit", "order_count", "quantity"], expected_freq="W-SUN"
    )
    monthly_report = validate_time_series_integrity(
        monthly_df, "period_start", ["sales", "profit", "order_count", "quantity"], expected_freq="MS"
    )

    for name, report in (
        ("daily", daily_report),
        ("weekly", weekly_report),
        ("monthly", monthly_report),
    ):
        if not report.is_valid:
            raise ValueError(f"{name} series failed integrity validation: {report.issues}")

    db_totals = db_service.execute_query(
        "SELECT ROUND(SUM(sales), 2), ROUND(SUM(profit), 2) FROM order_items"
    ).rows[0]
    expected_sales, expected_profit = float(db_totals[0]), float(db_totals[1])

    for label, frame in (
        ("daily", daily_df),
        ("weekly", weekly_df),
        ("monthly", monthly_df),
        ("monthly_category", monthly_cat_df),
        ("monthly_region", monthly_reg_df),
    ):
        s_sum = round(float(frame["sales"].sum()), 2)
        p_sum = round(float(frame["profit"].sum()), 2)
        if abs(s_sum - expected_sales) > 0.05 or abs(p_sum - expected_profit) > 0.05:
            raise ValueError(
                f"{label} financial reconciliation failed: "
                f"sales={s_sum} vs {expected_sales}, profit={p_sum} vs {expected_profit}"
            )

    # 3. Exploratory analysis & causal feature engineering
    eda_stats = compute_exploratory_statistics(monthly_df, daily_df, weekly_df)
    monthly_features_df = engineer_monthly_features(monthly_df, include_multivariate=True)

    # 4. Chronological split (24 train / 12 validation / 12 test)
    split = split_monthly_chronologically(
        monthly_features_df,
        train_end=DEFAULT_TRAIN_END,
        val_end=DEFAULT_VAL_END,
        period_col="year_month",
    )

    # 5. Fit scaler ONLY on training data for primary univariate LSTM series ("sales")
    univariate_scaler = TimeSeriesScaler(feature_cols=["sales"], target_col="sales")
    univariate_scaler.fit(split.train, period_col="year_month")
    full_scaled_univariate = univariate_scaler.transform(monthly_features_df)

    # 6. Generate sliding-window sequences across candidate lookbacks
    sequence_summary: dict[str, Any] = {}
    sequence_arrays: dict[str, np.ndarray] = {}
    for lb in lookbacks:
        bundles = generate_split_sequences(
            full_scaled_df=full_scaled_univariate,
            train_end=DEFAULT_TRAIN_END,
            val_end=DEFAULT_VAL_END,
            feature_cols=["sales"],
            target_col="sales",
            lookback=lb,
            timestamp_col="year_month",
        )
        sequence_summary[f"lookback_{lb}"] = {
            part: {
                "samples": int(bundle.X.shape[0]),
                "X_shape": list(bundle.X.shape),
                "y_shape": list(bundle.y.shape),
                "target_range": [bundle.target_timestamps[0], bundle.target_timestamps[-1]]
                if bundle.target_timestamps
                else [],
            }
            for part, bundle in bundles.items()
        }
        if lb == RECOMMENDED_LOOKBACK:
            for part, bundle in bundles.items():
                sequence_arrays[f"X_{part}"] = bundle.X
                sequence_arrays[f"y_{part}"] = bundle.y
                sequence_arrays[f"ts_{part}"] = np.array(bundle.target_timestamps)

    # 7. Prepare clean unlabelled daily windows for Phase 11 anomaly detection (no synthetic injection yet)
    anom_windows, anom_timestamps = prepare_anomaly_windows(
        daily_df,
        feature_cols=["sales"],
        window_size=anomaly_window_size,
        timestamp_col="order_date",
    )

    # 8. Persist CSVs, scaler JSON, sequence NPZ, charts, and metadata JSON
    daily_out = daily_df.copy()
    daily_out["order_date"] = daily_out["order_date"].dt.strftime("%Y-%m-%d")
    daily_out.to_csv(out_dir / "daily_business_series.csv", index=False)

    weekly_out = weekly_df.copy()
    for col in ("week_start_date", "week_end_date", "effective_start_date", "effective_end_date"):
        weekly_out[col] = weekly_out[col].dt.strftime("%Y-%m-%d")
    weekly_out.to_csv(out_dir / "weekly_business_series.csv", index=False)

    monthly_out = monthly_features_df.copy()
    monthly_out["period_start"] = monthly_out["period_start"].dt.strftime("%Y-%m-%d")
    monthly_out.to_csv(out_dir / "monthly_business_series.csv", index=False)

    monthly_cat_df.to_csv(out_dir / "monthly_category_series.csv", index=False)
    monthly_reg_df.to_csv(out_dir / "monthly_region_series.csv", index=False)

    for split_name, split_df in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        export_df = split_df.copy()
        export_df["period_start"] = export_df["period_start"].dt.strftime("%Y-%m-%d")
        export_df.to_csv(out_dir / f"forecasting_{split_name}.csv", index=False)

    scaler_path = out_dir / "forecasting_univariate_scaler.json"
    univariate_scaler.save(scaler_path)

    np.savez(
        out_dir / f"lstm_univariate_sequences_lb{RECOMMENDED_LOOKBACK}.npz",
        **sequence_arrays,
    )
    np.savez(
        out_dir / f"anomaly_daily_clean_windows_w{anomaly_window_size}.npz",
        windows=anom_windows,
        window_end_dates=np.array(anom_timestamps),
    )

    chart_paths = generate_historical_charts(
        monthly_df,
        output_dir=out_dir / "charts",
        train_end=DEFAULT_TRAIN_END,
        val_end=DEFAULT_VAL_END,
    )

    metadata: dict[str, Any] = {
        "source_csv_path": str(csv_path),
        "source_csv_sha256": _sha256_file(csv_path) if csv_path.is_file() else None,
        "source_database_path": str(db_service.db_path),
        "reconciled_totals": {
            "sales": expected_sales,
            "profit": expected_profit,
        },
        "datasets": {
            "daily": {
                "shape": [int(daily_out.shape[0]), int(daily_out.shape[1])],
                "date_range": [daily_report.start_date, daily_report.end_date],
                "observed_transaction_days": int(daily_df["has_transactions"].sum()),
                "zero_transaction_days": int((~daily_df["has_transactions"]).sum()),
            },
            "weekly": {
                "shape": [int(weekly_out.shape[0]), int(weekly_out.shape[1])],
                "date_range": [weekly_report.start_date, weekly_report.end_date],
                "partial_boundary_weeks": int(weekly_df["is_partial_period"].sum()),
            },
            "monthly": {
                "shape": [int(monthly_out.shape[0]), int(monthly_out.shape[1])],
                "date_range": [str(monthly_df["year_month"].iloc[0]), str(monthly_df["year_month"].iloc[-1])],
            },
            "monthly_category": {"shape": [int(monthly_cat_df.shape[0]), int(monthly_cat_df.shape[1])]},
            "monthly_region": {"shape": [int(monthly_reg_df.shape[0]), int(monthly_reg_df.shape[1])]},
        },
        "missing_period_handling": (
            "Daily series reindexed to continuous calendar dates (2014-01-03..2017-12-30); "
            "days without orders filled with 0.0 and tagged has_transactions=False. "
            "No future interpolation used."
        ),
        "feature_definitions": CAUSAL_FEATURE_DESCRIPTIONS,
        "split_boundaries": {
            "train": list(split.train_range),
            "validation": list(split.validation_range),
            "test": list(split.test_range),
            "counts": {
                "train": len(split.train),
                "validation": len(split.validation),
                "test": len(split.test),
            },
        },
        "scaling_strategy": univariate_scaler.to_metadata(),
        "lookback_configuration": {
            "candidate_lookbacks": list(lookbacks),
            "recommended_default_lookback": RECOMMENDED_LOOKBACK,
            "sequence_counts": sequence_summary,
        },
        "anomaly_input_preparation": {
            "window_size_days": anomaly_window_size,
            "windows_shape": list(anom_windows.shape),
            "labels_injected": False,
        },
        "exploratory_statistics": eda_stats,
        "charts": [str(p) for p in chart_paths],
        "known_limitations": [
            "Only 48 monthly observations exist (24 train / 12 validation / 12 test), limiting deep LSTM capacity.",
            "Boundary weeks (first and last) are partial calendar weeks (<7 days) and flagged via is_partial_period.",
            "No real anomaly labels exist in the dataset; Phase 11 will inject clearly labelled synthetic anomalies.",
        ],
    }

    (out_dir / "time_series_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> int:
    """CLI entry point for Phase 9 time-series preparation."""
    metadata = prepare_all_time_series_artifacts()
    print("=== TIME-SERIES PREPARATION SUMMARY ===")
    for name, info in metadata["datasets"].items():
        print(f"  {name:<18} shape={info['shape']} range={info.get('date_range', 'N/A')}")
    print(
        f"Reconciled Totals  : Sales=${metadata['reconciled_totals']['sales']:,.2f}, "
        f"Profit=${metadata['reconciled_totals']['profit']:,.2f}"
    )
    print(
        f"Split Counts       : train={metadata['split_boundaries']['counts']['train']}, "
        f"val={metadata['split_boundaries']['counts']['validation']}, "
        f"test={metadata['split_boundaries']['counts']['test']}"
    )
    print("Sequence Counts    :")
    for lb_key, lb_info in metadata["lookback_configuration"]["sequence_counts"].items():
        print(
            f"  {lb_key}: train={lb_info['train']['X_shape']}, "
            f"val={lb_info['validation']['X_shape']}, "
            f"test={lb_info['test']['X_shape']}"
        )
    print(
        f"Anomaly Windows    : shape={metadata['anomaly_input_preparation']['windows_shape']} "
        f"(labels_injected=False)"
    )
    print(f"Charts saved       : {metadata['charts']}")
    print("ALL TIME-SERIES VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
