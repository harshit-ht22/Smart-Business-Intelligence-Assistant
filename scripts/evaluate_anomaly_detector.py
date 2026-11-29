"""Fair synthetic test evaluation, multi-seed variability, historical scan, & charts (Phase 11)."""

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
    BASELINE_ANOMALY_MODELS,
    AnomalyDetectionService,
    build_causal_trailing_windows,
    compute_binary_classification_metrics,
    compute_dow_median_profile,
    evaluate_event_level_detection,
    evaluate_subgroups_by_column,
    generate_anomaly_charts,
    inject_synthetic_anomalies,
    score_cnn_causal_series,
    score_statistical_baseline,
    split_daily_chronologically,
)

TEST_SCENARIO_SEEDS: tuple[tuple[str, int], ...] = (
    ("test_mixed_seed_202", 202),
    ("test_mixed_seed_303", 303),
    ("test_mixed_seed_404", 404),
)


def _evaluate_single_synthetic_scenario(
    clean_daily_df: pd.DataFrame,
    scenario_name: str,
    seed: int,
    service: AnomalyDetectionService,
    cnn_model: object,
    preproc: object,
    thresholds_map: dict[str, dict[str, object]],
    dow_profile: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], dict[str, object]]:
    """Run all frozen detectors cleanly on one independent 2017 synthetic test scenario."""
    syn_df, syn_meta = inject_synthetic_anomalies(
        clean_daily_df,
        seed=seed,
        scenario_name=scenario_name,
        target_start_date="2017-01-01",
        target_end_date="2017-12-30",
    )
    test_dates = (
        syn_df[syn_df["order_date"] >= "2017-01-01"]["order_date"].astype(str).tolist()
    )

    cnn_cfg = thresholds_map["cnn_autoencoder"]
    cnn_win = int(cnn_cfg["window_size"])
    cnn_thr = float(cnn_cfg["selected_threshold"])

    windows, end_dates_cnn, raw_sales_cnn = build_causal_trailing_windows(
        syn_df, preprocessor=preproc, target_dates=test_dates, window_size=cnn_win  # type: ignore[arg-type]
    )
    cnn_scored = score_cnn_causal_series(
        cnn_model=cnn_model,
        preprocessor=preproc,  # type: ignore[arg-type]
        windows=windows,
        end_dates=end_dates_cnn,
        raw_sales=raw_sales_cnn,
        threshold=cnn_thr,
        model_name="cnn_autoencoder",
        is_historical=False,
    )

    test_subset = syn_df[syn_df["order_date"].isin(end_dates_cnn)].sort_values("order_date").reset_index(drop=True)
    eval_table = test_subset[
        [
            "order_date",
            "original_sales",
            "sales",
            "is_synthetic_injected",
            "anomaly_type",
            "magnitude_tier",
            "event_id",
        ]
    ].copy()
    eval_table[f"score_cnn_autoencoder"] = cnn_scored["anomaly_score"].to_numpy(dtype=float)
    eval_table[f"flag_cnn_autoencoder"] = cnn_scored["is_anomaly"].astype(bool).to_numpy()
    eval_table["cnn_reconstructed_sales"] = cnn_scored["reconstructed_sales"].to_numpy(dtype=float)

    y_true = eval_table["is_synthetic_injected"].astype(int).to_numpy()
    metrics_by_model: dict[str, object] = {}
    event_metrics_by_model: dict[str, object] = {}

    cnn_m = compute_binary_classification_metrics(
        model_name="cnn_autoencoder",
        scenario_name=scenario_name,
        split_name="test",
        y_true=y_true,
        scores=eval_table["score_cnn_autoencoder"],
        threshold=cnn_thr,
    )
    metrics_by_model["cnn_autoencoder"] = cnn_m
    event_metrics_by_model["cnn_autoencoder"] = evaluate_event_level_detection(
        syn_meta["events"], eval_table["order_date"], eval_table["flag_cnn_autoencoder"]
    )

    for b_name in BASELINE_ANOMALY_MODELS:
        b_cfg = thresholds_map[b_name]
        b_win = int(b_cfg["window_size"])
        b_thr = float(b_cfg["selected_threshold"])
        b_scored = score_statistical_baseline(
            syn_df,
            model_name=b_name,
            window_size=b_win,
            target_dates=end_dates_cnn,
            dow_profile=dow_profile if b_name == "seasonal_residual_zscore" else None,
        )
        eval_table[f"score_{b_name}"] = b_scored["anomaly_score"].to_numpy(dtype=float)
        eval_table[f"flag_{b_name}"] = (b_scored["anomaly_score"].to_numpy(dtype=float) >= b_thr)
        bm = compute_binary_classification_metrics(
            model_name=b_name,
            scenario_name=scenario_name,
            split_name="test",
            y_true=y_true,
            scores=eval_table[f"score_{b_name}"],
            threshold=b_thr,
        )
        metrics_by_model[b_name] = bm
        event_metrics_by_model[b_name] = evaluate_event_level_detection(
            syn_meta["events"], eval_table["order_date"], eval_table[f"flag_{b_name}"]
        )

    return syn_df, eval_table, {"meta": syn_meta, "point": metrics_by_model, "event": event_metrics_by_model}, {}


def evaluate_anomaly_detection_pipeline(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, object]:
    """Run primary + multi-seed test evaluation, historical scan, and chart generation."""
    proc_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
    out_models_dir = Path(models_dir) if models_dir else settings.anomaly_models_dir

    service = AnomalyDetectionService(models_dir=out_models_dir, processed_dir=proc_dir)
    clean_daily_df = service.get_historical_series()
    cnn_model, preproc, cnn_win, cnn_thr = service.load_cnn_artifacts()
    thresholds_payload = service.get_thresholds()
    thresholds_map = thresholds_payload["models"]
    metadata = service.get_model_metadata()
    recommended_model, rationale = service.get_recommended_model()

    split = split_daily_chronologically(clean_daily_df)
    dow_profile = compute_dow_median_profile(split.train)

    # 1. Evaluate across 3 independent synthetic test seeds
    all_seed_rows: list[dict[str, object]] = []
    primary_syn_df = None
    primary_eval_df = None
    primary_results = None

    for idx, (sc_name, sc_seed) in enumerate(TEST_SCENARIO_SEEDS):
        syn_df, eval_df, sc_res, _ = _evaluate_single_synthetic_scenario(
            clean_daily_df=clean_daily_df,
            scenario_name=sc_name,
            seed=sc_seed,
            service=service,
            cnn_model=cnn_model,
            preproc=preproc,
            thresholds_map=thresholds_map,
            dow_profile=dow_profile,
        )
        if idx == 0:
            primary_syn_df = syn_df
            primary_eval_df = eval_df
            primary_results = sc_res

        for m_name, m_obj in sc_res["point"].items():  # type: ignore[union-attr]
            row = m_obj.to_dict()
            all_seed_rows.append(row)

    assert primary_syn_df is not None and primary_eval_df is not None and primary_results is not None
    primary_syn_df.to_csv(proc_dir / "anomaly_test_synthetic.csv", index=False)
    primary_eval_df.to_csv(proc_dir / "anomaly_test_predictions.csv", index=False)

    # 2. Primary scenario comparison table joined with frozen 2016 validation F1
    comp_rows = []
    all_models = (*BASELINE_ANOMALY_MODELS, "cnn_autoencoder")
    for m_name in all_models:
        tm = primary_results["point"][m_name]  # type: ignore[index]
        em = primary_results["event"][m_name]  # type: ignore[index]
        val_f1 = float(thresholds_map[m_name]["val_f1_at_selected"])
        comp_rows.append(
            {
                "model_name": m_name,
                "validation_f1": round(val_f1, 4),
                "test_precision": round(tm.precision, 4),
                "test_recall": round(tm.recall, 4),
                "test_f1": round(tm.f1, 4),
                "test_fpr": round(tm.fpr, 4),
                "test_roc_auc": round(tm.roc_auc, 4) if tm.roc_auc is not None else None,
                "test_pr_auc": round(tm.pr_auc, 4) if tm.pr_auc is not None else None,
                "tp": tm.tp,
                "fp": tm.fp,
                "tn": tm.tn,
                "fn": tm.fn,
                "event_recall": em["event_recall"],
                "mean_delay_days": em["mean_detection_delay_days"],
            }
        )
    comparison_df = pd.DataFrame(comp_rows).sort_values(
        ["validation_f1", "test_pr_auc"], ascending=False
    ).reset_index(drop=True)

    # Multi-seed variability table
    seed_df = pd.DataFrame(all_seed_rows)
    multi_seed_summary = (
        seed_df.groupby("model_name")[["precision", "recall", "f1", "roc_auc", "pr_auc"]]
        .agg(["mean", "std"])
        .round(4)
    )
    multi_seed_dict = {
        m_name: {
            f"{metric}_{stat}": float(multi_seed_summary.loc[m_name, (metric, stat)])
            for metric in ("precision", "recall", "f1", "roc_auc", "pr_auc")
            for stat in ("mean", "std")
        }
        for m_name in all_models
    }

    # Subgroup breakdowns on primary scenario
    flag_cols = {m: f"flag_{m}" for m in all_models}
    by_type_df = evaluate_subgroups_by_column(primary_eval_df, "anomaly_type", flag_cols)
    by_tier_df = evaluate_subgroups_by_column(primary_eval_df, "magnitude_tier", flag_cols)

    # 3. Historical Unmodified Series Scan (Potential Anomalies Requiring Investigation)
    hist_rec = service.detect_anomalies(model_name=recommended_model)
    hist_cnn = service.detect_anomalies(model_name="cnn_autoencoder")
    hist_rec_flagged = hist_rec[hist_rec["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    hist_cnn_flagged = hist_cnn[hist_cnn["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    combined_candidates = pd.concat([hist_rec_flagged, hist_cnn_flagged], ignore_index=True)
    combined_candidates.to_csv(proc_dir / "historical_anomaly_candidates.csv", index=False)

    # 4. Prepare sample normal & synthetic anomaly 14-day CNN window reconstructions for chart 3
    normal_dates = primary_eval_df[primary_eval_df["is_synthetic_injected"] == 0]["order_date"].tolist()
    pos_dates = primary_eval_df[primary_eval_df["is_synthetic_injected"] == 1]["order_date"].tolist()
    norm_end_date = str(normal_dates[len(normal_dates) // 2])
    anom_end_date = str(pos_dates[0])

    norm_win, norm_dt, _ = build_causal_trailing_windows(
        primary_syn_df, preproc, target_dates=[norm_end_date], window_size=cnn_win
    )
    anom_win, anom_dt, _ = build_causal_trailing_windows(
        primary_syn_df, preproc, target_dates=[anom_end_date], window_size=cnn_win
    )
    norm_rec = cnn_model.predict(norm_win, verbose=0)  # type: ignore[attr-defined]
    anom_rec = cnn_model.predict(anom_win, verbose=0)  # type: ignore[attr-defined]

    hist_curve_df = pd.DataFrame()
    if service.history_path.is_file():
        hp = json.loads(service.history_path.read_text(encoding="utf-8"))
        c = hp.get("selected_history", {})
        if "loss" in c:
            hist_curve_df = pd.DataFrame(
                {"epoch": list(range(1, len(c["loss"]) + 1)), "train_loss": c["loss"], "val_loss": c["val_loss"]}
            )

    chart_paths = generate_anomaly_charts(
        clean_daily_df=clean_daily_df,
        historical_scored_rec=hist_rec,
        historical_scored_cnn=hist_cnn,
        test_synthetic_df=primary_syn_df,
        test_eval_df=primary_eval_df,
        comparison_df=comparison_df,
        history_df=hist_curve_df,
        cnn_sample_window_normal=(norm_win[0, :, 0], norm_rec[0, :, 0], [norm_dt[0]]),
        cnn_sample_window_anomaly=(anom_win[0, :, 0], anom_rec[0, :, 0], [anom_dt[0]]),
        output_dir=proc_dir / "charts",
        recommended_model=recommended_model,
        cnn_threshold=cnn_thr,
    )

    # Persist anomaly metrics JSON & update metadata
    metrics_payload = {
        "warning": (
            "All classification metrics measure detection of SYNTHETIC perturbations on a 2017 copy; "
            "unlabelled (0) days may contain unknown real anomalies."
        ),
        "recommended_model": recommended_model,
        "recommendation_rationale": rationale,
        "primary_test_scenario": primary_results["meta"],
        "primary_comparison_table": comparison_df.to_dict(orient="records"),
        "multi_seed_test_summary": multi_seed_dict,
        "multi_seed_runs": all_seed_rows,
        "subgroup_by_type": by_type_df.to_dict(orient="records"),
        "subgroup_by_magnitude": by_tier_df.to_dict(orient="records"),
        "historical_scan_summary": {
            "recommended_model_flagged_count": int(len(hist_rec_flagged)),
            "cnn_flagged_count": int(len(hist_cnn_flagged)),
            "note": "Flagged historical dates are unverified potential anomalies requiring Phase 13 investigation.",
        },
    }
    (out_models_dir / "anomaly_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    metadata["actual_evaluation_results"] = {
        "primary_comparison": comparison_df.to_dict(orient="records"),
        "multi_seed_summary": multi_seed_dict,
    }
    metadata["synthetic_test_scenarios"] = [s for s, _ in TEST_SCENARIO_SEEDS]
    metadata["random_seeds"]["test_injection_seeds"] = [seed for _, seed in TEST_SCENARIO_SEEDS]
    service.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "comparison": comparison_df,
        "multi_seed": multi_seed_dict,
        "by_type": by_type_df,
        "by_tier": by_tier_df,
        "hist_rec_flagged": hist_rec_flagged,
        "hist_cnn_flagged": hist_cnn_flagged,
        "recommended_model": recommended_model,
        "rationale": rationale,
        "charts": [str(p) for p in chart_paths],
    }


def main() -> None:
    """CLI entrypoint for Phase 11 synthetic test evaluation & historical candidate discovery."""
    res = evaluate_anomaly_detection_pipeline()
    print("=== PHASE 11 SYNTHETIC TEST COMPARISON (2017 SEED=202, ALL LABELS SYNTHETIC) ===")
    print(res["comparison"].to_string(index=False))
    print("\n=== SUBGROUP RECALL BY SYNTHETIC ANOMALY TYPE ===")
    print(res["by_type"].to_string(index=False))
    print("\n=== SUBGROUP RECALL BY MAGNITUDE TIER ===")
    print(res["by_tier"].to_string(index=False))
    print(f"\nRecommended Detector : {res['recommended_model']}")
    print(f"Selection Reason     : {res['rationale']}")
    print(f"Potential Historical Anomalies ({res['recommended_model']}): {len(res['hist_rec_flagged'])} days")
    print(res["hist_rec_flagged"][["order_date", "actual_sales", "anomaly_score", "severity", "direction"]].head(8).to_string(index=False))
    print(f"\nPotential Historical Anomalies (cnn_autoencoder): {len(res['hist_cnn_flagged'])} days")
    print(res["hist_cnn_flagged"][["order_date", "actual_sales", "reconstructed_sales", "anomaly_score", "severity", "direction"]].head(8).to_string(index=False))
    print("\nCharts saved:", res["charts"])


if __name__ == "__main__":
    main()
