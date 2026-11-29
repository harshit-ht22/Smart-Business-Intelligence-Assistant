"""1D-CNN Autoencoder and statistical baseline anomaly detection utilities (Phase 11)."""

from services.anomaly_detection.baselines import (
    BASELINE_ANOMALY_MODELS,
    fit_validation_dow_baseline,
    score_statistical_baseline,
)
from services.anomaly_detection.cnn_model import (
    build_cnn_autoencoder,
    count_cnn_parameters,
    describe_cnn_architecture,
    load_cnn_model,
    save_cnn_model,
    set_anomaly_seed,
)
from services.anomaly_detection.evaluation import (
    CANDIDATE_BASELINE_WINDOWS,
    calibrate_baselines_on_validation,
    compute_binary_classification_metrics,
    compute_pr_curve_points,
    evaluate_event_level_detection,
    evaluate_subgroups_by_column,
    select_recommended_anomaly_detector,
)
from services.anomaly_detection.models import (
    AnomalyEvaluationMetrics,
    AnomalyPointRecord,
    CNNCandidateResult,
    CNNHyperparams,
    DailyAnomalySplit,
)
from services.anomaly_detection.preprocessing import (
    DEFAULT_DAILY_TRAIN_END,
    DEFAULT_DAILY_VAL_END,
    SUPPORTED_TRANSFORMS,
    AnomalySalesPreprocessor,
    apply_dow_deseasonalization,
    assert_no_daily_overlap,
    build_causal_trailing_windows,
    compute_dow_median_profile,
    split_daily_chronologically,
)
from services.anomaly_detection.scoring import (
    apply_threshold_to_baseline_scores,
    calibrate_unsupervised_thresholds,
    classify_anomaly_severity,
    compute_cnn_reconstruction_errors,
    score_cnn_causal_series,
    select_validation_optimal_threshold,
)
from services.anomaly_detection.service import AnomalyDetectionService
from services.anomaly_detection.synthetic_anomalies import (
    SYNTHETIC_ANOMALY_TYPES,
    inject_synthetic_anomalies,
)
from services.anomaly_detection.trainer import (
    DEFAULT_CNN_CANDIDATES,
    select_best_cnn_candidate,
    train_single_cnn_experiment,
)
from services.anomaly_detection.visualization import generate_anomaly_charts

__all__ = [
    "AnomalyDetectionService",
    "AnomalyEvaluationMetrics",
    "AnomalyPointRecord",
    "AnomalySalesPreprocessor",
    "BASELINE_ANOMALY_MODELS",
    "CANDIDATE_BASELINE_WINDOWS",
    "CNNCandidateResult",
    "CNNHyperparams",
    "DEFAULT_CNN_CANDIDATES",
    "DEFAULT_DAILY_TRAIN_END",
    "DEFAULT_DAILY_VAL_END",
    "DailyAnomalySplit",
    "SUPPORTED_TRANSFORMS",
    "SYNTHETIC_ANOMALY_TYPES",
    "apply_dow_deseasonalization",
    "apply_threshold_to_baseline_scores",
    "assert_no_daily_overlap",
    "build_causal_trailing_windows",
    "build_cnn_autoencoder",
    "calibrate_baselines_on_validation",
    "calibrate_unsupervised_thresholds",
    "classify_anomaly_severity",
    "compute_binary_classification_metrics",
    "compute_cnn_reconstruction_errors",
    "compute_dow_median_profile",
    "compute_pr_curve_points",
    "count_cnn_parameters",
    "describe_cnn_architecture",
    "evaluate_event_level_detection",
    "evaluate_subgroups_by_column",
    "fit_validation_dow_baseline",
    "generate_anomaly_charts",
    "inject_synthetic_anomalies",
    "load_cnn_model",
    "save_cnn_model",
    "score_cnn_causal_series",
    "score_statistical_baseline",
    "select_best_cnn_candidate",
    "select_recommended_anomaly_detector",
    "select_validation_optimal_threshold",
    "set_anomaly_seed",
    "split_daily_chronologically",
    "train_single_cnn_experiment",
]
