"""Time-series preparation, baselines, LSTM, evaluation, and forecasting service (Phases 9 & 10)."""

from services.forecasting.baselines import (
    BASELINE_MODEL_NAMES,
    SES_ALPHA_CANDIDATES,
    predict_baseline_one_step,
    predict_baseline_recursive,
    select_best_ses_alpha,
)
from services.forecasting.evaluation import (
    DEFAULT_TEST_ORIGINS,
    DEFAULT_VALIDATION_ORIGINS,
    build_comparison_table,
    compute_mae,
    compute_mape,
    compute_rmse,
    compute_smape,
    evaluate_predictions,
    run_fixed_origin_recursive_evaluation,
    run_rolling_one_step_evaluation,
    select_recommended_model,
)
from services.forecasting.extractor import (
    build_weekly_series_from_daily,
    extract_daily_series,
    extract_monthly_category_series,
    extract_monthly_region_series,
    extract_monthly_series,
)
from services.forecasting.features import (
    CAUSAL_FEATURE_DESCRIPTIONS,
    engineer_monthly_features,
)
from services.forecasting.lstm_model import (
    build_lstm_model,
    count_trainable_parameters,
    describe_lstm_architecture,
    get_tensorflow_runtime_info,
    load_lstm_model,
    save_lstm_model,
    set_reproducible_seed,
)
from services.forecasting.models import (
    EvaluationMetrics,
    ForecastSeries,
    LSTMHyperparams,
    TrainingCandidateResult,
)
from services.forecasting.predictor import (
    MAX_SUPPORTED_HORIZON,
    compute_next_year_months,
    generate_future_forecast,
)
from services.forecasting.preprocessing import (
    TimeSeriesQualityReport,
    build_complete_daily_index,
    compute_exploratory_statistics,
    validate_time_series_integrity,
)
from services.forecasting.scaling import TimeSeriesScaler
from services.forecasting.sequences import (
    SequenceBundle,
    generate_sliding_windows,
    generate_split_sequences,
    prepare_anomaly_windows,
)
from services.forecasting.service import ForecastingService
from services.forecasting.splitting import (
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    ChronologicalSplit,
    assert_no_partition_overlap,
    split_monthly_chronologically,
)
from services.forecasting.trainer import (
    DEFAULT_LSTM_CANDIDATES,
    select_best_lstm_candidate,
    train_single_lstm_experiment,
)
from services.forecasting.visualization import (
    generate_forecasting_charts,
    generate_historical_charts,
)

__all__ = [
    "BASELINE_MODEL_NAMES",
    "CAUSAL_FEATURE_DESCRIPTIONS",
    "ChronologicalSplit",
    "DEFAULT_LSTM_CANDIDATES",
    "DEFAULT_TEST_ORIGINS",
    "DEFAULT_TRAIN_END",
    "DEFAULT_VALIDATION_ORIGINS",
    "DEFAULT_VAL_END",
    "EvaluationMetrics",
    "ForecastSeries",
    "ForecastingService",
    "LSTMHyperparams",
    "MAX_SUPPORTED_HORIZON",
    "SES_ALPHA_CANDIDATES",
    "SequenceBundle",
    "TimeSeriesQualityReport",
    "TimeSeriesScaler",
    "TrainingCandidateResult",
    "assert_no_partition_overlap",
    "build_comparison_table",
    "build_complete_daily_index",
    "build_lstm_model",
    "build_weekly_series_from_daily",
    "compute_exploratory_statistics",
    "compute_mae",
    "compute_mape",
    "compute_next_year_months",
    "compute_rmse",
    "compute_smape",
    "count_trainable_parameters",
    "describe_lstm_architecture",
    "engineer_monthly_features",
    "evaluate_predictions",
    "extract_daily_series",
    "extract_monthly_category_series",
    "extract_monthly_region_series",
    "extract_monthly_series",
    "generate_forecasting_charts",
    "generate_future_forecast",
    "generate_historical_charts",
    "generate_sliding_windows",
    "generate_split_sequences",
    "get_tensorflow_runtime_info",
    "load_lstm_model",
    "predict_baseline_one_step",
    "predict_baseline_recursive",
    "prepare_anomaly_windows",
    "run_fixed_origin_recursive_evaluation",
    "run_rolling_one_step_evaluation",
    "save_lstm_model",
    "select_best_lstm_candidate",
    "select_best_ses_alpha",
    "select_recommended_model",
    "set_reproducible_seed",
    "split_monthly_chronologically",
    "train_single_lstm_experiment",
    "validate_time_series_integrity",
]
