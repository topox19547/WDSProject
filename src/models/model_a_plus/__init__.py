"""Model A+ (Enhanced Pre-Race Predictor) feature engineering, modeling, training, and evaluation."""

from src.models.model_a_plus.evaluate import evaluate_out_of_sample, report_metrics, run_walk_forward_cv
from src.models.model_a_plus.features import (
    BASE_FEATURES,
    CATEGORICAL_COLUMNS,
    DEFAULT_RAW_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_eval_year_dataset,
    build_or_load_train_dataset,
    engineer_pre_race_features,
)
from src.models.model_a_plus.model import (
    DEFAULT_BLEND_ALPHA,
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DECAY,
    DEFAULT_L1_WEIGHT,
    fit_plus_models,
    predict_plus,
    save_plus_bundle,
)

__all__ = [
    "BASE_FEATURES",
    "CATEGORICAL_COLUMNS",
    "DEFAULT_BLEND_ALPHA",
    "DEFAULT_BUNDLE_PATH",
    "DEFAULT_DECAY",
    "DEFAULT_L1_WEIGHT",
    "DEFAULT_RAW_DIR",
    "DEFAULT_TRAIN_CACHE_PATH",
    "build_eval_year_dataset",
    "build_or_load_train_dataset",
    "engineer_pre_race_features",
    "evaluate_out_of_sample",
    "fit_plus_models",
    "predict_plus",
    "report_metrics",
    "run_walk_forward_cv",
    "save_plus_bundle",
]
