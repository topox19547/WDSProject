"""Model B (Continuous Lap-by-Lap Race & Pit-Stop Predictor) package."""

from src.models.model_b.features import (
    CATEGORICAL_COLUMNS,
    DEFAULT_TRAIN_CACHE_PATH,
    HEAD1_FEATURES,
    HEAD2_FEATURES,
    HEAD1_META_COLUMNS,
    build_or_load_train_dataset,
)
from src.models.model_b.model import (
    DEFAULT_BUNDLE_PATH,
    fit_model_b,
    predict_model_b,
    save_model_b_bundle,
)

__all__ = [
    "CATEGORICAL_COLUMNS",
    "DEFAULT_BUNDLE_PATH",
    "DEFAULT_TRAIN_CACHE_PATH",
    "HEAD1_FEATURES",
    "HEAD1_META_COLUMNS",
    "HEAD2_FEATURES",
    "build_or_load_train_dataset",
    "fit_model_b",
    "predict_model_b",
    "save_model_b_bundle",
]
