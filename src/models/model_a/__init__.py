"""Model A (Pre-Race Baseline) dataset building, training, and evaluation."""

from src.models.model_a.build_dataset import DEFAULT_OUTPUT_PATH, build_model_a_dataset
from src.models.model_a.evaluate import evaluate_on_year, fetch_season_dataset
from src.models.model_a.train import (
    CATEGORICAL_COLUMNS,
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    fit_and_save_bundle,
    load_dataset,
    run_cross_validation,
)

__all__ = [
    "CATEGORICAL_COLUMNS",
    "DEFAULT_BUNDLE_PATH",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_OUTPUT_PATH",
    "FEATURE_COLUMNS",
    "build_model_a_dataset",
    "evaluate_on_year",
    "fetch_season_dataset",
    "fit_and_save_bundle",
    "load_dataset",
    "run_cross_validation",
]
