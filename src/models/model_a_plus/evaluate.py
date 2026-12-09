"""Walk-forward cross-validation and out-of-sample evaluation for Model A+."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.common import align_categories, mean_per_race_spearman, normalize_race_probabilities
from src.models.model_a_plus.features import (
    CATEGORICAL_COLUMNS,
    DEFAULT_RAW_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_eval_year_dataset,
    build_or_load_train_dataset,
)
from src.models.model_a_plus.model import DEFAULT_BUNDLE_PATH, RANDOM_STATE, fit_plus_models, predict_plus


def report_metrics(
    label: str,
    df_eval: pd.DataFrame,
    pred_pos: np.ndarray,
    p_win: np.ndarray,
    p_pod: np.ndarray,
) -> None:
    """Print evaluation metrics for a given test DataFrame and predictions."""
    groups = df_eval["session_key"]
    y_pos = df_eval["final_position"].to_numpy()
    y_win = df_eval["is_winner"].to_numpy()
    y_pod = df_eval["is_podium"].to_numpy()
    n_races = int(groups.nunique())

    mean_rho = mean_per_race_spearman(groups, y_pos, pred_pos)
    top1 = int(((pred_pos == 1) & (y_pos == 1)).sum())
    pod_hits = int(((pred_pos <= 3) & (y_pos <= 3)).sum())

    print(
        f"{label:<36} | rho={mean_rho:.4f} | MAE={mean_absolute_error(y_pos, pred_pos):.4f} | "
        f"Win Brier={brier_score_loss(y_win, p_win):.4f} LL={log_loss(y_win, p_win):.4f} | "
        f"Pod Brier={brier_score_loss(y_pod, p_pod):.4f} LL={log_loss(y_pod, p_pod):.4f} | "
        f"W={top1}/{n_races} ({top1/n_races:.1%}) Pod={pod_hits}/{n_races*3} ({pod_hits/(n_races*3):.1%})"
    )


def run_walk_forward_cv(df_18_24: pd.DataFrame, start_val_year: int = config.WALK_FORWARD_START_YEAR) -> None:
    """Run expanding-window temporal Walk-Forward CV across seasons (strictly past -> future)."""
    val_years = sorted(y for y in df_18_24["year"].unique() if y >= start_val_year)
    val_frames: list[pd.DataFrame] = []
    oof_pos_list, oof_win_list, oof_pod_list = [], [], []
    base_win_list, base_pod_list = [], []

    print(f"\n=== Temporal Walk-Forward CV ({val_years[0]}-{val_years[-1]}) ===")
    for val_year in val_years:
        df_tr = df_18_24.loc[df_18_24["year"] < val_year].reset_index(drop=True)
        df_va = df_18_24.loc[df_18_24["year"] == val_year].reset_index(drop=True)
        for col in CATEGORICAL_COLUMNS:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)

        models = fit_plus_models(df_tr)
        p_pos, p_win, p_pod = predict_plus(df_va, models)

        p_win_g = normalize_race_probabilities(
            df_va["session_key"], models[3].predict_proba(df_va[["grid_position"]])[:, 1], 1.0
        )
        p_pod_g = normalize_race_probabilities(
            df_va["session_key"], models[4].predict_proba(df_va[["grid_position"]])[:, 1], 3.0
        )

        report_metrics(f"  Walk-Forward {val_year} Model A+", df_va, p_pos, p_win, p_pod)
        val_frames.append(df_va)
        oof_pos_list.append(p_pos)
        oof_win_list.append(p_win)
        oof_pod_list.append(p_pod)
        base_win_list.append(p_win_g)
        base_pod_list.append(p_pod_g)

    df_all_val = pd.concat(val_frames, ignore_index=True)
    print("-" * 138)
    report_metrics(
        f"{val_years[0]}-{val_years[-1]} Baseline (Grid / LogReg)",
        df_all_val,
        df_all_val["grid_position"].to_numpy(),
        np.concatenate(base_win_list),
        np.concatenate(base_pod_list),
    )
    report_metrics(
        f"{val_years[0]}-{val_years[-1]} Model A+ (Walk-Forward)",
        df_all_val,
        np.concatenate(oof_pos_list),
        np.concatenate(oof_win_list),
        np.concatenate(oof_pod_list),
    )


def evaluate_out_of_sample(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    models: tuple[Any, Any, Any, LogisticRegression, LogisticRegression],
    target_year: int,
) -> None:
    """Evaluate Model A+ (trained strictly on the configured training years) on an out-of-sample season."""
    cat_dtypes = {col: df_train[col].dtype for col in CATEGORICAL_COLUMNS}
    df_test = align_categories(df_test, cat_dtypes)

    grid_pos = df_test["grid_position"].to_numpy()
    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_podium"])
    p_win_grid = normalize_race_probabilities(
        df_test["session_key"], win_lr.predict_proba(df_test[["grid_position"]])[:, 1], 1.0
    )
    p_pod_grid = normalize_race_probabilities(
        df_test["session_key"], pod_lr.predict_proba(df_test[["grid_position"]])[:, 1], 3.0
    )

    pred_pos, p_win, p_pod = predict_plus(df_test, models)

    print(f"\n=== {target_year} Out-of-Sample Comparison ({df_test['session_key'].nunique()} races) ===")
    report_metrics(f"{target_year} Baseline (Grid / LogReg)", df_test, grid_pos, p_win_grid, p_pod_grid)
    report_metrics(f"{target_year} Model A+ ({config.TRAIN_FIRST_YEAR}-{config.TRAIN_LAST_YEAR})", df_test, pred_pos, p_win, p_pod)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Model A+ bundle on out-of-sample season(s).")
    parser.add_argument("--years", type=int, nargs="+", default=list(config.EVAL_YEARS), help="Out-of-sample years to evaluate.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    args = parser.parse_args()

    if not args.bundle.exists():
        raise FileNotFoundError(f"Model A+ bundle not found at {args.bundle}.")

    bundle = joblib.load(args.bundle)
    models = (
        bundle["ranker"],
        bundle["win_classifier"],
        bundle["podium_classifier"],
        bundle["win_logreg_anchor"],
        bundle["pod_logreg_anchor"],
    )
    df_18_24 = build_or_load_train_dataset(args.raw_dir, args.cache)

    for yr in args.years:
        df_test = build_eval_year_dataset(args.raw_dir, yr)
        evaluate_out_of_sample(df_18_24, df_test, models, target_year=yr)


if __name__ == "__main__":
    main()
