"""Walk-Forward CV Leave-One-Feature-Out (LOFO) validation for Model A+."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import (
    RESULTS_DIR,
    build_lofo_comparison_df,
    compute_race_metrics,
    print_lofo_table,
    save_results,
)
from src import config
from src.models.common import (
    compute_group_sizes,
    enforce_podium_win_coherence,
    merge_p1_with_ranker,
    normalize_race_probabilities,
    rank_scores_to_positions,
)
from src.models.model_a_plus.features import (
    BASE_FEATURES,
    CATEGORICAL_COLUMNS,
    DEFAULT_RAW_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_or_load_train_dataset,
)
from src.models.model_a_plus.model import (
    DEFAULT_BLEND_ALPHA,
    DEFAULT_DECAY,
    DEFAULT_L1_WEIGHT,
    RANDOM_STATE,
    _platt_podium_per_race,
    _softmax_per_race,
    _zscore_per_race,
    build_plus_base_classifier,
    build_plus_position_regressor,
    build_plus_ranker,
    compute_time_weights,
)

FEATURE_GROUPS: dict[str, str] = {
    "grid_position": "qualifying_grid",
    "qualifying_rank": "qualifying_grid",
    "qualifying_gap_pct": "qualifying_grid",
    "grid_penalty_delta": "qualifying_grid",
    "drv_roll5_pos": "driver_form",
    "drv_roll10_pos": "driver_form",
    "drv_roll5_grid_gain": "driver_form",
    "drv_roll10_dnf_rate": "driver_form",
    "drv_roll5_q_gap_pct": "driver_form",
    "drv_season_pos": "driver_form",
    "con_roll3_pos": "constructor_form",
    "con_roll8_pos": "constructor_form",
    "con_roll3_q_gap_pct": "constructor_form",
    "con_roll8_q_gap_pct": "constructor_form",
    "con_roll8_podium_rate": "constructor_form",
    "con_season_pos": "constructor_form",
    "con_season_q_gap_pct": "constructor_form",
    "circuit_grid_corr": "circuit_profile",
    "circuit_dnf_rate": "circuit_profile",
    "driver_id": "identity_categorical",
    "constructor_id": "identity_categorical",
    "circuit_key": "identity_categorical",
}


def fit_plus_subset(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    decay: float = DEFAULT_DECAY,
    seed: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], LogisticRegression | None, LogisticRegression | None]:
    """Fit Model A+ hybrid ranker and calibrated classifiers on an arbitrary feature subset."""
    X = df_train[feature_cols]
    groups = df_train["session_key"]
    group_sizes = compute_group_sizes(groups)
    weights = compute_time_weights(df_train["year"], decay=decay)

    y_pos = df_train["final_position"].to_numpy()
    y_rel = np.maximum(0, 21 - y_pos)
    y_win = df_train["is_winner"].to_numpy()
    y_pod = df_train["is_podium"].to_numpy()

    l1_reg = build_plus_position_regressor()
    l1_reg.set_params(n_jobs=1, random_state=seed)
    l1_reg.fit(X, y_pos, sample_weight=weights)

    lambdarank = build_plus_ranker()
    lambdarank.set_params(n_jobs=1, random_state=seed)
    lambdarank.fit(X, y_rel, group=group_sizes, sample_weight=weights)

    ranker_bundle = {
        "l1_regressor": l1_reg,
        "lambdarank": lambdarank,
        "l1_weight": DEFAULT_L1_WEIGHT,
    }

    inner_cv = list(GroupKFold(n_splits=3).split(X, y_win, groups=groups))
    oof_win_logits = np.zeros(len(df_train), dtype=float)
    oof_pod_logits = np.zeros(len(df_train), dtype=float)
    win_models = []
    pod_models = []

    for f_tr, f_va in inner_cv:
        mw = build_plus_base_classifier()
        mw.set_params(n_jobs=1, random_state=seed)
        mw.fit(X.iloc[f_tr], y_win[f_tr], sample_weight=weights[f_tr])
        oof_win_logits[f_va] = mw.predict(X.iloc[f_va], raw_score=True)
        win_models.append(mw)

        mp = build_plus_base_classifier()
        mp.set_params(n_jobs=1, random_state=seed)
        mp.fit(X.iloc[f_tr], y_pod[f_tr], sample_weight=weights[f_tr])
        oof_pod_logits[f_va] = mp.predict(X.iloc[f_va], raw_score=True)
        pod_models.append(mp)

    win_opt = minimize_scalar(
        lambda t: log_loss(y_win, np.clip(_softmax_per_race(groups, oof_win_logits, t), 1e-7, 1.0 - 1e-7)),
        bounds=(0.25, 3.0),
        method="bounded",
    )
    win_bundle = {"models": win_models, "temperature": float(win_opt.x), "mode": "softmax"}

    pod_opt = minimize(
        lambda ab: log_loss(
            y_pod,
            np.clip(_platt_podium_per_race(groups, oof_pod_logits, ab[0], ab[1]), 1e-7, 1.0 - 1e-7),
        ),
        x0=[1.0, 0.0],
        bounds=[(0.2, 3.0), (-3.0, 3.0)],
    )
    pod_bundle = {
        "models": pod_models,
        "slope": float(pod_opt.x[0]),
        "intercept": float(pod_opt.x[1]),
        "mode": "platt_per_race",
    }

    # Only fit the Grid LogReg anchor when grid_position is still present in feature_cols
    if "grid_position" in feature_cols:
        win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_win)
        pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_pod)
    else:
        win_lr = None
        pod_lr = None

    return ranker_bundle, win_bundle, pod_bundle, win_lr, pod_lr


def predict_plus_subset(
    df_test: pd.DataFrame,
    feature_cols: list[str],
    models: tuple[Any, Any, Any, LogisticRegression | None, LogisticRegression | None],
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict finishing order and calibrated probabilities using an arbitrary feature subset."""
    ranker, win_clf, pod_clf, win_lr, pod_lr = models
    X = df_test[feature_cols]
    groups = df_test["session_key"]

    w_l1 = float(ranker["l1_weight"])
    s_l1 = -ranker["l1_regressor"].predict(X)
    s_rk = ranker["lambdarank"].predict(X)
    rank_score = w_l1 * _zscore_per_race(groups, s_l1) + (1.0 - w_l1) * _zscore_per_race(groups, s_rk)
    pred_pos = rank_scores_to_positions(groups, rank_score)

    win_logits = np.mean([m.predict(X, raw_score=True) for m in win_clf["models"]], axis=0)
    p_win_lgbm = _softmax_per_race(groups, win_logits, float(win_clf["temperature"]))
    if win_lr is not None and blend_alpha > 0.0:
        p_win_lr = normalize_race_probabilities(
            groups, win_lr.predict_proba(df_test[["grid_position"]])[:, 1], target_sum=1.0
        )
        p_win = normalize_race_probabilities(
            groups, (1.0 - blend_alpha) * p_win_lgbm + blend_alpha * p_win_lr, target_sum=1.0
        )
    else:
        p_win = p_win_lgbm

    pod_logits = np.mean([m.predict(X, raw_score=True) for m in pod_clf["models"]], axis=0)
    p_pod_lgbm = _platt_podium_per_race(groups, pod_logits, float(pod_clf["slope"]), float(pod_clf["intercept"]))
    if pod_lr is not None and blend_alpha > 0.0:
        p_pod_lr = normalize_race_probabilities(
            groups, pod_lr.predict_proba(df_test[["grid_position"]])[:, 1], target_sum=3.0
        )
        p_pod = normalize_race_probabilities(
            groups, (1.0 - blend_alpha) * p_pod_lgbm + blend_alpha * p_pod_lr, target_sum=3.0
        )
    else:
        p_pod = p_pod_lgbm

    p_pod = enforce_podium_win_coherence(groups, p_win, p_pod, target_sum=3.0)
    pred_pos = merge_p1_with_ranker(groups, pred_pos, p_win)
    return pred_pos, p_win, p_pod


def run_model_a_plus_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """Run expanding-window Walk-Forward CV for Model A+ with a given feature subset."""
    val_years = sorted(y for y in df["year"].unique() if y >= start_val_year)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in feature_cols]

    val_frames: list[pd.DataFrame] = []
    oof_pos_list: list[np.ndarray] = []
    oof_win_list: list[np.ndarray] = []
    oof_pod_list: list[np.ndarray] = []

    for val_year in val_years:
        df_tr = df.loc[df["year"] < val_year].reset_index(drop=True).copy()
        df_va = df.loc[df["year"] == val_year].reset_index(drop=True).copy()

        for col in cat_cols:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)

        models = fit_plus_subset(df_tr, feature_cols, seed=seed)
        p_pos, p_win, p_pod = predict_plus_subset(df_va, feature_cols, models)

        val_frames.append(df_va)
        oof_pos_list.append(p_pos)
        oof_win_list.append(p_win)
        oof_pod_list.append(p_pod)

    df_all_val = pd.concat(val_frames, ignore_index=True)
    return compute_race_metrics(
        df_all_val,
        np.concatenate(oof_pos_list),
        np.concatenate(oof_win_list),
        np.concatenate(oof_pod_list),
    )


def _worker_ablate_feature(args: tuple[Path, str, int]) -> dict[str, Any]:
    cache_path, feat, start_val_year = args
    df = pd.read_parquet(cache_path)
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")
    subset = [c for c in BASE_FEATURES if c != feat]
    metrics = run_model_a_plus_walk_forward(df, subset, start_val_year=start_val_year)
    return {
        "removed_feature": feat,
        "feature_group": FEATURE_GROUPS.get(feat, "other"),
        "metrics": metrics,
    }


def validate_model_a_plus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_path: Path = DEFAULT_TRAIN_CACHE_PATH,
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    max_workers: int = 6,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Run full Model A+ Walk-Forward CV and LOFO ablation for all 22 features."""
    t0 = time.time()
    df = build_or_load_train_dataset(raw_dir, cache_path)
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)

    print(
        f"[Model A+] Loaded {len(df)} rows across {df['session_key'].nunique()} races. "
        f"Walk-Forward years: {val_years}"
    )

    full_metrics = run_model_a_plus_walk_forward(df, BASE_FEATURES, start_val_year=start_val_year)
    print(
        f"[Model A+] FULL MODEL ({len(BASE_FEATURES)} features): "
        f"rho={full_metrics['rho']:.4f}, MAE={full_metrics['mae']:.4f}, "
        f"WinLL={full_metrics['win_ll']:.4f}, PodLL={full_metrics['pod_ll']:.4f}"
    )

    tasks = [(cache_path, feat, start_val_year) for feat in BASE_FEATURES]
    ablation_results: list[dict[str, Any]] = []
    if max_workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as pool:
            for item in pool.map(_worker_ablate_feature, tasks):
                ablation_results.append(item)
                m = item["metrics"]
                feat = item["removed_feature"]
                print(
                    f"  [-] Removed {feat:<24} -> rho={m['rho']:.4f} ({m['rho']-full_metrics['rho']:+.4f}), "
                    f"MAE={m['mae']:.4f} ({m['mae']-full_metrics['mae']:+.4f}), "
                    f"WinLL={m['win_ll']:.4f} ({m['win_ll']-full_metrics['win_ll']:+.4f}), "
                    f"PodLL={m['pod_ll']:.4f} ({m['pod_ll']-full_metrics['pod_ll']:+.4f})"
                )
    else:
        for task in tasks:
            item = _worker_ablate_feature(task)
            ablation_results.append(item)

    comp_df = build_lofo_comparison_df(full_metrics, ablation_results)
    elapsed = time.time() - t0
    metadata = {
        "model": "Model A+",
        "validation_method": "Expanding-Window Walk-Forward CV",
        "val_years": val_years,
        "n_features": len(BASE_FEATURES),
        "features": BASE_FEATURES,
        "notes": "When grid_position is removed, the 10% Grid LogReg probability anchor is also disabled to prevent leakage.",
        "elapsed_seconds": round(elapsed, 2),
    }
    csv_path, _ = save_results("model_a_plus", comp_df, metadata, results_dir=results_dir)
    print_lofo_table(f"Model A+ Walk-Forward LOFO Validation ({val_years[0]}-{val_years[-1]})", comp_df)
    print(f"\nSaved Model A+ results to: {csv_path} ({elapsed:.1f}s)")
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward LOFO feature validation for Model A+.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--start-val-year", type=int, default=config.WALK_FORWARD_START_YEAR)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    validate_model_a_plus(args.raw_dir, args.cache, start_val_year=args.start_val_year, max_workers=args.workers)


if __name__ == "__main__":
    main()
