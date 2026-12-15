"""Walk-Forward CV Leave-One-Feature-Out (LOFO) & Group Ablation validation for Model B."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import (
    RESULTS_DIR,
    build_lofo_comparison_df,
    print_lofo_table,
    save_results,
)
from src import config
from src.models.common import enforce_podium_win_coherence
from src.models.model_a_plus.features import BASE_FEATURES as MODEL_A_PLUS_FEATURES
from src.models.model_b.evaluate import _snapshot_metrics
from src.models.model_b.features import (
    CATEGORICAL_COLUMNS,
    DEFAULT_DATA_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    DYNAMIC_FEATURES,
    HEAD1_FEATURES,
    HEAD1_META_COLUMNS,
    HEAD2_FEATURES,
    build_or_load_train_dataset,
)
from src.models.model_b.model import (
    DEFAULT_DECAY,
    DEFAULT_L1_WEIGHT,
    RANDOM_STATE,
    _contiguous_group_layout,
    _fit_platt_binary,
    _platt_podium_contiguous,
    _platt_podium_per_snapshot,
    _rank_scores_per_snapshot,
    _softmax_contiguous,
    _softmax_per_snapshot,
    _zscore_per_snapshot,
    compute_lap_sample_weights,
    make_snapshot_keys,
)

# Logical feature groups in Model B
PACE_PHYSICS_FEATURES = [
    "lap_duration_clean",
    "pace_ratio_to_field",
    "pace_delta_to_field_sec",
    "pace_delta_to_leader_sec",
    "rolling_3lap_pace_ratio",
    "pace_trend_3lap",
    "sector_1_ratio",
    "sector_2_ratio",
    "sector_3_ratio",
]
POSITION_GAPS_FEATURES = [
    "lap_position",
    "pos_change_from_grid",
    "gap_to_leader",
    "gap_to_p3",
    "laps_down",
    "interval_ahead",
    "interval_behind",
    "log_interval_ahead",
    "in_dirty_air",
    "dirty_air_streak",
]
TYRE_PIT_FEATURES = [
    "compound",
    "is_wet_tyre",
    "tyre_age",
    "tyre_age_delta_ahead",
    "tyre_age_delta_behind",
    "stint_number",
    "stops_completed",
    "laps_since_last_pit",
    "mandatory_compound_satisfied",
    "is_pit_in_lap",
    "is_pit_out_lap",
    "rival_undercut_threat",
    "rival_ahead_pitted",
    "effective_pit_loss_sec",
    "projected_pit_rejoin_pos",
]
PROGRESS_WEATHER_FEATURES = [
    "lap_number",
    "total_race_laps",
    "laps_remaining",
    "race_progress",
    "track_status_clean",
    "is_neutralized",
    "laps_under_sc_cumulative",
    "rainfall",
    "track_temperature",
    "air_temperature",
    "track_temp_delta_5lap",
    "tyre_weather_mismatch",
    "rc_hazard_flag",
]

MODEL_B_FEATURE_GROUPS: dict[str, list[str]] = {
    "pre_race_model_a_plus": list(MODEL_A_PLUS_FEATURES),
    "dynamic_pace_physics": PACE_PHYSICS_FEATURES,
    "dynamic_position_gaps": POSITION_GAPS_FEATURES,
    "dynamic_tyre_pit": TYRE_PIT_FEATURES,
    "dynamic_progress_weather": PROGRESS_WEATHER_FEATURES,
    "head1_pit_meta": list(HEAD1_META_COLUMNS),
}

FEATURE_TO_GROUP: dict[str, str] = {}
for _gname, _gfeats in MODEL_B_FEATURE_GROUPS.items():
    for _f in _gfeats:
        FEATURE_TO_GROUP[_f] = _gname

HEAD1_EXTRA_METRICS = ["h1_will_pit_auc", "h1_will_pit_ll", "h1_pit3_auc", "h1_pit3_ll", "h1_laps_until_mae"]


def _make_h1_clf(n_jobs: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=60,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _make_h1_reg(n_jobs: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=60,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _make_h2_reg(n_jobs: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=320,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=6,
        min_child_samples=80,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        reg_alpha=1.5,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _make_h2_ranker(n_jobs: int) -> LGBMRanker:
    return LGBMRanker(
        objective="lambdarank",
        n_estimators=260,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=6,
        min_child_samples=80,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        reg_alpha=1.5,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _make_h2_clf(n_jobs: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=240,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=6,
        min_child_samples=80,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        reg_alpha=1.5,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _fit_and_predict_head1_subset(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    weights: np.ndarray,
    h1_features: list[str],
    n_jobs: int,
    n_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit 3-fold Head 1 on `h1_features` and return (oof_meta_tr, pred_meta_va)."""
    X_tr = df_tr[h1_features]
    X_va = df_va[h1_features]
    race_groups = df_tr["session_key"]
    y_future = df_tr["has_future_pit"].to_numpy(dtype=np.int32)
    y_pit3 = df_tr["pit_within_3_laps"].to_numpy(dtype=np.int32)
    y_laps = df_tr["laps_until_next_pit"].to_numpy(dtype=float)
    laps_rem_tr = df_tr["laps_remaining"].to_numpy(dtype=float)
    laps_rem_va = df_va["laps_remaining"].to_numpy(dtype=float)

    inner_cv = list(GroupKFold(n_splits=n_splits).split(X_tr, y_future, groups=race_groups))

    oof_fut_log = np.zeros(len(df_tr), dtype=float)
    oof_p3_log = np.zeros(len(df_tr), dtype=float)
    oof_laps = np.zeros(len(df_tr), dtype=float)

    va_fut_log = np.zeros(len(df_va), dtype=float)
    va_p3_log = np.zeros(len(df_va), dtype=float)
    va_laps = np.zeros(len(df_va), dtype=float)

    for f_tr, f_va in inner_cv:
        X_f_tr, X_f_va = X_tr.iloc[f_tr], X_tr.iloc[f_va]
        w_tr = weights[f_tr]

        m_fut = _make_h1_clf(n_jobs)
        m_fut.fit(X_f_tr, y_future[f_tr], sample_weight=w_tr)
        oof_fut_log[f_va] = m_fut.predict(X_f_va, raw_score=True)
        va_fut_log += m_fut.predict(X_va, raw_score=True) / n_splits

        m_p3 = _make_h1_clf(n_jobs)
        m_p3.fit(X_f_tr, y_pit3[f_tr], sample_weight=w_tr)
        oof_p3_log[f_va] = m_p3.predict(X_f_va, raw_score=True)
        va_p3_log += m_p3.predict(X_va, raw_score=True) / n_splits

        unc_tr = f_tr[(y_future[f_tr] == 1) & np.isfinite(y_laps[f_tr])]
        m_lu = _make_h1_reg(n_jobs)
        m_lu.fit(X_tr.iloc[unc_tr], y_laps[unc_tr], sample_weight=weights[unc_tr])
        oof_laps[f_va] = np.clip(m_lu.predict(X_f_va), 0.5, np.maximum(laps_rem_tr[f_va], 1.0))
        va_laps += m_lu.predict(X_va) / n_splits

    a_fut, b_fut = _fit_platt_binary(oof_fut_log, y_future, sample_weight=weights)
    a_p3, b_p3 = _fit_platt_binary(oof_p3_log, y_pit3, sample_weight=weights)

    oof_will_pit = expit(a_fut * oof_fut_log + b_fut)
    oof_pit3 = np.minimum(expit(a_p3 * oof_p3_log + b_p3), oof_will_pit)

    va_will_pit = expit(a_fut * va_fut_log + b_fut)
    va_pit3 = np.minimum(expit(a_p3 * va_p3_log + b_p3), va_will_pit)
    va_laps_clipped = np.clip(va_laps, 0.5, np.maximum(laps_rem_va, 1.0))

    oof_meta = pd.DataFrame(
        {
            "pred_will_pit_again": oof_will_pit,
            "pred_pit_within_3_laps": oof_pit3,
            "pred_laps_until_next_pit": oof_laps,
        },
        index=df_tr.index,
    )
    va_meta = pd.DataFrame(
        {
            "pred_will_pit_again": va_will_pit,
            "pred_pit_within_3_laps": va_pit3,
            "pred_laps_until_next_pit": va_laps_clipped,
        },
        index=df_va.index,
    )
    return oof_meta, va_meta


def run_model_b_walk_forward(
    df: pd.DataFrame,
    h1_features: list[str],
    h2_features: list[str],
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    n_jobs: int = 2,
    use_residual_target: bool = True,
    precomputed_h1: dict[int, tuple[pd.DataFrame, pd.DataFrame]] | None = None,
) -> dict[str, float]:
    """Run expanding-window Walk-Forward CV for Model B with custom Head 1 & Head 2 feature lists."""
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)
    cat_cols_used = [c for c in CATEGORICAL_COLUMNS if (c in h1_features or c in h2_features)]

    eval_frames: list[pd.DataFrame] = []

    for val_year in val_years:
        df_tr = (
            df.loc[df["year"] < val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )
        df_va = (
            df.loc[df["year"] == val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )

        for col in cat_cols_used:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)

        weights = compute_lap_sample_weights(df_tr, decay=DEFAULT_DECAY)

        if precomputed_h1 is not None and val_year in precomputed_h1:
            oof_meta, va_meta = precomputed_h1[val_year]
        else:
            oof_meta, va_meta = _fit_and_predict_head1_subset(
                df_tr, df_va, weights=weights, h1_features=h1_features, n_jobs=n_jobs
            )

        df_h2_tr = pd.concat([df_tr, oof_meta.reset_index(drop=True)], axis=1)
        df_h2_va = pd.concat([df_va, va_meta.reset_index(drop=True)], axis=1)

        X2_tr = df_h2_tr[h2_features]
        X2_va = df_h2_va[h2_features]

        race_groups = df_h2_tr["session_key"]
        snap_keys_tr = make_snapshot_keys(df_h2_tr)
        snap_starts, snap_sizes = _contiguous_group_layout(snap_keys_tr)
        race_prog_tr = df_h2_tr["race_progress"].to_numpy(dtype=float)

        y_pos_tr = df_h2_tr["final_position"].to_numpy(dtype=float)
        live_pos_tr = df_h2_tr["lap_position"].to_numpy(dtype=float)
        y_reg_target = (y_pos_tr - live_pos_tr) if use_residual_target else y_pos_tr
        y_rel_tr = np.maximum(0, 21 - y_pos_tr.astype(int))
        y_win_tr = df_h2_tr["is_winner"].to_numpy(dtype=np.int32)
        y_pod_tr = df_h2_tr["is_podium"].to_numpy(dtype=np.int32)

        # Head 2 Hybrid Ranker
        l1_reg = _make_h2_reg(n_jobs)
        l1_reg.fit(X2_tr, y_reg_target, sample_weight=weights)

        lambdarank = _make_h2_ranker(n_jobs)
        lambdarank.fit(X2_tr, y_rel_tr, group=snap_sizes, sample_weight=weights)

        # Head 2 Bagged 3-fold Win & Podium Classifiers
        inner_cv = list(GroupKFold(n_splits=3).split(X2_tr, y_win_tr, groups=race_groups))
        oof_win_log = np.zeros(len(df_h2_tr), dtype=float)
        oof_pod_log = np.zeros(len(df_h2_tr), dtype=float)
        va_win_log = np.zeros(len(df_h2_va), dtype=float)
        va_pod_log = np.zeros(len(df_h2_va), dtype=float)

        for f_tr, f_va in inner_cv:
            mw = _make_h2_clf(n_jobs)
            mw.fit(X2_tr.iloc[f_tr], y_win_tr[f_tr], sample_weight=weights[f_tr])
            oof_win_log[f_va] = mw.predict(X2_tr.iloc[f_va], raw_score=True)
            va_win_log += mw.predict(X2_va, raw_score=True) / 3.0

            mp = _make_h2_clf(n_jobs)
            mp.fit(X2_tr.iloc[f_tr], y_pod_tr[f_tr], sample_weight=weights[f_tr])
            oof_pod_log[f_va] = mp.predict(X2_tr.iloc[f_va], raw_score=True)
            va_pod_log += mp.predict(X2_va, raw_score=True) / 3.0

        win_opt = minimize(
            lambda tk: log_loss(
                y_win_tr,
                np.clip(_softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog_tr, tk[0], tk[1]), 1e-7, 1.0 - 1e-7),
                sample_weight=weights,
            ),
            x0=[1.5, 0.4],
            bounds=[(0.30, 4.0), (-1.5, 2.5)],
        )
        t0_win, k_win = float(win_opt.x[0]), float(win_opt.x[1])
        oof_p_win = _softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog_tr, t0_win, k_win)

        pod_opt = minimize(
            lambda params: log_loss(
                y_pod_tr,
                np.clip(
                    _platt_podium_contiguous(
                        snap_starts,
                        snap_sizes,
                        oof_pod_log,
                        race_prog_tr,
                        params[0],
                        params[1],
                        params[2],
                        params[3],
                        p_win=oof_p_win,
                    ),
                    1e-7,
                    1.0 - 1e-7,
                ),
                sample_weight=weights,
            ),
            x0=[0.8, 0.5, 0.8, 0.0],
            bounds=[(0.15, 3.5), (-1.5, 3.0), (-3.0, 3.0), (-3.0, 3.0)],
        )
        a0_pod, a1_pod, b0_pod, b1_pod = [float(v) for v in pod_opt.x]

        # Predict on validation year
        snap_keys_va = make_snapshot_keys(df_h2_va)
        race_prog_va = df_h2_va["race_progress"].to_numpy(dtype=float)
        live_pos_va = df_h2_va["lap_position"].to_numpy(dtype=float)

        raw_l1 = l1_reg.predict(X2_va)
        if use_residual_target:
            pred_pos_cont = np.clip(live_pos_va + raw_l1, 1.0, 20.0)
            w_l1 = DEFAULT_L1_WEIGHT + (1.0 - DEFAULT_L1_WEIGHT) * (race_prog_va ** 2)
        else:
            pred_pos_cont = np.clip(raw_l1, 1.0, 20.0)
            w_l1 = np.full(len(df_h2_va), DEFAULT_L1_WEIGHT, dtype=float)

        s_l1 = -pred_pos_cont
        s_rk = lambdarank.predict(X2_va)
        rank_score = w_l1 * _zscore_per_snapshot(snap_keys_va, s_l1) + (1.0 - w_l1) * _zscore_per_snapshot(snap_keys_va, s_rk)
        pred_pos = _rank_scores_per_snapshot(snap_keys_va, rank_score)

        p_win = _softmax_per_snapshot(
            snap_keys_va, va_win_log, temperature=t0_win, race_progress=race_prog_va, decay_k=k_win
        )
        p_pod = _platt_podium_per_snapshot(
            snap_keys_va,
            va_pod_log,
            slope=a0_pod,
            intercept=b0_pod,
            race_progress=race_prog_va,
            slope_prog=a1_pod,
            intercept_prog=b1_pod,
            p_win=p_win,
        )
        p_pod = enforce_podium_win_coherence(snap_keys_va, p_win, p_pod, target_sum=3.0)

        out = df_h2_va[
            [
                "session_key",
                "lap_number",
                "final_position",
                "is_winner",
                "is_podium",
                "has_future_pit",
                "pit_within_3_laps",
                "laps_until_next_pit",
                "pred_will_pit_again",
                "pred_pit_within_3_laps",
                "pred_laps_until_next_pit",
            ]
        ].copy()
        out["pred_pos"] = pred_pos
        out["p_win"] = p_win
        out["p_pod"] = p_pod
        eval_frames.append(out)

    df_all = pd.concat(eval_frames, ignore_index=True)
    m = _snapshot_metrics(df_all, df_all["pred_pos"].to_numpy(), df_all["p_win"].to_numpy(), df_all["p_pod"].to_numpy())

    # Head 1 metrics
    y_fut = df_all["has_future_pit"].to_numpy()
    p_fut = df_all["pred_will_pit_again"].to_numpy()
    y_p3 = df_all["pit_within_3_laps"].to_numpy()
    p_p3 = df_all["pred_pit_within_3_laps"].to_numpy()
    unc = (y_fut == 1) & df_all["laps_until_next_pit"].notna().to_numpy()
    m["h1_will_pit_auc"] = float(roc_auc_score(y_fut, p_fut))
    m["h1_will_pit_ll"] = float(log_loss(y_fut, np.clip(p_fut, 1e-7, 1.0 - 1e-7)))
    m["h1_pit3_auc"] = float(roc_auc_score(y_p3, p_p3))
    m["h1_pit3_ll"] = float(log_loss(y_p3, np.clip(p_p3, 1e-7, 1.0 - 1e-7)))
    m["h1_laps_until_mae"] = float(
        mean_absolute_error(df_all.loc[unc, "laps_until_next_pit"], df_all.loc[unc, "pred_laps_until_next_pit"])
    )
    return m


# Worker-local cached DataFrame to avoid reloading parquet for every feature in the same process
_WORKER_DF: pd.DataFrame | None = None


def _init_worker(cache_path: Path) -> None:
    global _WORKER_DF
    df = pd.read_parquet(cache_path)
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")
    _WORKER_DF = df


def _worker_ablate_model_b(task: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_DF is not None
    t0 = time.time()
    label = task["label"]
    group = task["group"]
    h1_feats = task["h1_features"]
    h2_feats = task["h2_features"]
    start_val_year = task["start_val_year"]
    n_jobs = task["n_jobs"]
    use_residual = task["use_residual"]
    precomputed_h1 = task.get("precomputed_h1")

    metrics = run_model_b_walk_forward(
        _WORKER_DF,
        h1_features=h1_feats,
        h2_features=h2_feats,
        start_val_year=start_val_year,
        n_jobs=n_jobs,
        use_residual_target=use_residual,
        precomputed_h1=precomputed_h1,
    )
    return {
        "removed_feature": label,
        "feature_group": group,
        "metrics": metrics,
        "elapsed": round(time.time() - t0, 1),
    }


def _precompute_full_head1(
    df: pd.DataFrame,
    start_val_year: int,
    n_jobs: int,
) -> dict[int, tuple[pd.DataFrame, pd.DataFrame]]:
    """Precompute full Head 1 OOF & validation predictions per Walk-Forward year (reused for Head 2-only ablations)."""
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)
    out: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for val_year in val_years:
        df_tr = (
            df.loc[df["year"] < val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )
        df_va = (
            df.loc[df["year"] == val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )
        for col in CATEGORICAL_COLUMNS:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)
        weights = compute_lap_sample_weights(df_tr, decay=DEFAULT_DECAY)
        out[val_year] = _fit_and_predict_head1_subset(
            df_tr, df_va, weights=weights, h1_features=HEAD1_FEATURES, n_jobs=n_jobs
        )
    return out


def validate_model_b(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_path: Path = DEFAULT_TRAIN_CACHE_PATH,
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    mode: str = "all",
    max_workers: int = 4,
    n_jobs_per_worker: int = 3,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Run Model B Walk-Forward CV ablation (group-level and/or all 72 individual features)."""
    t0 = time.time()
    df = build_or_load_train_dataset(data_dir=data_dir, cache_path=cache_path)
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)
    print(
        f"[Model B] Loaded {len(df):,} rows across {df['session_key'].nunique()} races. "
        f"Walk-Forward years: {val_years} | mode={mode} | workers={max_workers}x{n_jobs_per_worker}t"
    )

    # 1. Precompute full Head 1 once (used for full model + Head 1 meta-feature ablations)
    t_h1 = time.time()
    full_h1_cache = _precompute_full_head1(df, start_val_year=start_val_year, n_jobs=max_workers * n_jobs_per_worker)
    print(f"[Model B] Precomputed full Head 1 across {len(val_years)} Walk-Forward folds in {time.time() - t_h1:.1f}s")

    # 2. Full Model B reference
    t_full = time.time()
    full_metrics = run_model_b_walk_forward(
        df,
        h1_features=HEAD1_FEATURES,
        h2_features=HEAD2_FEATURES,
        start_val_year=start_val_year,
        n_jobs=max_workers * n_jobs_per_worker,
        use_residual_target=True,
        precomputed_h1=full_h1_cache,
    )
    print(
        f"[Model B] FULL MODEL ({len(HEAD2_FEATURES)} features, {time.time() - t_full:.1f}s): "
        f"rho={full_metrics['rho']:.4f}, MAE={full_metrics['mae']:.4f}, "
        f"WinLL={full_metrics['win_ll']:.4f}, PodLL={full_metrics['pod_ll']:.4f} | "
        f"H1 PitAUC={full_metrics['h1_will_pit_auc']:.4f}, LapsMAE={full_metrics['h1_laps_until_mae']:.3f}"
    )

    group_df: pd.DataFrame | None = None
    feat_df: pd.DataFrame | None = None

    # 3. Group-level ablation
    if mode in ("groups", "all"):
        group_tasks: list[dict[str, Any]] = []
        for gname, gfeats in MODEL_B_FEATURE_GROUPS.items():
            gset = set(gfeats)
            if gname == "head1_pit_meta":
                h1_sub = list(HEAD1_FEATURES)
                h2_sub = [c for c in HEAD2_FEATURES if c not in gset]
                pre_h1 = full_h1_cache
            else:
                h1_sub = [c for c in HEAD1_FEATURES if c not in gset]
                h2_sub = [c for c in HEAD2_FEATURES if c not in gset]
                pre_h1 = None
            group_tasks.append(
                {
                    "label": f"GROUP:{gname} ({len(gfeats)})",
                    "group": gname,
                    "h1_features": h1_sub,
                    "h2_features": h2_sub,
                    "start_val_year": start_val_year,
                    "n_jobs": n_jobs_per_worker,
                    "use_residual": "lap_position" not in gset,
                    "precomputed_h1": pre_h1,
                }
            )

        group_results: list[dict[str, Any]] = []
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(cache_path,)
        ) as pool:
            futs = [pool.submit(_worker_ablate_model_b, t) for t in group_tasks]
            for fut in as_completed(futs):
                item = fut.result()
                group_results.append(item)
                m = item["metrics"]
                print(
                    f"  [-] Removed {item['removed_feature']:<34} ({item['elapsed']:>5.1f}s) -> "
                    f"rho={m['rho']:.4f} ({m['rho']-full_metrics['rho']:+.4f}), "
                    f"MAE={m['mae']:.4f} ({m['mae']-full_metrics['mae']:+.4f}), "
                    f"WinLL={m['win_ll']:.4f} ({m['win_ll']-full_metrics['win_ll']:+.4f}), "
                    f"PodLL={m['pod_ll']:.4f} ({m['pod_ll']-full_metrics['pod_ll']:+.4f})"
                )

        group_df = build_lofo_comparison_df(full_metrics, group_results, extra_metric_keys=HEAD1_EXTRA_METRICS)
        csv_g, _ = save_results(
            "model_b_groups",
            group_df,
            {
                "model": "Model B (Feature Groups)",
                "validation_method": "Expanding-Window Walk-Forward CV",
                "val_years": val_years,
                "groups": {k: len(v) for k, v in MODEL_B_FEATURE_GROUPS.items()},
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            results_dir=results_dir,
        )
        print_lofo_table(f"Model B Feature-Group Ablation ({val_years[0]}-{val_years[-1]})", group_df)
        print(f"Saved Model B group results to: {csv_g}")

    # 4. Per-feature LOFO ablation (all 72 features, with checkpoint/resume)
    if mode in ("features", "all"):
        checkpoint_path = results_dir / "model_b_lofo_checkpoint.csv"
        completed_map: dict[str, dict[str, Any]] = {}
        if checkpoint_path.exists():
            ck = pd.read_csv(checkpoint_path)
            for _, row in ck.iterrows():
                fname = str(row["removed_feature"])
                if fname == "NONE (FULL MODEL)":
                    continue
                completed_map[fname] = {
                    "removed_feature": fname,
                    "feature_group": str(row["feature_group"]),
                    "metrics": {
                        k: float(row[k])
                        for k in ["rho", "mae", "win_brier", "win_ll", "pod_brier", "pod_ll", "top1_acc", "pod_acc"]
                        + HEAD1_EXTRA_METRICS
                    },
                }
            if completed_map:
                print(f"[Model B] Resuming from checkpoint: {len(completed_map)}/{len(HEAD2_FEATURES)} features already done.")

        feat_tasks: list[dict[str, Any]] = []
        for feat in HEAD2_FEATURES:
            if feat in completed_map:
                continue
            if feat in HEAD1_META_COLUMNS:
                h1_sub = list(HEAD1_FEATURES)
                h2_sub = [c for c in HEAD2_FEATURES if c != feat]
                pre_h1 = full_h1_cache
            else:
                h1_sub = [c for c in HEAD1_FEATURES if c != feat]
                h2_sub = [c for c in HEAD2_FEATURES if c != feat]
                pre_h1 = None
            feat_tasks.append(
                {
                    "label": feat,
                    "group": FEATURE_TO_GROUP.get(feat, "other"),
                    "h1_features": h1_sub,
                    "h2_features": h2_sub,
                    "start_val_year": start_val_year,
                    "n_jobs": n_jobs_per_worker,
                    "use_residual": feat != "lap_position",
                    "precomputed_h1": pre_h1,
                }
            )

        feat_results = list(completed_map.values())
        done_count = len(feat_results)
        total_count = len(HEAD2_FEATURES)

        if feat_tasks:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=max_workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(cache_path,)
            ) as pool:
                futs = [pool.submit(_worker_ablate_model_b, t) for t in feat_tasks]
                for fut in as_completed(futs):
                    item = fut.result()
                    feat_results.append(item)
                    done_count += 1
                    m = item["metrics"]
                    print(
                        f"  [{done_count:>2}/{total_count}] Removed {item['removed_feature']:<28} ({item['elapsed']:>5.1f}s) -> "
                        f"rho={m['rho']:.4f} ({m['rho']-full_metrics['rho']:+.4f}), "
                        f"MAE={m['mae']:.4f} ({m['mae']-full_metrics['mae']:+.4f}), "
                        f"WinLL={m['win_ll']:.4f} ({m['win_ll']-full_metrics['win_ll']:+.4f}), "
                        f"PodLL={m['pod_ll']:.4f} ({m['pod_ll']-full_metrics['pod_ll']:+.4f})",
                        flush=True,
                    )
                    # Save incremental checkpoint
                    tmp_df = build_lofo_comparison_df(full_metrics, feat_results, extra_metric_keys=HEAD1_EXTRA_METRICS)
                    results_dir.mkdir(parents=True, exist_ok=True)
                    tmp_df.to_csv(checkpoint_path, index=False)

        feat_df = build_lofo_comparison_df(full_metrics, feat_results, extra_metric_keys=HEAD1_EXTRA_METRICS)
        elapsed = time.time() - t0
        csv_f, _ = save_results(
            "model_b",
            feat_df,
            {
                "model": "Model B",
                "validation_method": "Expanding-Window Walk-Forward CV",
                "val_years": val_years,
                "n_head1_features": len(HEAD1_FEATURES),
                "n_head2_features": len(HEAD2_FEATURES),
                "notes": (
                    "Base features are removed from both Head 1 and Head 2. "
                    "Head 1 meta-features are removed from Head 2 only. "
                    "When lap_position is removed, Head 2 switches from residual target (final - live) to direct final_position."
                ),
                "elapsed_seconds": round(elapsed, 2),
            },
            results_dir=results_dir,
        )
        print_lofo_table(f"Model B Walk-Forward LOFO Validation ({val_years[0]}-{val_years[-1]})", feat_df)
        print(f"\nSaved Model B LOFO results to: {csv_f} ({elapsed:.1f}s)")

    return group_df, feat_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward LOFO & Group feature validation for Model B.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--start-val-year", type=int, default=config.WALK_FORWARD_START_YEAR)
    parser.add_argument("--mode", choices=["groups", "features", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=3)
    args = parser.parse_args()
    validate_model_b(
        data_dir=args.data_dir,
        cache_path=args.cache,
        start_val_year=args.start_val_year,
        mode=args.mode,
        max_workers=args.workers,
        n_jobs_per_worker=args.threads_per_worker,
    )


if __name__ == "__main__":
    main()
