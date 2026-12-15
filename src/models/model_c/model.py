"""Expanding-window Two-Head Model C with continuous race-index decay, dynamic grid bounds, and cutoff caching."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.common import (
    enforce_podium_win_coherence,
    enforce_podium_win_coherence_contiguous,
)
from src.models.model_b.model import (
    _contiguous_group_layout,
    _fit_platt_binary,
    _platt_podium_contiguous,
    _platt_podium_per_snapshot,
    _rank_scores_per_snapshot,
    _softmax_contiguous,
    _softmax_per_snapshot,
    _zscore_per_snapshot,
    make_snapshot_keys,
)
from src.models.model_c.features import (
    CATEGORICAL_COLUMNS,
    HEAD1_FEATURES,
    HEAD1_LAPS_FEATURES,
    HEAD1_META_COLUMNS,
    HEAD2_FEATURES,
)

MODEL_C_SCHEMA_VERSION = "v4"
DEFAULT_CACHE_DIR = config.MODEL_C_CACHE_DIR
RANDOM_STATE = 42
DEFAULT_DECAY_PER_SEASON = 0.25
RACES_PER_SEASON = 24.0
DEFAULT_L1_WEIGHT = 0.65
MIN_TRAIN_RACES = 3
DEFAULT_MAX_CACHED_BUNDLES: int | None = None  # Unlimited disk cache by default


def compute_continuous_lap_weights(
    df: pd.DataFrame,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
) -> np.ndarray:
    """Continuous chronological race-index exponential decay combined with equal per-race weighting."""
    race_idx = df["race_idx"].to_numpy(dtype=float)
    max_idx = float(np.max(race_idx))
    recency = np.exp(-float(decay_per_season) * (max_idx - race_idx) / RACES_PER_SEASON)
    race_rows = df.groupby("session_key")["lap_number"].transform("size").to_numpy(dtype=float)
    raw = recency / np.maximum(race_rows, 1.0)
    return raw / float(np.mean(raw))


def slice_training_before(
    df_master: pd.DataFrame,
    target_session_key: str,
    min_train_races: int = MIN_TRAIN_RACES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split master dataset into (df_train_strictly_before, df_target) with zero future leakage.

    Categorical dtypes are rebuilt strictly from ``df_train`` so unseen future drivers, constructors,
    or circuits never leak into the training vocabulary.
    """
    target_mask = df_master["session_key"].astype(str) == str(target_session_key)
    if not target_mask.any():
        raise ValueError(f"Target session '{target_session_key}' not found in master dataset.")

    df_target = df_master.loc[target_mask].copy().reset_index(drop=True)
    target_race_idx = int(df_target["race_idx"].iloc[0])

    classified = df_master["is_classified_race"].astype(bool)
    train_mask = (df_master["race_idx"] < target_race_idx) & classified & df_master["final_position"].notna()
    df_train = df_master.loc[train_mask].copy().reset_index(drop=True)

    n_train_races = int(df_train["session_key"].nunique())
    if n_train_races < min_train_races:
        raise ValueError(
            f"Cannot train Model C for '{target_session_key}': only {n_train_races} prior classified races "
            f"available (minimum required: {min_train_races})."
        )

    # Strict temporal isolation assertions
    assert int(df_train["race_idx"].max()) < target_race_idx
    assert str(target_session_key) not in set(df_train["session_key"].astype(str))

    # Rebuild categorical vocabularies strictly from df_train (zero future category leakage)
    for col in CATEGORICAL_COLUMNS:
        df_train[col] = df_train[col].astype("string").astype("category")

    return df_train, df_target


# --- Head 1 Estimators (Pit-Stop Timing) ---

def _build_head1_classifier() -> LGBMClassifier:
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
        n_jobs=8,
        verbose=-1,
    )


def _build_head1_regressor() -> LGBMRegressor:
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
        n_jobs=8,
        verbose=-1,
    )


# --- Head 2 Estimators (Residual Position, Win & Podium) ---

def _build_head2_position_regressor() -> LGBMRegressor:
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
        n_jobs=8,
        verbose=-1,
    )


def _build_head2_ranker(max_label: int) -> LGBMRanker:
    kwargs: dict[str, Any] = {}
    if max_label >= 31:
        kwargs["label_gain"] = [float(i) for i in range(max_label + 2)]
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
        n_jobs=8,
        verbose=-1,
        **kwargs,
    )


def _build_head2_classifier() -> LGBMClassifier:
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
        n_jobs=8,
        verbose=-1,
    )


def fit_head1_and_oof(
    df_train: pd.DataFrame,
    weights: np.ndarray,
    n_splits: int = 3,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit race-grouped Head 1 pit-stop models and return (head1_bundle, oof_meta_df)."""
    X = df_train[HEAD1_FEATURES]
    X_laps = df_train[HEAD1_LAPS_FEATURES]
    race_groups = df_train["session_key"]
    y_future = df_train["has_future_pit"].to_numpy(dtype=np.int32)
    y_pit3 = df_train["pit_within_3_laps"].to_numpy(dtype=np.int32)
    y_laps = df_train["laps_until_next_pit"].to_numpy(dtype=float)
    laps_rem = df_train["laps_remaining"].to_numpy(dtype=float)

    n_splits = min(n_splits, int(race_groups.nunique()))
    inner_cv = list(GroupKFold(n_splits=n_splits).split(X, y_future, groups=race_groups))

    oof_fut_log = np.zeros(len(df_train), dtype=float)
    oof_p3_log = np.zeros(len(df_train), dtype=float)
    oof_laps = np.zeros(len(df_train), dtype=float)

    fut_models: list[LGBMClassifier] = []
    p3_models: list[LGBMClassifier] = []
    laps_models: list[LGBMRegressor] = []

    for f_tr, f_va in inner_cv:
        X_tr, X_va = X.iloc[f_tr], X.iloc[f_va]
        w_tr = weights[f_tr]

        m_fut = _build_head1_classifier()
        m_fut.fit(X_tr, y_future[f_tr], sample_weight=w_tr)
        oof_fut_log[f_va] = m_fut.predict(X_va, raw_score=True)
        fut_models.append(m_fut)

        m_p3 = _build_head1_classifier()
        m_p3.fit(X_tr, y_pit3[f_tr], sample_weight=w_tr)
        oof_p3_log[f_va] = m_p3.predict(X_va, raw_score=True)
        p3_models.append(m_p3)

        unc_tr = f_tr[(y_future[f_tr] == 1) & np.isfinite(y_laps[f_tr])]
        if len(unc_tr) > 0:
            m_lu = _build_head1_regressor()
            m_lu.fit(X_laps.iloc[unc_tr], y_laps[unc_tr], sample_weight=weights[unc_tr])
            oof_laps[f_va] = np.clip(m_lu.predict(X_laps.iloc[f_va]), 0.5, np.maximum(laps_rem[f_va], 1.0))
            laps_models.append(m_lu)
        else:
            oof_laps[f_va] = np.maximum(laps_rem[f_va] * 0.5, 1.0)

    a_fut, b_fut = _fit_platt_binary(oof_fut_log, y_future, sample_weight=weights)
    a_p3, b_p3 = _fit_platt_binary(oof_p3_log, y_pit3, sample_weight=weights)

    oof_will_pit = expit(a_fut * oof_fut_log + b_fut)
    oof_pit3 = np.minimum(expit(a_p3 * oof_p3_log + b_p3), oof_will_pit)

    head1_bundle: dict[str, Any] = {
        "will_pit_models": fut_models,
        "will_pit_slope": a_fut,
        "will_pit_intercept": b_fut,
        "pit3_models": p3_models,
        "pit3_slope": a_p3,
        "pit3_intercept": b_p3,
        "laps_until_models": laps_models,
        "laps_until_features": list(HEAD1_LAPS_FEATURES),
    }
    oof_meta = pd.DataFrame(
        {
            "pred_will_pit_again": oof_will_pit,
            "pred_pit_within_3_laps": oof_pit3,
            "pred_laps_until_next_pit": oof_laps,
        },
        index=df_train.index,
    )
    return head1_bundle, oof_meta


def predict_head1(
    df: pd.DataFrame,
    head1_bundle: dict[str, Any],
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Run Head 1 bagged pit-stop models on any lap-by-lap DataFrame."""
    clf_feats = features if features is not None else HEAD1_FEATURES
    laps_feats = head1_bundle.get("laps_until_features", clf_feats)
    X = df[clf_feats]
    X_laps = df[laps_feats]
    laps_rem = df["laps_remaining"].to_numpy(dtype=float)

    fut_log = np.mean([m.predict(X, raw_score=True) for m in head1_bundle["will_pit_models"]], axis=0)
    p3_log = np.mean([m.predict(X, raw_score=True) for m in head1_bundle["pit3_models"]], axis=0)
    if head1_bundle["laps_until_models"]:
        raw_laps = np.mean([m.predict(X_laps) for m in head1_bundle["laps_until_models"]], axis=0)
    else:
        raw_laps = np.maximum(laps_rem * 0.5, 1.0)

    p_fut = expit(head1_bundle["will_pit_slope"] * fut_log + head1_bundle["will_pit_intercept"])
    p_pit3 = np.minimum(expit(head1_bundle["pit3_slope"] * p3_log + head1_bundle["pit3_intercept"]), p_fut)
    pred_laps = np.clip(raw_laps, 0.5, np.maximum(laps_rem, 1.0))

    return pd.DataFrame(
        {
            "pred_will_pit_again": p_fut,
            "pred_pit_within_3_laps": p_pit3,
            "pred_laps_until_next_pit": pred_laps,
        },
        index=df.index,
    )


def fit_model_c(
    df_train: pd.DataFrame,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
) -> dict[str, Any]:
    """Fit Two-Head Model C strictly on ``df_train`` with continuous race-index decay and dynamic grid bounds."""
    df_tr = df_train.sort_values(["race_idx", "session_key", "lap_number", "lap_position"]).reset_index(drop=True)
    for col in CATEGORICAL_COLUMNS:
        df_tr[col] = df_tr[col].astype("string").astype("category")

    weights = compute_continuous_lap_weights(df_tr, decay_per_season=decay_per_season)
    n_train_races = int(df_tr["session_key"].nunique())
    n_splits = min(3, n_train_races)

    # 1. Head 1: Pit-Stop Timing + leakage-free OOF meta-features
    head1_bundle, oof_meta = fit_head1_and_oof(df_tr, weights=weights, n_splits=n_splits)
    df_h2 = pd.concat([df_tr, oof_meta], axis=1)

    X2 = df_h2[HEAD2_FEATURES]
    race_groups = df_h2["session_key"]
    snap_keys = make_snapshot_keys(df_h2)
    snap_starts, snap_sizes = _contiguous_group_layout(snap_keys)
    race_prog = df_h2["race_progress"].to_numpy(dtype=float)

    y_pos = df_h2["final_position"].to_numpy(dtype=float)
    live_pos = df_h2["lap_position"].to_numpy(dtype=float)
    field_size = df_h2["field_size"].to_numpy(dtype=float)
    y_delta = y_pos - live_pos
    y_rel = np.maximum(0, np.round(field_size).astype(int) + 1 - y_pos.astype(int))
    max_rel = int(np.max(y_rel)) if len(y_rel) else 20
    y_win = df_h2["is_winner"].to_numpy(dtype=np.int32)
    y_pod = df_h2["is_podium"].to_numpy(dtype=np.int32)

    # 2. Head 2 Hybrid Ranker
    l1_reg = _build_head2_position_regressor()
    l1_reg.fit(X2, y_delta, sample_weight=weights)

    lambdarank = _build_head2_ranker(max_label=max_rel)
    lambdarank.fit(X2, y_rel, group=snap_sizes, sample_weight=weights)

    ranker_bundle: dict[str, Any] = {
        "l1_regressor": l1_reg,
        "lambdarank": lambdarank,
        "l1_weight": DEFAULT_L1_WEIGHT,
        "is_residual": True,
    }

    # 3. Head 2 Bagged race-grouped Win & Podium classifiers
    inner_cv = list(GroupKFold(n_splits=n_splits).split(X2, y_win, groups=race_groups))
    oof_win_log = np.zeros(len(df_h2), dtype=float)
    oof_pod_log = np.zeros(len(df_h2), dtype=float)
    win_models: list[LGBMClassifier] = []
    pod_models: list[LGBMClassifier] = []

    for f_tr, f_va in inner_cv:
        mw = _build_head2_classifier()
        mw.fit(X2.iloc[f_tr], y_win[f_tr], sample_weight=weights[f_tr])
        oof_win_log[f_va] = mw.predict(X2.iloc[f_va], raw_score=True)
        win_models.append(mw)

        mp = _build_head2_classifier()
        mp.fit(X2.iloc[f_tr], y_pod[f_tr], sample_weight=weights[f_tr])
        oof_pod_log[f_va] = mp.predict(X2.iloc[f_va], raw_score=True)
        pod_models.append(mp)

    # 4. Progress-dependent Win softmax calibration
    win_opt = minimize(
        lambda tk: log_loss(
            y_win,
            np.clip(_softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog, tk[0], tk[1]), 1e-7, 1.0 - 1e-7),
            sample_weight=weights,
        ),
        x0=[1.5, 0.4],
        bounds=[(0.30, 4.0), (-1.5, 2.5)],
    )
    t0_win, k_win = float(win_opt.x[0]), float(win_opt.x[1])
    oof_p_win = _softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog, t0_win, k_win)

    win_bundle: dict[str, Any] = {
        "models": win_models,
        "temperature": t0_win,
        "temperature_decay": k_win,
    }

    # 5. Progress-dependent Podium Platt calibration jointly with P(Pod) >= P(Win) coherence
    pod_opt = minimize(
        lambda params: log_loss(
            y_pod,
            np.clip(
                _platt_podium_contiguous(
                    snap_starts,
                    snap_sizes,
                    oof_pod_log,
                    race_prog,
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

    pod_bundle: dict[str, Any] = {
        "models": pod_models,
        "slope": a0_pod,
        "slope_progress": a1_pod,
        "intercept": b0_pod,
        "intercept_progress": b1_pod,
    }

    ordered_sessions = (
        df_tr[["race_idx", "session_key"]].drop_duplicates().sort_values("race_idx")["session_key"].astype(str).tolist()
    )
    return {
        "head1": head1_bundle,
        "ranker": ranker_bundle,
        "win_classifier": win_bundle,
        "podium_classifier": pod_bundle,
        "head1_features": HEAD1_FEATURES,
        "head2_features": HEAD2_FEATURES,
        "categorical_dtypes": {c: df_tr[c].dtype for c in CATEGORICAL_COLUMNS},
        "metadata": {
            "schema_version": MODEL_C_SCHEMA_VERSION,
            "n_train_races": n_train_races,
            "n_train_rows": int(len(df_tr)),
            "first_train_session": ordered_sessions[0],
            "last_train_session": ordered_sessions[-1],
            "cutoff_race_idx": int(df_tr["race_idx"].max()),
            "decay_per_season": float(decay_per_season),
        },
    }


def predict_model_c(
    df_test: pd.DataFrame,
    bundle: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Run Two-Head Model C inference on lap-by-lap snapshots with dynamic grid bounds."""
    df_aligned = df_test.copy()
    for col, dtype in bundle["categorical_dtypes"].items():
        vals = df_aligned[col].astype("string")
        vals = vals.where(vals.isin(dtype.categories), pd.NA)
        df_aligned[col] = pd.Categorical(vals, dtype=dtype)

    h1_preds = predict_head1(df_aligned, bundle["head1"], features=bundle.get("head1_features"))
    for col in HEAD1_META_COLUMNS:
        df_aligned[col] = h1_preds[col].to_numpy()

    X2 = df_aligned[bundle["head2_features"]]
    snap_keys = make_snapshot_keys(df_aligned)
    race_prog = df_aligned["race_progress"].to_numpy(dtype=float)
    live_pos = df_aligned["lap_position"].to_numpy(dtype=float)
    max_grid = (
        np.maximum(df_aligned["field_size"].to_numpy(dtype=float), live_pos)
        if "field_size" in df_aligned.columns
        else np.maximum(20.0, live_pos)
    )

    rk = bundle["ranker"]
    w_base = float(rk.get("l1_weight", DEFAULT_L1_WEIGHT))
    raw_l1 = rk["l1_regressor"].predict(X2)
    pred_pos_cont = np.clip(live_pos + raw_l1, 1.0, max_grid)
    w_l1 = w_base + (1.0 - w_base) * (race_prog**2)

    s_l1 = -pred_pos_cont
    s_rk = rk["lambdarank"].predict(X2)
    rank_score = w_l1 * _zscore_per_snapshot(snap_keys, s_l1) + (1.0 - w_l1) * _zscore_per_snapshot(snap_keys, s_rk)
    pred_pos = _rank_scores_per_snapshot(snap_keys, rank_score)

    w_bundle = bundle["win_classifier"]
    win_logits = np.mean([m.predict(X2, raw_score=True) for m in w_bundle["models"]], axis=0)
    p_win = _softmax_per_snapshot(
        snap_keys,
        win_logits,
        temperature=float(w_bundle["temperature"]),
        race_progress=race_prog,
        decay_k=float(w_bundle.get("temperature_decay", 0.0)),
    )

    p_bundle = bundle["podium_classifier"]
    pod_logits = np.mean([m.predict(X2, raw_score=True) for m in p_bundle["models"]], axis=0)
    p_pod = _platt_podium_per_snapshot(
        snap_keys,
        pod_logits,
        slope=float(p_bundle["slope"]),
        intercept=float(p_bundle["intercept"]),
        race_progress=race_prog,
        slope_prog=float(p_bundle.get("slope_progress", 0.0)),
        intercept_prog=float(p_bundle.get("intercept_progress", 0.0)),
        p_win=p_win,
    )
    p_pod = enforce_podium_win_coherence(snap_keys, p_win, p_pod, target_sum=3.0)

    return {
        "pred_pos": pred_pos,
        "pred_pos_continuous": pred_pos_cont,
        "p_win": p_win,
        "p_pod": p_pod,
        "pred_will_pit_again": h1_preds["pred_will_pit_again"].to_numpy(),
        "pred_pit_within_3_laps": h1_preds["pred_pit_within_3_laps"].to_numpy(),
        "pred_laps_until_next_pit": h1_preds["pred_laps_until_next_pit"].to_numpy(),
    }


def _cutoff_cache_path(
    df_train: pd.DataFrame,
    cache_dir: Path,
    decay_per_season: float,
) -> Path:
    """Deterministic cutoff cache filename keyed by training cutoff, row/race counts, and feature schema."""
    ordered = df_train[["race_idx", "session_key"]].drop_duplicates().sort_values("race_idx")
    last_session = str(ordered["session_key"].iloc[-1])
    first_session = str(ordered["session_key"].iloc[0])
    sig_payload = "|".join(
        [
            MODEL_C_SCHEMA_VERSION,
            first_session,
            last_session,
            str(len(ordered)),
            str(len(df_train)),
            f"{decay_per_season:.4f}",
            ",".join(HEAD2_FEATURES),
        ]
    )
    short_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:10]
    safe_last = last_session.replace("/", "_")
    return Path(cache_dir) / f"model_c_{safe_last}_{short_hash}.joblib"


def _prune_bundle_cache(cache_dir: Path, max_cached: int | None) -> None:
    """Evict least-recently-used Model C cutoff bundles only when a positive ``max_cached`` cap is set."""
    if max_cached is None or max_cached <= 0 or not cache_dir.is_dir():
        return
    files = sorted(cache_dir.glob("model_c_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[max_cached:]:
        try:
            stale.unlink()
        except OSError:
            pass


def fit_or_load_model_c(
    df_train: pd.DataFrame,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
    use_cache: bool = True,
    retrain: bool = False,
    max_cached_bundles: int | None = DEFAULT_MAX_CACHED_BUNDLES,
) -> tuple[dict[str, Any], bool, Path]:
    """Load a cached Model C bundle for this exact training cutoff, or fit and cache a new one."""
    cache_path = _cutoff_cache_path(df_train, cache_dir=cache_dir, decay_per_season=decay_per_season)
    if use_cache and not retrain and cache_path.is_file():
        bundle = joblib.load(cache_path)
        if bundle.get("metadata", {}).get("schema_version") == MODEL_C_SCHEMA_VERSION:
            try:
                os.utime(cache_path, None)  # Refresh LRU timestamp
            except OSError:
                pass
            return bundle, True, cache_path

    bundle = fit_model_c(df_train, decay_per_season=decay_per_season)
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, cache_path)
        _prune_bundle_cache(Path(cache_dir), max_cached=max_cached_bundles)
    return bundle, False, cache_path
