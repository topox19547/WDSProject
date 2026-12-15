"""Two-head Multi-Task Model B: Head 1 (Pit-Stop Timing) -> Head 2 (Residual Position & Progress-Calibrated Probabilities)."""

from __future__ import annotations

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
from src.models.model_b.features import (
    CATEGORICAL_COLUMNS,
    HEAD1_FEATURES,
    HEAD1_LAPS_FEATURES,
    HEAD1_META_COLUMNS,
    HEAD2_FEATURES,
)

DEFAULT_BUNDLE_PATH = config.MODELS_DIR / "model_b_bundle.joblib"
RANDOM_STATE = 42
DEFAULT_DECAY = 0.25
DEFAULT_L1_WEIGHT = 0.65


def make_snapshot_keys(df: pd.DataFrame) -> pd.Series:
    """Create contiguous per-(session_key, lap_number) snapshot group keys."""
    return df["session_key"].astype(str) + "::L" + df["lap_number"].astype(str)


def compute_lap_sample_weights(df: pd.DataFrame, decay: float = DEFAULT_DECAY) -> np.ndarray:
    """Combine exponential season recency decay with inverse-race-length weighting so every race weighs equally."""
    max_y = int(df["year"].max())
    recency = np.exp(-decay * (max_y - df["year"].to_numpy(dtype=float)))
    race_rows = df.groupby("session_key")["lap_number"].transform("size").to_numpy(dtype=float)
    raw = recency / np.maximum(race_rows, 1.0)
    return raw / float(np.mean(raw))


def _contiguous_group_layout(group_keys: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return (starts, sizes) for already-contiguous groups."""
    keys = group_keys.to_numpy()
    if len(keys) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    changes = np.empty(len(keys), dtype=bool)
    changes[0] = True
    changes[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(changes)
    sizes = np.diff(np.append(starts, len(keys)))
    return starts, sizes


def _zscore_per_snapshot(snapshot_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Vectorized within-snapshot z-score standardization (handles arbitrary row ordering)."""
    keys = snapshot_keys.to_numpy()
    order = np.argsort(keys, kind="mergesort")
    s_ord = np.asarray(scores, dtype=float)[order]
    k_ord = keys[order]

    changes = np.empty(len(k_ord), dtype=bool)
    changes[0] = True
    changes[1:] = k_ord[1:] != k_ord[:-1]
    starts = np.flatnonzero(changes)
    sizes = np.diff(np.append(starts, len(k_ord)))

    sums = np.add.reduceat(s_ord, starts)
    means = np.repeat(sums / sizes, sizes)
    diff = s_ord - means
    var_sums = np.add.reduceat(diff * diff, starts)
    stds = np.repeat(np.sqrt(var_sums / sizes), sizes)
    z_ord = np.where(stds > 1e-9, diff / stds, 0.0)

    out = np.empty_like(z_ord)
    out[order] = z_ord
    return out


def _softmax_contiguous(
    starts: np.ndarray,
    sizes: np.ndarray,
    logits: np.ndarray,
    race_progress: np.ndarray,
    t0: float,
    k: float,
) -> np.ndarray:
    """Fast vectorized progress-dependent temperature-scaled softmax over already-contiguous snapshots."""
    temps = np.clip(float(t0) * np.exp(-float(k) * race_progress), 0.20, 4.0)
    z = logits / temps
    max_per = np.repeat(np.maximum.reduceat(z, starts), sizes)
    exp_z = np.exp(z - max_per)
    sum_per = np.repeat(np.add.reduceat(exp_z, starts), sizes)
    return exp_z / np.maximum(sum_per, 1e-12)


def _softmax_per_snapshot(
    snapshot_keys: pd.Series,
    logits: np.ndarray,
    temperature: float,
    race_progress: np.ndarray | None = None,
    decay_k: float = 0.0,
) -> np.ndarray:
    """Vectorized (optionally progress-dependent) per-snapshot softmax summing strictly to 1.0."""
    keys = snapshot_keys.to_numpy()
    order = np.argsort(keys, kind="mergesort")
    k_ord = keys[order]
    changes = np.empty(len(k_ord), dtype=bool)
    changes[0] = True
    changes[1:] = k_ord[1:] != k_ord[:-1]
    starts = np.flatnonzero(changes)
    sizes = np.diff(np.append(starts, len(k_ord)))

    prog_ord = (
        np.asarray(race_progress, dtype=float)[order]
        if race_progress is not None
        else np.zeros(len(k_ord), dtype=float)
    )
    p_ord = _softmax_contiguous(starts, sizes, np.asarray(logits, dtype=float)[order], prog_ord, temperature, decay_k)
    out = np.empty_like(p_ord)
    out[order] = p_ord
    return out


def _platt_podium_contiguous(
    starts: np.ndarray,
    sizes: np.ndarray,
    logits: np.ndarray,
    race_progress: np.ndarray,
    a0: float,
    a1: float,
    b0: float,
    b1: float,
    p_win: np.ndarray | None = None,
    target_sum: float = 3.0,
) -> np.ndarray:
    """Fast progress-dependent Platt scaling + capped normalization + P(Pod) >= P(Win) coherence."""
    slopes = np.clip(float(a0) + float(a1) * race_progress, 0.15, 5.0)
    intercepts = float(b0) + float(b1) * race_progress
    p = np.clip(expit(slopes * logits + intercepts), 1e-7, 1.0 - 1e-7)

    if p_win is not None:
        return enforce_podium_win_coherence_contiguous(starts, sizes, p_win, p, target_sum=target_sum)

    goals = np.minimum(float(target_sum), sizes.astype(float))
    fixed = np.zeros(len(p), dtype=bool)
    for _ in range(5):
        fixed_cnt = np.add.reduceat(fixed.astype(float), starts)
        rem_goal = np.maximum(goals - fixed_cnt, 0.0)
        free_p = np.where(fixed, 0.0, p)
        free_sum = np.add.reduceat(free_p, starts)
        scale = np.where(free_sum > 1e-12, rem_goal / np.maximum(free_sum, 1e-12), 0.0)
        p = np.where(fixed, 1.0, p * np.repeat(scale, sizes))
        over = (~fixed) & (p > 1.0)
        if not over.any():
            break
        p[over] = 1.0
        fixed[over] = True
    return np.clip(p, 0.0, 1.0)


def _platt_podium_per_snapshot(
    snapshot_keys: pd.Series,
    logits: np.ndarray,
    slope: float,
    intercept: float,
    race_progress: np.ndarray | None = None,
    slope_prog: float = 0.0,
    intercept_prog: float = 0.0,
    p_win: np.ndarray | None = None,
    target_sum: float = 3.0,
) -> np.ndarray:
    """Vectorized progress-dependent Platt podium probabilities with optional P(Pod) >= P(Win) coherence."""
    keys = snapshot_keys.to_numpy()
    order = np.argsort(keys, kind="mergesort")
    k_ord = keys[order]
    changes = np.empty(len(k_ord), dtype=bool)
    changes[0] = True
    changes[1:] = k_ord[1:] != k_ord[:-1]
    starts = np.flatnonzero(changes)
    sizes = np.diff(np.append(starts, len(k_ord)))

    prog_ord = (
        np.asarray(race_progress, dtype=float)[order]
        if race_progress is not None
        else np.zeros(len(k_ord), dtype=float)
    )
    p_win_ord = np.asarray(p_win, dtype=float)[order] if p_win is not None else None
    p_ord = _platt_podium_contiguous(
        starts,
        sizes,
        np.asarray(logits, dtype=float)[order],
        prog_ord,
        slope,
        slope_prog,
        intercept,
        intercept_prog,
        p_win=p_win_ord,
        target_sum=target_sum,
    )
    out = np.empty_like(p_ord)
    out[order] = p_ord
    return out


def _rank_scores_per_snapshot(snapshot_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Convert continuous rank scores into unique 1..N predicted positions within each lap snapshot."""
    temp = pd.DataFrame({"sk": snapshot_keys.to_numpy(), "score": scores})
    return temp.groupby("sk", sort=False)["score"].rank(ascending=False, method="first").astype(int).to_numpy()


def _fit_platt_binary(logits: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> tuple[float, float]:
    """Fit 2-parameter Platt calibration (slope, intercept) minimizing binary log-loss."""
    res = minimize(
        lambda ab: log_loss(
            y_true,
            np.clip(expit(ab[0] * logits + ab[1]), 1e-7, 1.0 - 1e-7),
            sample_weight=sample_weight,
        ),
        x0=[1.0, 0.0],
        bounds=[(0.15, 4.0), (-4.0, 4.0)],
    )
    return float(res.x[0]), float(res.x[1])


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


def _build_head2_ranker() -> LGBMRanker:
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
    """Fit 3-fold race-grouped Head 1 pit-stop models and return (head1_bundle, oof_meta_df)."""
    X = df_train[HEAD1_FEATURES]
    X_laps = df_train[HEAD1_LAPS_FEATURES]
    race_groups = df_train["session_key"]
    y_future = df_train["has_future_pit"].to_numpy(dtype=np.int32)
    y_pit3 = df_train["pit_within_3_laps"].to_numpy(dtype=np.int32)
    y_laps = df_train["laps_until_next_pit"].to_numpy(dtype=float)
    laps_rem = df_train["laps_remaining"].to_numpy(dtype=float)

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
        m_lu = _build_head1_regressor()
        m_lu.fit(X_laps.iloc[unc_tr], y_laps[unc_tr], sample_weight=weights[unc_tr])
        oof_laps[f_va] = np.clip(m_lu.predict(X_laps.iloc[f_va]), 0.5, np.maximum(laps_rem[f_va], 1.0))
        laps_models.append(m_lu)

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
    raw_laps = np.mean([m.predict(X_laps) for m in head1_bundle["laps_until_models"]], axis=0)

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


def fit_model_b(
    df_train: pd.DataFrame,
    decay: float = DEFAULT_DECAY,
) -> dict[str, Any]:
    """Fit Two-Head Model B with residual delta_pos regressor and progress-dependent coherent calibration."""
    df_tr = df_train.sort_values(["year", "round", "session_key", "lap_number", "lap_position"]).reset_index(drop=True)
    weights = compute_lap_sample_weights(df_tr, decay=decay)

    # 1. Fit Head 1 and generate leakage-free OOF pit meta-features for Head 2
    head1_bundle, oof_meta = fit_head1_and_oof(df_tr, weights=weights, n_splits=3)
    df_h2 = pd.concat([df_tr, oof_meta], axis=1)

    X2 = df_h2[HEAD2_FEATURES]
    race_groups = df_h2["session_key"]
    snap_keys = make_snapshot_keys(df_h2)
    snap_starts, snap_sizes = _contiguous_group_layout(snap_keys)
    race_prog = df_h2["race_progress"].to_numpy(dtype=float)

    y_pos = df_h2["final_position"].to_numpy(dtype=float)
    live_pos = df_h2["lap_position"].to_numpy(dtype=float)
    y_delta = y_pos - live_pos  # Residual target: naturally shrinks toward 0 as laps_remaining -> 0
    y_rel = np.maximum(0, 21 - y_pos.astype(int))
    y_win = df_h2["is_winner"].to_numpy(dtype=np.int32)
    y_pod = df_h2["is_podium"].to_numpy(dtype=np.int32)

    # 2. Head 2 Hybrid Ranker: Residual L1 regressor + snapshot-grouped LambdaRank
    l1_reg = _build_head2_position_regressor()
    l1_reg.fit(X2, y_delta, sample_weight=weights)

    lambdarank = _build_head2_ranker()
    lambdarank.fit(X2, y_rel, group=snap_sizes, sample_weight=weights)

    ranker_bundle: dict[str, Any] = {
        "l1_regressor": l1_reg,
        "lambdarank": lambdarank,
        "l1_weight": DEFAULT_L1_WEIGHT,
        "is_residual": True,
    }

    # 3. Head 2 Bagged 3-fold race-grouped Win & Podium Classifiers
    inner_cv = list(GroupKFold(n_splits=3).split(X2, y_win, groups=race_groups))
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

    # 4. Progress-dependent Win softmax calibration: T_win(p) = T0 * exp(-k * p)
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

    return {
        "head1": head1_bundle,
        "ranker": ranker_bundle,
        "win_classifier": win_bundle,
        "podium_classifier": pod_bundle,
        "head1_features": HEAD1_FEATURES,
        "head2_features": HEAD2_FEATURES,
        "categorical_dtypes": {c: df_tr[c].dtype for c in CATEGORICAL_COLUMNS},
    }


def predict_model_b(
    df_test: pd.DataFrame,
    bundle: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Run Two-Head Model B inference on lap-by-lap snapshots (any number of races or laps)."""
    df_aligned = df_test.copy()
    for col, dtype in bundle["categorical_dtypes"].items():
        df_aligned[col] = pd.Categorical(df_aligned[col].astype("string"), dtype=dtype)

    # Head 1: Pit-Stop Timing predictions
    h1_preds = predict_head1(df_aligned, bundle["head1"], features=bundle.get("head1_features"))
    for col in HEAD1_META_COLUMNS:
        df_aligned[col] = h1_preds[col].to_numpy()

    X2 = df_aligned[bundle["head2_features"]]
    snap_keys = make_snapshot_keys(df_aligned)
    race_prog = df_aligned["race_progress"].to_numpy(dtype=float)
    live_pos = df_aligned["lap_position"].to_numpy(dtype=float)

    # Head 2: Hybrid position ranking (residual L1 + LambdaRank with progress-adaptive weight)
    rk = bundle["ranker"]
    w_base = float(rk.get("l1_weight", DEFAULT_L1_WEIGHT))
    raw_l1 = rk["l1_regressor"].predict(X2)
    if rk.get("is_residual", False):
        pred_pos_cont = np.clip(live_pos + raw_l1, 1.0, 20.0)
        # Shift weight smoothly toward residual anchor in closing laps so late rankings don't drift
        w_l1 = w_base + (1.0 - w_base) * (race_prog ** 2)
    else:
        pred_pos_cont = raw_l1
        w_l1 = np.full(len(df_aligned), w_base, dtype=float)

    s_l1 = -pred_pos_cont
    s_rk = rk["lambdarank"].predict(X2)
    rank_score = w_l1 * _zscore_per_snapshot(snap_keys, s_l1) + (1.0 - w_l1) * _zscore_per_snapshot(snap_keys, s_rk)
    pred_pos = _rank_scores_per_snapshot(snap_keys, rank_score)

    # Head 2: Progress-dependent calibrated Win & Podium probabilities with P(Pod) >= P(Win)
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


def save_model_b_bundle(bundle: dict[str, Any], bundle_path: Path = DEFAULT_BUNDLE_PATH) -> None:
    """Serialize Model B bundle to disk."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path)


def load_model_b_bundle(bundle_path: Path | str = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load a serialized Model B bundle from disk."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Model B bundle not found at {path}.")
    return joblib.load(path)
