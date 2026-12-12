"""Hybrid ranker, per-race calibrated classifiers, fitting, and inference for Model A+."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.common import (
    compute_group_sizes,
    enforce_podium_win_coherence,
    merge_p1_with_ranker,
    normalize_race_probabilities,
    rank_scores_to_positions,
)
from src.models.model_a_plus.features import BASE_FEATURES, CATEGORICAL_COLUMNS

DEFAULT_BUNDLE_PATH = config.MODELS_DIR / "model_a_plus_bundle.joblib"
RANDOM_STATE = 42
DEFAULT_DECAY = 0.35
DEFAULT_BLEND_ALPHA = 0.10
DEFAULT_L1_WEIGHT = 0.65


def compute_time_weights(years: pd.Series, decay: float = DEFAULT_DECAY) -> np.ndarray:
    """Compute exponential recency weights emphasizing recent seasons."""
    max_y = int(years.max())
    return np.exp(-decay * (max_y - years.to_numpy(dtype=float)))


def _zscore_per_race(session_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Standardize scores within each race to zero mean and unit variance."""
    out = np.empty_like(scores, dtype=float)
    sk = session_keys.reset_index(drop=True)
    for _, idx in sk.groupby(sk, sort=False).groups.items():
        vals = scores[idx]
        sd = float(np.std(vals))
        out[idx] = (vals - float(np.mean(vals))) / sd if sd > 1e-9 else 0.0
    return out


def _softmax_per_race(session_keys: pd.Series, logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature-scaled softmax within each race so win probabilities sum strictly to 1.0."""
    out = np.empty_like(logits, dtype=float)
    sk = session_keys.reset_index(drop=True)
    for _, idx in sk.groupby(sk, sort=False).groups.items():
        z = logits[idx] / temperature
        z = z - np.max(z)
        exp_z = np.exp(z)
        out[idx] = exp_z / exp_z.sum()
    return out


def _platt_podium_per_race(session_keys: pd.Series, logits: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Apply Platt log-odds scaling and per-race capped normalization (sum=3.0) for podium probabilities."""
    raw = expit(slope * logits + intercept)
    return normalize_race_probabilities(session_keys, raw, target_sum=3.0)


def build_plus_ranker() -> LGBMRanker:
    return LGBMRanker(
        objective="lambdarank",
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def build_plus_position_regressor() -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def build_plus_base_classifier() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=180,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def fit_plus_models(
    df_train: pd.DataFrame,
    decay: float = DEFAULT_DECAY,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], LogisticRegression, LogisticRegression]:
    """Fit Model A+ hybrid ranker, bagged per-race calibrated win/podium classifiers, and Grid LogReg anchors."""
    X = df_train[BASE_FEATURES]
    groups = df_train["session_key"]
    group_sizes = compute_group_sizes(groups)
    weights = compute_time_weights(df_train["year"], decay=decay)

    y_pos = df_train["final_position"].to_numpy()
    y_rel = np.maximum(0, 21 - y_pos)
    y_win = df_train["is_winner"].to_numpy()
    y_pod = df_train["is_podium"].to_numpy()

    # 1. Hybrid ranker: L1 expected-position regressor (full-grid MAE/rho) + LambdaRank (top-end precision)
    l1_reg = build_plus_position_regressor()
    l1_reg.fit(X, y_pos, sample_weight=weights)

    lambdarank = build_plus_ranker()
    lambdarank.fit(X, y_rel, group=group_sizes, sample_weight=weights)

    ranker_bundle: dict[str, Any] = {
        "l1_regressor": l1_reg,
        "lambdarank": lambdarank,
        "l1_weight": DEFAULT_L1_WEIGHT,
    }

    # 2. Bagged 3-fold race-grouped classifiers + exact per-race OOF logit calibration
    inner_cv = list(GroupKFold(n_splits=3).split(X, y_win, groups=groups))
    oof_win_logits = np.zeros(len(df_train), dtype=float)
    oof_pod_logits = np.zeros(len(df_train), dtype=float)
    win_models: list[LGBMClassifier] = []
    pod_models: list[LGBMClassifier] = []

    for f_tr, f_va in inner_cv:
        mw = build_plus_base_classifier()
        mw.fit(X.iloc[f_tr], y_win[f_tr], sample_weight=weights[f_tr])
        oof_win_logits[f_va] = mw.predict(X.iloc[f_va], raw_score=True)
        win_models.append(mw)

        mp = build_plus_base_classifier()
        mp.fit(X.iloc[f_tr], y_pod[f_tr], sample_weight=weights[f_tr])
        oof_pod_logits[f_va] = mp.predict(X.iloc[f_va], raw_score=True)
        pod_models.append(mp)

    # Fit scalar softmax temperature T_win minimizing exact per-race win Log-Loss on OOF logits
    win_opt = minimize_scalar(
        lambda t: log_loss(y_win, np.clip(_softmax_per_race(groups, oof_win_logits, t), 1e-7, 1.0 - 1e-7)),
        bounds=(0.25, 3.0),
        method="bounded",
    )
    win_bundle: dict[str, Any] = {
        "models": win_models,
        "temperature": float(win_opt.x),
        "mode": "softmax",
    }

    # Fit (slope, intercept) minimizing exact per-race podium Log-Loss on OOF logits
    pod_opt = minimize(
        lambda ab: log_loss(
            y_pod,
            np.clip(_platt_podium_per_race(groups, oof_pod_logits, ab[0], ab[1]), 1e-7, 1.0 - 1e-7),
        ),
        x0=[1.0, 0.0],
        bounds=[(0.2, 3.0), (-3.0, 3.0)],
    )
    pod_bundle: dict[str, Any] = {
        "models": pod_models,
        "slope": float(pod_opt.x[0]),
        "intercept": float(pod_opt.x[1]),
        "mode": "platt_per_race",
    }

    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_win)
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_pod)
    return ranker_bundle, win_bundle, pod_bundle, win_lr, pod_lr


def predict_plus(
    df_test: pd.DataFrame,
    models: tuple[Any, Any, Any, LogisticRegression, LogisticRegression],
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict finishing positions and calibrated per-race win/podium probabilities."""
    ranker, win_clf, pod_clf, win_lr, pod_lr = models
    X = df_test[BASE_FEATURES]
    groups = df_test["session_key"]

    # 1. Ranking scores (supports both v2 hybrid dict and legacy single LGBMRanker)
    if isinstance(ranker, dict) and "l1_regressor" in ranker:
        w_l1 = float(ranker.get("l1_weight", DEFAULT_L1_WEIGHT))
        s_l1 = -ranker["l1_regressor"].predict(X)
        s_rk = ranker["lambdarank"].predict(X)
        rank_score = w_l1 * _zscore_per_race(groups, s_l1) + (1.0 - w_l1) * _zscore_per_race(groups, s_rk)
    else:
        rank_score = ranker.predict(X)
    pred_pos = rank_scores_to_positions(groups, rank_score)

    # 2. Win probabilities (per-race temperature-scaled softmax + light Grid LogReg anchor)
    if isinstance(win_clf, dict) and "models" in win_clf:
        win_logits = np.mean([m.predict(X, raw_score=True) for m in win_clf["models"]], axis=0)
        p_win_lgbm = _softmax_per_race(groups, win_logits, float(win_clf["temperature"]))
    else:
        p_win_lgbm = normalize_race_probabilities(groups, win_clf.predict_proba(X)[:, 1], target_sum=1.0)
    p_win_lr = normalize_race_probabilities(
        groups, win_lr.predict_proba(X[["grid_position"]])[:, 1], target_sum=1.0
    )
    p_win = normalize_race_probabilities(
        groups, (1.0 - blend_alpha) * p_win_lgbm + blend_alpha * p_win_lr, target_sum=1.0
    )

    # 3. Podium probabilities (per-race Platt log-odds scaling + light Grid LogReg anchor)
    if isinstance(pod_clf, dict) and "models" in pod_clf:
        pod_logits = np.mean([m.predict(X, raw_score=True) for m in pod_clf["models"]], axis=0)
        p_pod_lgbm = _platt_podium_per_race(groups, pod_logits, float(pod_clf["slope"]), float(pod_clf["intercept"]))
    else:
        p_pod_lgbm = normalize_race_probabilities(groups, pod_clf.predict_proba(X)[:, 1], target_sum=3.0)
    p_pod_lr = normalize_race_probabilities(
        groups, pod_lr.predict_proba(X[["grid_position"]])[:, 1], target_sum=3.0
    )
    p_pod = normalize_race_probabilities(
        groups, (1.0 - blend_alpha) * p_pod_lgbm + blend_alpha * p_pod_lr, target_sum=3.0
    )
    p_pod = enforce_podium_win_coherence(groups, p_win, p_pod, target_sum=3.0)

    # 4. Merge P1 from calibrated P(Win) with hybrid ranker order for P2..N
    pred_pos = merge_p1_with_ranker(groups, pred_pos, p_win)

    return pred_pos, p_win, p_pod


def save_plus_bundle(
    df_train: pd.DataFrame,
    models: tuple[dict[str, Any], dict[str, Any], dict[str, Any], LogisticRegression, LogisticRegression],
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
) -> Path:
    """Serialize fitted Model A+ bundle to disk."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ranker": models[0],
            "win_classifier": models[1],
            "podium_classifier": models[2],
            "win_logreg_anchor": models[3],
            "pod_logreg_anchor": models[4],
            "features": BASE_FEATURES,
            "categorical_dtypes": {c: df_train[c].dtype for c in CATEGORICAL_COLUMNS},
            "blend_alpha": blend_alpha,
        },
        bundle_path,
    )
    return bundle_path
