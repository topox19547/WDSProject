"""Train and evaluate Model A (Pre-Race Baseline) with 5-fold race-grouped CV."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold

DEFAULT_DATASET_PATH = Path("data/datasets/model_a_train_2018_2024.parquet")
DEFAULT_BUNDLE_PATH = Path("models/model_a_bundle.joblib")

FEATURE_COLUMNS = ["grid_position", "driver_id", "constructor_id", "circuit_key"]
CATEGORICAL_COLUMNS = ["driver_id", "constructor_id", "circuit_key"]
RANDOM_STATE = 42


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load Model A dataset and enforce categorical feature dtypes."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_parquet(dataset_path)
    for col in CATEGORICAL_COLUMNS:
        if not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")
    return df


def compute_group_sizes(session_keys: pd.Series) -> np.ndarray:
    """Compute contiguous race group sizes in exact row order for LGBMRanker."""
    return session_keys.groupby(session_keys, sort=False).size().to_numpy()


def rank_scores_to_positions(session_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Convert raw ranker scores into unique 1..N predicted positions within each race."""
    temp = pd.DataFrame({"session_key": session_keys.to_numpy(), "score": scores})
    positions = temp.groupby("session_key", sort=False)["score"].rank(ascending=False, method="first")
    return positions.astype(int).to_numpy()


def normalize_race_probabilities(
    session_keys: pd.Series,
    raw_probs: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Normalize probabilities per race to sum to target_sum while staying within [0, 1]."""
    probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-7, 1.0 - 1e-7)
    out = np.empty_like(probs)
    sk = session_keys.reset_index(drop=True)

    for _, idx in sk.groupby(sk, sort=False).groups.items():
        p = probs[idx].copy()
        goal = min(float(target_sum), float(len(p)))

        if goal <= 1.0 + 1e-9:
            total = p.sum()
            out[idx] = p / total if total > 0 else np.full(len(p), goal / len(p))
            continue

        # Iterative capped scaling so all probabilities remain <= 1.0 and sum to goal
        fixed = np.zeros(len(p), dtype=bool)
        for _ in range(len(p)):
            remaining_goal = goal - fixed.sum()
            free_sum = p[~fixed].sum()
            if free_sum <= 0:
                p[~fixed] = remaining_goal / (~fixed).sum()
                break
            p[~fixed] = p[~fixed] * (remaining_goal / free_sum)
            over = (~fixed) & (p > 1.0)
            if not over.any():
                break
            p[over] = 1.0
            fixed[over] = True

        out[idx] = np.clip(p, 0.0, 1.0)

    return out


def mean_per_race_spearman(
    session_keys: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Compute mean per-race Spearman rank correlation between predicted and actual positions."""
    df_eval = pd.DataFrame(
        {
            "session_key": session_keys.to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    corrs: list[float] = []
    for _, grp in df_eval.groupby("session_key", sort=False):
        rho, _ = spearmanr(grp["y_pred"], grp["y_true"])
        if pd.notna(rho):
            corrs.append(float(rho))
    return float(np.mean(corrs))


def build_ranker() -> LGBMRanker:
    """Create the configured LGBMRanker instance."""
    return LGBMRanker(
        objective="lambdarank",
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def build_calibrated_classifier(cv_splits: list[tuple[np.ndarray, np.ndarray]]) -> CalibratedClassifierCV:
    """Create a calibrated LGBMClassifier using precomputed race-grouped CV splits."""
    base_clf = LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return CalibratedClassifierCV(
        estimator=base_clf,
        method="sigmoid",
        cv=cv_splits,
    )


def run_cross_validation(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Run 5-fold GroupKFold CV grouped by session_key and return summary metrics."""
    X = df[FEATURE_COLUMNS]
    groups = df["session_key"]
    y_pos = df["final_position"].to_numpy()
    y_rel = np.maximum(0, 21 - y_pos)
    y_win = df["is_winner"].to_numpy()
    y_pod = df["is_podium"].to_numpy()

    gkf = GroupKFold(n_splits=5)

    oof_ranker_score = np.zeros(len(df), dtype=float)
    oof_win_lgbm = np.zeros(len(df), dtype=float)
    oof_pod_lgbm = np.zeros(len(df), dtype=float)
    oof_win_logreg = np.zeros(len(df), dtype=float)
    oof_pod_logreg = np.zeros(len(df), dtype=float)

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y_pos, groups=groups), start=1):
        train_sessions = set(groups.iloc[train_idx])
        val_sessions = set(groups.iloc[val_idx])
        if train_sessions & val_sessions:
            raise AssertionError(f"Fold {fold_idx} has session_key leakage!")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        train_groups = groups.iloc[train_idx]
        train_group_sizes = compute_group_sizes(train_groups)

        # 1. Leaderboard Ranker
        ranker = build_ranker()
        ranker.fit(X_train, y_rel[train_idx], group=train_group_sizes)
        oof_ranker_score[val_idx] = ranker.predict(X_val)

        # 2. Calibrated LGBM Win & Podium Classifiers
        inner_cv = list(GroupKFold(n_splits=3).split(X_train, y_win[train_idx], groups=train_groups))

        win_clf = build_calibrated_classifier(inner_cv)
        win_clf.fit(X_train, y_win[train_idx])
        oof_win_lgbm[val_idx] = win_clf.predict_proba(X_val)[:, 1]

        pod_clf = build_calibrated_classifier(inner_cv)
        pod_clf.fit(X_train, y_pod[train_idx])
        oof_pod_lgbm[val_idx] = pod_clf.predict_proba(X_val)[:, 1]

        # 3. Naive Grid-Only Logistic Regression Baseline
        X_grid_train = X_train[["grid_position"]]
        X_grid_val = X_val[["grid_position"]]

        win_lr = LogisticRegression(random_state=RANDOM_STATE)
        win_lr.fit(X_grid_train, y_win[train_idx])
        oof_win_logreg[val_idx] = win_lr.predict_proba(X_grid_val)[:, 1]

        pod_lr = LogisticRegression(random_state=RANDOM_STATE)
        pod_lr.fit(X_grid_train, y_pod[train_idx])
        oof_pod_logreg[val_idx] = pod_lr.predict_proba(X_grid_val)[:, 1]

    # Post-process OOF predictions per race
    oof_ranker_pos = rank_scores_to_positions(groups, oof_ranker_score)
    grid_baseline_pos = df["grid_position"].to_numpy()

    oof_win_lgbm_norm = normalize_race_probabilities(groups, oof_win_lgbm, target_sum=1.0)
    oof_pod_lgbm_norm = normalize_race_probabilities(groups, oof_pod_lgbm, target_sum=3.0)
    oof_win_lr_norm = normalize_race_probabilities(groups, oof_win_logreg, target_sum=1.0)
    oof_pod_lr_norm = normalize_race_probabilities(groups, oof_pod_logreg, target_sum=3.0)

    metrics = {
        "ranking": {
            "baseline_grid_spearman": mean_per_race_spearman(groups, y_pos, grid_baseline_pos),
            "baseline_grid_mae": float(mean_absolute_error(y_pos, grid_baseline_pos)),
            "lgbm_ranker_spearman": mean_per_race_spearman(groups, y_pos, oof_ranker_pos),
            "lgbm_ranker_mae": float(mean_absolute_error(y_pos, oof_ranker_pos)),
        },
        "win": {
            "logreg_brier": float(brier_score_loss(y_win, oof_win_lr_norm)),
            "logreg_logloss": float(log_loss(y_win, oof_win_lr_norm)),
            "lgbm_brier": float(brier_score_loss(y_win, oof_win_lgbm_norm)),
            "lgbm_logloss": float(log_loss(y_win, oof_win_lgbm_norm)),
        },
        "podium": {
            "logreg_brier": float(brier_score_loss(y_pod, oof_pod_lr_norm)),
            "logreg_logloss": float(log_loss(y_pod, oof_pod_lr_norm)),
            "lgbm_brier": float(brier_score_loss(y_pod, oof_pod_lgbm_norm)),
            "lgbm_logloss": float(log_loss(y_pod, oof_pod_lgbm_norm)),
        },
    }
    return metrics


def print_metrics_table(metrics: dict[str, dict[str, float]]) -> None:
    """Print formatted 5-fold race-grouped CV summary tables."""
    r = metrics["ranking"]
    w = metrics["win"]
    p = metrics["podium"]

    print("\n=== Model A 5-Fold Race-Grouped CV Results (2018-2024) ===")
    print("\n1) Finishing Order Ranking")
    print(f"{'Model':<32} {'Spearman rho':>14} {'Position MAE':>14}")
    print("-" * 62)
    print(f"{'Baseline 0 (grid_position)':<32} {r['baseline_grid_spearman']:>14.4f} {r['baseline_grid_mae']:>14.4f}")
    print(f"{'Model A (LGBMRanker)':<32} {r['lgbm_ranker_spearman']:>14.4f} {r['lgbm_ranker_mae']:>14.4f}")

    print("\n2) Win Probability (normalized sum=1.0 per race)")
    print(f"{'Model':<32} {'Brier Score':>14} {'Log-Loss':>14}")
    print("-" * 62)
    print(f"{'Baseline (Grid LogReg)':<32} {w['logreg_brier']:>14.4f} {w['logreg_logloss']:>14.4f}")
    print(f"{'Model A (Calibrated LGBM)':<32} {w['lgbm_brier']:>14.4f} {w['lgbm_logloss']:>14.4f}")

    print("\n3) Podium Probability (normalized sum=3.0 per race)")
    print(f"{'Model':<32} {'Brier Score':>14} {'Log-Loss':>14}")
    print("-" * 62)
    print(f"{'Baseline (Grid LogReg)':<32} {p['logreg_brier']:>14.4f} {p['logreg_logloss']:>14.4f}")
    print(f"{'Model A (Calibrated LGBM)':<32} {p['lgbm_brier']:>14.4f} {p['lgbm_logloss']:>14.4f}")


def fit_and_save_bundle(df: pd.DataFrame, bundle_path: Path, metrics: dict[str, dict[str, float]]) -> None:
    """Fit final Model A estimators on 100% of 2018-2024 data and serialize bundle."""
    X = df[FEATURE_COLUMNS]
    groups = df["session_key"]
    group_sizes = compute_group_sizes(groups)
    y_rel = np.maximum(0, 21 - df["final_position"].to_numpy())
    y_win = df["is_winner"].to_numpy()
    y_pod = df["is_podium"].to_numpy()

    final_ranker = build_ranker()
    final_ranker.fit(X, y_rel, group=group_sizes)

    inner_cv = list(GroupKFold(n_splits=3).split(X, y_win, groups=groups))

    final_win_clf = build_calibrated_classifier(inner_cv)
    final_win_clf.fit(X, y_win)

    final_pod_clf = build_calibrated_classifier(inner_cv)
    final_pod_clf.fit(X, y_pod)

    categorical_dtypes = {col: df[col].dtype for col in CATEGORICAL_COLUMNS}

    bundle = {
        "ranker": final_ranker,
        "win_classifier": final_win_clf,
        "podium_classifier": final_pod_clf,
        "features": FEATURE_COLUMNS,
        "categorical_dtypes": categorical_dtypes,
        "cv_metrics": metrics,
        "n_races": int(groups.nunique()),
        "n_rows": int(len(df)),
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path)
    print(f"\nSaved Model A bundle to: {bundle_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Model A (Pre-Race Baseline).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Input dataset parquet path.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH, help="Output joblib bundle path.")
    args = parser.parse_args()

    df = load_dataset(args.dataset)
    print(f"Loaded {len(df)} rows across {df['session_key'].nunique()} races from {args.dataset}")

    metrics = run_cross_validation(df)
    print_metrics_table(metrics)
    fit_and_save_bundle(df, args.bundle, metrics)


if __name__ == "__main__":
    main()
