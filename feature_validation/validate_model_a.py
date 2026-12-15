"""Walk-Forward CV Leave-One-Feature-Out (LOFO) validation for Model A."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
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
    normalize_race_probabilities,
    rank_scores_to_positions,
)
from src.models.model_a.train import (
    CATEGORICAL_COLUMNS,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    build_calibrated_classifier,
    build_ranker,
    load_dataset,
)


def run_model_a_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    seed: int = 42,
) -> dict[str, float]:
    """Run expanding-window Walk-Forward CV for Model A with a given feature subset."""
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

        X_tr = df_tr[feature_cols]
        X_va = df_va[feature_cols]
        tr_groups = df_tr["session_key"]
        va_groups = df_va["session_key"]

        y_pos_tr = df_tr["final_position"].to_numpy()
        y_rel_tr = np.maximum(0, 21 - y_pos_tr)
        y_win_tr = df_tr["is_winner"].to_numpy()
        y_pod_tr = df_tr["is_podium"].to_numpy()

        # 1. Ranker
        ranker = build_ranker()
        ranker.set_params(random_state=seed, n_jobs=1)
        ranker.fit(X_tr, y_rel_tr, group=compute_group_sizes(tr_groups))
        scores = ranker.predict(X_va)
        pred_pos = rank_scores_to_positions(va_groups, scores)

        # 2. Calibrated Win & Podium classifiers
        inner_cv = list(GroupKFold(n_splits=3).split(X_tr, y_win_tr, groups=tr_groups))
        win_clf = build_calibrated_classifier(inner_cv)
        win_clf.set_params(estimator__random_state=seed, estimator__n_jobs=1)
        win_clf.fit(X_tr, y_win_tr)
        raw_win = win_clf.predict_proba(X_va)[:, 1]

        pod_clf = build_calibrated_classifier(inner_cv)
        pod_clf.set_params(estimator__random_state=seed, estimator__n_jobs=1)
        pod_clf.fit(X_tr, y_pod_tr)
        raw_pod = pod_clf.predict_proba(X_va)[:, 1]

        p_win = normalize_race_probabilities(va_groups, raw_win, target_sum=1.0)
        p_pod = enforce_podium_win_coherence(
            va_groups,
            p_win,
            normalize_race_probabilities(va_groups, raw_pod, target_sum=3.0),
            target_sum=3.0,
        )

        val_frames.append(df_va)
        oof_pos_list.append(pred_pos)
        oof_win_list.append(p_win)
        oof_pod_list.append(p_pod)

    df_all_val = pd.concat(val_frames, ignore_index=True)
    return compute_race_metrics(
        df_all_val,
        np.concatenate(oof_pos_list),
        np.concatenate(oof_win_list),
        np.concatenate(oof_pod_list),
    )


def validate_model_a(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    start_val_year: int = config.WALK_FORWARD_START_YEAR,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Run full Model A Walk-Forward CV and Leave-One-Feature-Out ablation for every feature."""
    t0 = time.time()
    df = load_dataset(dataset_path)
    sort_cols = [c for c in ("year", "round", "session_key", "final_position") if c in df.columns]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)

    print(
        f"[Model A] Loaded {len(df)} rows across {df['session_key'].nunique()} races. "
        f"Walk-Forward years: {val_years}"
    )

    full_metrics = run_model_a_walk_forward(df, FEATURE_COLUMNS, start_val_year=start_val_year)
    print(
        f"[Model A] FULL MODEL ({len(FEATURE_COLUMNS)} features): "
        f"rho={full_metrics['rho']:.4f}, MAE={full_metrics['mae']:.4f}, "
        f"WinLL={full_metrics['win_ll']:.4f}, PodLL={full_metrics['pod_ll']:.4f}"
    )

    ablation_results: list[dict[str, Any]] = []
    for feat in FEATURE_COLUMNS:
        subset = [c for c in FEATURE_COLUMNS if c != feat]
        m = run_model_a_walk_forward(df, subset, start_val_year=start_val_year)
        ablation_results.append(
            {
                "removed_feature": feat,
                "feature_group": "categorical" if feat in CATEGORICAL_COLUMNS else "numeric",
                "metrics": m,
            }
        )
        print(
            f"  [-] Removed {feat:<20} -> rho={m['rho']:.4f} ({m['rho']-full_metrics['rho']:+.4f}), "
            f"MAE={m['mae']:.4f} ({m['mae']-full_metrics['mae']:+.4f}), "
            f"WinLL={m['win_ll']:.4f} ({m['win_ll']-full_metrics['win_ll']:+.4f}), "
            f"PodLL={m['pod_ll']:.4f} ({m['pod_ll']-full_metrics['pod_ll']:+.4f})"
        )

    comp_df = build_lofo_comparison_df(full_metrics, ablation_results)
    elapsed = time.time() - t0
    metadata = {
        "model": "Model A",
        "validation_method": "Expanding-Window Walk-Forward CV",
        "val_years": val_years,
        "n_features": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "elapsed_seconds": round(elapsed, 2),
    }
    csv_path, _ = save_results("model_a", comp_df, metadata, results_dir=results_dir)
    print_lofo_table(f"Model A Walk-Forward LOFO Validation ({val_years[0]}-{val_years[-1]})", comp_df)
    print(f"\nSaved Model A results to: {csv_path} ({elapsed:.1f}s)")
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward LOFO feature validation for Model A.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--start-val-year", type=int, default=config.WALK_FORWARD_START_YEAR)
    args = parser.parse_args()
    validate_model_a(args.dataset, start_val_year=args.start_val_year)


if __name__ == "__main__":
    main()
