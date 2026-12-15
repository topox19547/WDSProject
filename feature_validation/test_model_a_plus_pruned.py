"""Compare Full Model A+ vs pruned feature sets on Walk-Forward CV (2021-2024) and 2025/2026 test sets."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR, compute_race_metrics
from feature_validation.validate_model_a_plus import (
    fit_plus_subset,
    predict_plus_subset,
    run_model_a_plus_walk_forward,
)
from src import config
from src.models.common import align_categories, normalize_race_probabilities
from src.models.model_a_plus.features import (
    BASE_FEATURES,
    CATEGORICAL_COLUMNS,
    DEFAULT_RAW_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_eval_year_dataset,
    build_or_load_train_dataset,
)
from src.models.model_a_plus.model import RANDOM_STATE

DROP_CANDIDATES = [
    "drv_season_pos",
    "grid_penalty_delta",
    "con_roll8_pos",
    "constructor_id",
    "drv_roll5_pos",
]

SLIGHTLY_HARMFUL = [
    "driver_id",
    "con_roll3_pos",
    "drv_roll5_grid_gain",
    "drv_roll10_pos",
]

VARIANTS: list[tuple[str, list[str]]] = [
    ("Full Model A+ (22 feats)", list(BASE_FEATURES)),
    ("Pruned: -Drop Only (17 feats)", [f for f in BASE_FEATURES if f not in DROP_CANDIDATES]),
    (
        "Pruned: -Drop & -Review (13 feats)",
        [f for f in BASE_FEATURES if f not in DROP_CANDIDATES and f not in SLIGHTLY_HARMFUL],
    ),
]


def _eval_grid_baseline(df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict[str, float]:
    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_podium"])
    p_win = normalize_race_probabilities(
        df_test["session_key"], win_lr.predict_proba(df_test[["grid_position"]])[:, 1], 1.0
    )
    p_pod = normalize_race_probabilities(
        df_test["session_key"], pod_lr.predict_proba(df_test[["grid_position"]])[:, 1], 3.0
    )
    return compute_race_metrics(df_test, df_test["grid_position"].to_numpy(), p_win, p_pod)


def _print_section(title: str, rows: list[tuple[str, dict[str, float]]], ref_metrics: dict[str, float]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Model Variant':<36} | {'rho (Δ)':>15} | {'MAE (Δ)':>15} | "
        f"{'WinLL (Δ)':>16} | {'PodLL (Δ)':>16} | {'W-Top1':>7} | {'Pod-3':>7}"
    )
    print("-" * 130)
    for label, m in rows:
        if label.startswith("Full Model A+"):
            print(
                f"{label:<36} | {m['rho']:>7.4f} (  ref) | {m['mae']:>7.4f} (  ref) | "
                f"{m['win_ll']:>7.4f} (   ref) | {m['pod_ll']:>7.4f} (   ref) | "
                f"{m['top1_acc']:>6.1%} | {m['pod_acc']:>6.1%}"
            )
        else:
            print(
                f"{label:<36} | {m['rho']:>7.4f} ({m['rho']-ref_metrics['rho']:>+6.4f}) | "
                f"{m['mae']:>7.4f} ({m['mae']-ref_metrics['mae']:>+6.4f}) | "
                f"{m['win_ll']:>7.4f} ({m['win_ll']-ref_metrics['win_ll']:>+7.4f}) | "
                f"{m['pod_ll']:>7.4f} ({m['pod_ll']-ref_metrics['pod_ll']:>+7.4f}) | "
                f"{m['top1_acc']:>6.1%} | {m['pod_acc']:>6.1%}"
            )


def main() -> None:
    df_train = build_or_load_train_dataset(DEFAULT_RAW_DIR, DEFAULT_TRAIN_CACHE_PATH)
    eval_dfs: dict[int, pd.DataFrame] = {}
    for yr in config.EVAL_YEARS:
        eval_dfs[yr] = build_eval_year_dataset(DEFAULT_RAW_DIR, yr)
        print(f"Loaded {yr} test set: {len(eval_dfs[yr])} rows across {eval_dfs[yr]['session_key'].nunique()} races")

    # 1. Walk-Forward CV (2021-2024)
    wf_rows: list[tuple[str, dict[str, float]]] = []
    for label, feats in VARIANTS:
        m = run_model_a_plus_walk_forward(df_train, feats, start_val_year=config.WALK_FORWARD_START_YEAR)
        wf_rows.append((label, m))
    _print_section("Walk-Forward CV (2021-2024, 90 races)", wf_rows, wf_rows[0][1])

    # 2. Fit each variant on 2018-2024 and evaluate on 2025, 2026, and pooled 2025+2026
    fitted: dict[str, tuple[list[str], Any, dict[str, pd.CategoricalDtype]]] = {}
    for label, feats in VARIANTS:
        df_tr = df_train.copy()
        cat_cols = [c for c in CATEGORICAL_COLUMNS if c in feats]
        for c in cat_cols:
            df_tr[c] = df_tr[c].astype("category")
        models = fit_plus_subset(df_tr, feats)
        cat_dtypes = {c: df_tr[c].dtype for c in cat_cols}
        fitted[label] = (feats, models, cat_dtypes)

    csv_records: list[dict[str, Any]] = []
    for label, m in wf_rows:
        csv_records.append({"split": "WF_2021_2024", "variant": label, **m})

    for yr in list(config.EVAL_YEARS) + ["pooled"]:
        if yr == "pooled":
            df_te_raw = pd.concat(list(eval_dfs.values()), ignore_index=True)
            title = f"Out-of-Sample Pooled 2025-2026 ({df_te_raw['session_key'].nunique()} races)"
            split_name = "TEST_2025_2026"
        else:
            df_te_raw = eval_dfs[yr]
            title = f"Out-of-Sample {yr} Season ({df_te_raw['session_key'].nunique()} races)"
            split_name = f"TEST_{yr}"

        rows: list[tuple[str, dict[str, float]]] = []
        for label, _ in VARIANTS:
            feats, models, cat_dtypes = fitted[label]
            df_te = align_categories(df_te_raw, cat_dtypes)
            pred_pos, p_win, p_pod = predict_plus_subset(df_te, feats, models)
            m = compute_race_metrics(df_te, pred_pos, p_win, p_pod)
            rows.append((label, m))
            csv_records.append({"split": split_name, "variant": label, **m})

        base_m = _eval_grid_baseline(df_train, df_te_raw)
        rows.append(("Baseline (Grid / LogReg)", base_m))
        csv_records.append({"split": split_name, "variant": "Baseline (Grid / LogReg)", **base_m})

        _print_section(title, rows, rows[0][1])

    out_csv = RESULTS_DIR / "model_a_plus_pruned_test.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_records).to_csv(out_csv, index=False)
    print(f"\nSaved comparison CSV to: {out_csv}")


if __name__ == "__main__":
    main()
