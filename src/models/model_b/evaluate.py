"""Walk-Forward Temporal CV and out-of-sample evaluation for Model B."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.model_b.features import (
    DEFAULT_API_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_PRIORS_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_or_load_eval_year_dataset,
    build_or_load_train_dataset,
)
from src.models.model_b.model import (
    DEFAULT_BUNDLE_PATH,
    _platt_podium_per_snapshot,
    _softmax_per_snapshot,
    fit_model_b,
    load_model_b_bundle,
    make_snapshot_keys,
    predict_model_b,
)


def _mean_per_snapshot_spearman(snap_keys: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    df_s = pd.DataFrame({"sk": snap_keys.to_numpy(), "y": y_true, "p": y_pred})
    corrs: list[float] = []
    for _, grp in df_s.groupby("sk", sort=False):
        if grp["y"].nunique() > 1 and grp["p"].nunique() > 1:
            rho, _ = spearmanr(grp["p"], grp["y"])
            if pd.notna(rho):
                corrs.append(float(rho))
    return float(np.mean(corrs)) if corrs else float("nan")


def _snapshot_metrics(df_eval: pd.DataFrame, pred_pos: np.ndarray, p_win: np.ndarray, p_pod: np.ndarray) -> dict[str, float]:
    snap_keys = make_snapshot_keys(df_eval)
    y_pos = df_eval["final_position"].to_numpy()
    y_win = df_eval["is_winner"].to_numpy()
    y_pod = df_eval["is_podium"].to_numpy()

    n_snaps = int(snap_keys.nunique())
    top1 = int(((pred_pos == 1) & (y_pos == 1)).sum())
    pod_hits = int(((pred_pos <= 3) & (y_pos <= 3)).sum())

    return {
        "n_snaps": n_snaps,
        "rho": _mean_per_snapshot_spearman(snap_keys, y_pos, pred_pos),
        "mae": float(mean_absolute_error(y_pos, pred_pos)),
        "win_brier": float(brier_score_loss(y_win, p_win)),
        "win_ll": float(log_loss(y_win, np.clip(p_win, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "pod_brier": float(brier_score_loss(y_pod, p_pod)),
        "pod_ll": float(log_loss(y_pod, np.clip(p_pod, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "top1_acc": top1 / max(n_snaps, 1),
        "pod_acc": pod_hits / max(n_snaps * 3, 1),
    }


def _print_head2_row(label: str, m: dict[str, float]) -> None:
    print(
        f"{label:<36} | rho={m['rho']:.4f} | MAE={m['mae']:.4f} | "
        f"Win Brier={m['win_brier']:.4f} LL={m['win_ll']:.4f} | "
        f"Pod Brier={m['pod_brier']:.4f} LL={m['pod_ll']:.4f} | "
        f"W={m['top1_acc']:.1%} Pod={m['pod_acc']:.1%}"
    )


def run_walk_forward_cv(df_18_24: pd.DataFrame, start_val_year: int = 2021) -> pd.DataFrame:
    """Run expanding-window Temporal Walk-Forward CV across seasons and report Head 1 & Head 2 metrics."""
    val_years = sorted(y for y in df_18_24["year"].unique() if y >= start_val_year)
    eval_frames: list[pd.DataFrame] = []

    print(f"\n=== Model B Temporal Walk-Forward CV ({val_years[0]}-{val_years[-1]}) ===")
    for val_year in val_years:
        df_tr = df_18_24.loc[df_18_24["year"] < val_year].reset_index(drop=True)
        df_va = df_18_24.loc[df_18_24["year"] == val_year].reset_index(drop=True)

        bundle = fit_model_b(df_tr)
        preds = predict_model_b(df_va, bundle)

        # Live-position-only logistic baseline fitted strictly on df_tr
        snap_va = make_snapshot_keys(df_va)
        win_lr = LogisticRegression(random_state=42).fit(df_tr[["lap_position", "race_progress"]], df_tr["is_winner"])
        pod_lr = LogisticRegression(random_state=42).fit(df_tr[["lap_position", "race_progress"]], df_tr["is_podium"])
        p_win_live = _softmax_per_snapshot(
            snap_va, win_lr.decision_function(df_va[["lap_position", "race_progress"]]), temperature=1.0
        )
        p_pod_live = _platt_podium_per_snapshot(
            snap_va,
            pod_lr.decision_function(df_va[["lap_position", "race_progress"]]),
            1.0,
            0.0,
            p_win=p_win_live,
        )

        out = df_va[
            [
                "session_key",
                "year",
                "round",
                "driver_id",
                "lap_number",
                "race_progress",
                "grid_position",
                "lap_position",
                "final_position",
                "is_winner",
                "is_podium",
                "has_future_pit",
                "pit_within_3_laps",
                "laps_until_next_pit",
            ]
        ].copy()
        for k, v in preds.items():
            out[k] = v
        out["p_win_live_base"] = p_win_live
        out["p_pod_live_base"] = p_pod_live

        m_yr = _snapshot_metrics(out, out["pred_pos"].to_numpy(), out["p_win"].to_numpy(), out["p_pod"].to_numpy())
        _print_head2_row(f"  Walk-Forward {val_year} Model B", m_yr)
        eval_frames.append(out)

    df_all = pd.concat(eval_frames, ignore_index=True)
    _print_head1_and_head2_report(df_all, title_suffix=f"{val_years[0]}-{val_years[-1]} Walk-Forward")
    return df_all


def _print_head1_and_head2_report(
    df_all: pd.DataFrame,
    title_suffix: str,
    model_a_plus_metrics: dict[str, float] | None = None,
) -> None:
    """Print Head 1, Head 2 overall, coherence check, and race-progress stratified evaluation."""
    # --- Head 1 Summary (Pit-Stop Timing) ---
    print(f"\n--- Head 1: Pit-Stop Timing Metrics ({title_suffix}) ---")
    y_fut = df_all["has_future_pit"].to_numpy()
    p_fut = df_all["pred_will_pit_again"].to_numpy()
    y_p3 = df_all["pit_within_3_laps"].to_numpy()
    p_p3 = df_all["pred_pit_within_3_laps"].to_numpy()
    unc = (y_fut == 1) & df_all["laps_until_next_pit"].notna().to_numpy()
    lu_mae = mean_absolute_error(df_all.loc[unc, "laps_until_next_pit"], df_all.loc[unc, "pred_laps_until_next_pit"])
    print(
        f"  will_pit_again    : AUC={roc_auc_score(y_fut, p_fut):.4f} | "
        f"Brier={brier_score_loss(y_fut, p_fut):.4f} | Log-Loss={log_loss(y_fut, np.clip(p_fut, 1e-7, 1-1e-7)):.4f} "
        f"(pos rate={y_fut.mean():.1%})"
    )
    print(
        f"  pit_within_3_laps : AUC={roc_auc_score(y_p3, p_p3):.4f} | "
        f"Brier={brier_score_loss(y_p3, p_p3):.4f} | Log-Loss={log_loss(y_p3, np.clip(p_p3, 1e-7, 1-1e-7)):.4f} "
        f"(pos rate={y_p3.mean():.1%})"
    )
    print(
        f"  laps_until_pit    : MAE={lu_mae:.3f} laps (evaluated on {int(unc.sum()):,} uncensored pre-pit laps)"
    )

    # --- Head 2 Overall Summary ---
    print(f"\n--- Head 2: Overall Metrics ({title_suffix}, all laps) ---")
    m_base = _snapshot_metrics(
        df_all,
        df_all["lap_position"].to_numpy(),
        df_all["p_win_live_base"].to_numpy(),
        df_all["p_pod_live_base"].to_numpy(),
    )
    m_b = _snapshot_metrics(
        df_all,
        df_all["pred_pos"].to_numpy(),
        df_all["p_win"].to_numpy(),
        df_all["p_pod"].to_numpy(),
    )
    if model_a_plus_metrics is not None:
        _print_head2_row("Reference (Model A+ Pre-Race)", model_a_plus_metrics)
    _print_head2_row("Baseline (Live Pos + LogReg)", m_base)
    _print_head2_row("Model B (Two-Head Continuous)", m_b)

    min_margin = float(np.min(df_all["p_pod"].to_numpy() - df_all["p_win"].to_numpy()))
    n_viol = int((df_all["p_pod"].to_numpy() + 1e-9 < df_all["p_win"].to_numpy()).sum())
    print(f"  Coherence check   : P(Pod) >= P(Win) violations={n_viol} (min margin={min_margin:+.6f})")

    # --- Head 2 Stratified by Race Progress ---
    print("\n--- Head 2: Stratified by Race Progress (Model B vs Live Position Baseline) ---")
    buckets = [
        ("0-20%  (Early)", 0.0, 0.20),
        ("20-40% (1st Pit Window)", 0.20, 0.40),
        ("40-60% (Mid-Race)", 0.40, 0.60),
        ("60-80% (2nd Pit Window)", 0.60, 0.80),
        ("80-100% (Closing Stint)", 0.80, 1.01),
    ]
    for b_label, lo, hi in buckets:
        sub = df_all[(df_all["race_progress"] >= lo) & (df_all["race_progress"] < hi)]
        if sub.empty:
            continue
        mb = _snapshot_metrics(sub, sub["pred_pos"].to_numpy(), sub["p_win"].to_numpy(), sub["p_pod"].to_numpy())
        ml = _snapshot_metrics(
            sub, sub["lap_position"].to_numpy(), sub["p_win_live_base"].to_numpy(), sub["p_pod_live_base"].to_numpy()
        )
        print(
            f"  {b_label:<24} | "
            f"rho: B={mb['rho']:.4f} vs Live={ml['rho']:.4f} | "
            f"MAE: B={mb['mae']:.3f} vs Live={ml['mae']:.3f} | "
            f"WinLL: B={mb['win_ll']:.4f} vs Live={ml['win_ll']:.4f} | "
            f"PodLL: B={mb['pod_ll']:.4f} vs Live={ml['pod_ll']:.4f} | "
            f"W: B={mb['top1_acc']:.1%} vs Live={ml['top1_acc']:.1%}"
        )


def evaluate_out_of_sample(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    bundle: dict[str, Any],
    target_year: int,
    show_per_race: bool = True,
) -> pd.DataFrame:
    """Evaluate Model B (trained strictly on 2018-2024) on an out-of-sample season."""
    n_races = int(df_test["session_key"].nunique())
    n_snaps = int(make_snapshot_keys(df_test).nunique())
    print(
        f"\n=== Model B {target_year} Out-of-Sample Evaluation "
        f"({n_races} races, {n_snaps:,} lap snapshots, {len(df_test):,} driver-laps) ==="
    )

    preds = predict_model_b(df_test, bundle)

    # Live-position-only logistic baseline fitted strictly on 2018-2024 df_train
    snap_te = make_snapshot_keys(df_test)
    win_lr = LogisticRegression(random_state=42).fit(df_train[["lap_position", "race_progress"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=42).fit(df_train[["lap_position", "race_progress"]], df_train["is_podium"])
    p_win_live = _softmax_per_snapshot(
        snap_te, win_lr.decision_function(df_test[["lap_position", "race_progress"]]), temperature=1.0
    )
    p_pod_live = _platt_podium_per_snapshot(
        snap_te,
        pod_lr.decision_function(df_test[["lap_position", "race_progress"]]),
        1.0,
        0.0,
        p_win=p_win_live,
    )

    out = df_test[
        [
            "session_key",
            "year",
            "round",
            "driver_id",
            "lap_number",
            "total_race_laps",
            "race_progress",
            "grid_position",
            "lap_position",
            "final_position",
            "is_winner",
            "is_podium",
            "has_future_pit",
            "pit_within_3_laps",
            "laps_until_next_pit",
        ]
    ].copy()
    for k, v in preds.items():
        out[k] = v
    out["p_win_live_base"] = p_win_live
    out["p_pod_live_base"] = p_pod_live

    # Optional pre-race Model A+ reference evaluated across the exact same active lap snapshots
    model_a_plus_metrics: dict[str, float] | None = None
    plus_bundle_path = Path("models/model_a_plus_bundle.joblib")
    if plus_bundle_path.exists():
        try:
            import joblib
            from src.models.common import align_categories
            from src.models.model_a_plus.features import (
                BASE_FEATURES as PLUS_FEATURES,
                CATEGORICAL_COLUMNS as PLUS_CAT_COLS,
            )
            from src.models.model_a_plus.model import predict_plus

            plus_bundle = joblib.load(plus_bundle_path)
            plus_models = (
                plus_bundle["ranker"],
                plus_bundle["win_classifier"],
                plus_bundle["podium_classifier"],
                plus_bundle["win_logreg_anchor"],
                plus_bundle["pod_logreg_anchor"],
            )
            pre_rows = (
                df_test.drop_duplicates(["session_key", "driver_id"])[
                    ["session_key", "final_position", "is_winner", "is_podium"] + PLUS_FEATURES
                ]
                .reset_index(drop=True)
            )
            cat_dtypes = {c: df_train[c].dtype for c in PLUS_CAT_COLS if c in df_train.columns}
            pre_rows = align_categories(pre_rows, cat_dtypes)
            p_pos_a, p_win_a, p_pod_a = predict_plus(pre_rows, plus_models)
            pre_lookup = pd.DataFrame(
                {
                    "session_key": pre_rows["session_key"].astype(str),
                    "driver_id": pre_rows["driver_id"].astype(str),
                    "_a_pos": p_pos_a,
                    "_a_win": p_win_a,
                    "_a_pod": p_pod_a,
                }
            )
            tmp_a = out[["session_key", "lap_number", "driver_id", "final_position", "is_winner", "is_podium"]].copy()
            tmp_a["session_key"] = tmp_a["session_key"].astype(str)
            tmp_a["driver_id"] = tmp_a["driver_id"].astype(str)
            tmp_a = tmp_a.merge(pre_lookup, on=["session_key", "driver_id"], how="left")
            model_a_plus_metrics = _snapshot_metrics(
                tmp_a, tmp_a["_a_pos"].to_numpy(), tmp_a["_a_win"].to_numpy(), tmp_a["_a_pod"].to_numpy()
            )
        except Exception:
            model_a_plus_metrics = None

    _print_head1_and_head2_report(out, title_suffix=f"{target_year} Out-of-Sample", model_a_plus_metrics=model_a_plus_metrics)

    if show_per_race:
        print(f"\n--- Per-Race Breakdown ({target_year}, averaged across all laps) ---")
        print(f"  {'Rd':<3} {'Race':<28} {'Laps':>4} | {'rho(B)':>7} {'rho(L)':>7} | {'MAE(B)':>6} {'MAE(L)':>6} | {'Win(B)':>6} {'Pod(B)':>6}")
        print("  " + "-" * 86)
        for (rnd, sk), grp in out.groupby(["round", "session_key"], sort=True):
            mb = _snapshot_metrics(grp, grp["pred_pos"].to_numpy(), grp["p_win"].to_numpy(), grp["p_pod"].to_numpy())
            ml = _snapshot_metrics(
                grp, grp["lap_position"].to_numpy(), grp["p_win_live_base"].to_numpy(), grp["p_pod_live_base"].to_numpy()
            )
            n_laps = int(grp["lap_number"].nunique())
            print(
                f"  R{int(rnd):02d} {str(sk):<28} {n_laps:>4} | "
                f"{mb['rho']:>7.4f} {ml['rho']:>7.4f} | "
                f"{mb['mae']:>6.2f} {ml['mae']:>6.2f} | "
                f"{mb['top1_acc']:>5.1%} {mb['pod_acc']:>5.1%}"
            )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Model B bundle on out-of-sample season(s).")
    parser.add_argument("--years", type=int, nargs="+", default=[2025], help="Out-of-sample years to evaluate.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--priors-dir", type=Path, default=DEFAULT_PRIORS_DIR)
    parser.add_argument("--api-cache-dir", type=Path, default=DEFAULT_API_CACHE_DIR)
    parser.add_argument("--train-cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--refresh", action="store_true", help="Rebuild cached test dataset(s).")
    parser.add_argument("--refresh-api", action="store_true", help="Re-fetch raw API telemetry cache.")
    args = parser.parse_args()

    bundle = load_model_b_bundle(args.bundle)
    df_18_24 = build_or_load_train_dataset(
        data_dir=args.data_dir,
        cache_path=args.train_cache,
        priors_dir=args.priors_dir,
    )

    for yr in args.years:
        df_test = build_or_load_eval_year_dataset(
            target_year=yr,
            data_dir=args.data_dir,
            priors_dir=args.priors_dir,
            api_cache_dir=args.api_cache_dir,
            refresh=args.refresh,
            refresh_api=args.refresh_api,
        )
        evaluate_out_of_sample(df_18_24, df_test, bundle, target_year=yr)


if __name__ == "__main__":
    main()
