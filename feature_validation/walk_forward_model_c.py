"""Expanding-window Walk-Forward CV (2021-2024) for Model C, retraining every N races (default 3)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR
from src import config
from src.models.model_b.model import make_snapshot_keys
import src.models.model_c.features as mc_feat
import src.models.model_c.model as mc_model

BUCKETS = [
    ("0-20%  (Early)", 0.0, 0.20),
    ("20-40% (1st Pit)", 0.20, 0.40),
    ("40-60% (Mid-Race)", 0.40, 0.60),
    ("60-80% (2nd Pit)", 0.60, 0.80),
    ("80-100% (Closing)", 0.80, 1.01),
]

_MASTER_DF: pd.DataFrame | None = None


def _init_worker(master_path: Path) -> None:
    global _MASTER_DF
    _MASTER_DF = pd.read_parquet(master_path)


def _run_block(task: dict[str, Any]) -> dict[str, Any]:
    assert _MASTER_DF is not None
    t0 = time.time()
    block_idx = task["block_idx"]
    sessions: list[str] = task["sessions"]
    n_jobs = task["n_jobs"]

    orig_h1c = mc_model._build_head1_classifier
    orig_h1r = mc_model._build_head1_regressor
    orig_h2r = mc_model._build_head2_position_regressor
    orig_h2rk = mc_model._build_head2_ranker
    orig_h2c = mc_model._build_head2_classifier

    mc_model._build_head1_classifier = lambda: orig_h1c().set_params(n_jobs=n_jobs)
    mc_model._build_head1_regressor = lambda: orig_h1r().set_params(n_jobs=n_jobs)
    mc_model._build_head2_position_regressor = lambda: orig_h2r().set_params(n_jobs=n_jobs)
    mc_model._build_head2_ranker = lambda max_label: orig_h2rk(max_label).set_params(n_jobs=n_jobs)
    mc_model._build_head2_classifier = lambda: orig_h2c().set_params(n_jobs=n_jobs)

    try:
        # Strictly causal: train only on classified races strictly before the FIRST race in the block
        df_tr, _ = mc_model.slice_training_before(_MASTER_DF, sessions[0])
        bundle = mc_model.fit_model_c(df_tr)

        df_te = _MASTER_DF.loc[_MASTER_DF["session_key"].astype(str).isin(sessions)].copy().reset_index(drop=True)
        preds = mc_model.predict_model_c(df_te, bundle)
    finally:
        mc_model._build_head1_classifier = orig_h1c
        mc_model._build_head1_regressor = orig_h1r
        mc_model._build_head2_position_regressor = orig_h2r
        mc_model._build_head2_ranker = orig_h2rk
        mc_model._build_head2_classifier = orig_h2c

    out = df_te[
        [
            "session_key",
            "year",
            "round",
            "race_idx",
            "lap_number",
            "race_progress",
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

    return {
        "block_idx": block_idx,
        "sessions": sessions,
        "n_train_races": int(df_tr["session_key"].nunique()),
        "df": out,
        "elapsed": round(time.time() - t0, 1),
    }


def _compute_metrics(df_eval: pd.DataFrame) -> dict[str, float]:
    snaps = make_snapshot_keys(df_eval)
    y_pos = df_eval["final_position"].to_numpy()
    p_pos = df_eval["pred_pos"].to_numpy()
    y_win = df_eval["is_winner"].to_numpy()
    p_win = np.clip(df_eval["p_win"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_pod = df_eval["is_podium"].to_numpy()
    p_pod = np.clip(df_eval["p_pod"].to_numpy(), 1e-7, 1.0 - 1e-7)

    rhos = []
    for _, g in pd.DataFrame({"sk": snaps.to_numpy(), "y": y_pos, "p": p_pos}).groupby("sk", sort=False):
        if g["y"].nunique() > 1 and g["p"].nunique() > 1:
            r, _ = spearmanr(g["p"], g["y"])
            if pd.notna(r):
                rhos.append(float(r))

    n_snaps = int(snaps.nunique())
    y_fut = df_eval["has_future_pit"].to_numpy()
    p_fut = np.clip(df_eval["pred_will_pit_again"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_p3 = df_eval["pit_within_3_laps"].to_numpy()
    p_p3 = np.clip(df_eval["pred_pit_within_3_laps"].to_numpy(), 1e-7, 1.0 - 1e-7)
    unc = (y_fut == 1) & df_eval["laps_until_next_pit"].notna().to_numpy()

    return {
        "n_races": int(df_eval["session_key"].nunique()),
        "n_snaps": n_snaps,
        "rho": float(np.mean(rhos)),
        "mae": float(mean_absolute_error(y_pos, p_pos)),
        "win_brier": float(brier_score_loss(y_win, p_win)),
        "win_ll": float(log_loss(y_win, p_win, labels=[0, 1])),
        "pod_brier": float(brier_score_loss(y_pod, p_pod)),
        "pod_ll": float(log_loss(y_pod, p_pod, labels=[0, 1])),
        "top1_acc": float(((p_pos == 1) & (y_pos == 1)).sum()) / max(n_snaps, 1),
        "pod_acc": float(((p_pos <= 3) & (y_pos <= 3)).sum()) / max(n_snaps * 3, 1),
        "h1_will_pit_auc": float(roc_auc_score(y_fut, p_fut)),
        "h1_will_pit_brier": float(brier_score_loss(y_fut, p_fut)),
        "h1_will_pit_ll": float(log_loss(y_fut, p_fut, labels=[0, 1])),
        "h1_pit3_auc": float(roc_auc_score(y_p3, p_p3)),
        "h1_pit3_brier": float(brier_score_loss(y_p3, p_p3)),
        "h1_pit3_ll": float(log_loss(y_p3, p_p3, labels=[0, 1])),
        "h1_laps_mae": float(
            mean_absolute_error(df_eval.loc[unc, "laps_until_next_pit"], df_eval.loc[unc, "pred_laps_until_next_pit"])
        ),
    }


def _print_row(label: str, m: dict[str, float]) -> None:
    print(
        f"{label:<28} | rho={m['rho']:.4f} | MAE={m['mae']:.4f} | "
        f"WinLL={m['win_ll']:.4f} PodLL={m['pod_ll']:.4f} | "
        f"W={m['top1_acc']:.1%} Pod={m['pod_acc']:.1%} | "
        f"H1_AUC={m['h1_will_pit_auc']:.4f} H1_MAE={m['h1_laps_mae']:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-Forward CV (2021-2024) for Model C retraining every N races.")
    ap.add_argument("--start-year", type=int, default=config.WALK_FORWARD_START_YEAR)
    ap.add_argument("--end-year", type=int, default=config.TRAIN_LAST_YEAR)
    ap.add_argument("--retrain-every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    master_path = mc_feat.DEFAULT_MASTER_CACHE_PATH
    df_master = pd.read_parquet(master_path)

    races = (
        df_master.loc[
            (df_master["year"] >= args.start_year) & (df_master["year"] <= args.end_year),
            ["race_idx", "year", "round", "session_key"],
        ]
        .drop_duplicates()
        .sort_values(["race_idx", "year", "round", "session_key"])
        .reset_index(drop=True)
    )
    sessions = races["session_key"].astype(str).tolist()
    blocks = [sessions[i : i + args.retrain_every] for i in range(0, len(sessions), args.retrain_every)]

    print(
        f"[Model C Walk-Forward {args.start_year}-{args.end_year}] {len(sessions)} races -> "
        f"{len(blocks)} blocks (retrain every {args.retrain_every} races) | "
        f"{len(mc_feat.HEAD1_FEATURES)} H1 / {len(mc_feat.HEAD1_LAPS_FEATURES)} H1_laps / {len(mc_feat.HEAD2_FEATURES)} H2 | "
        f"workers={args.workers}x{args.threads_per_worker}t",
        flush=True,
    )

    tasks = [
        {"block_idx": idx, "sessions": blk, "n_jobs": args.threads_per_worker}
        for idx, blk in enumerate(blocks)
    ]

    frames: list[pd.DataFrame] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(master_path,)
    ) as pool:
        futs = [pool.submit(_run_block, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            frames.append(r["df"])
            if done % 5 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} blocks done ({time.time() - t0:.0f}s)", flush=True)

    df_all = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
        .reset_index(drop=True)
    )

    print(f"\n=== Model C Walk-Forward CV ({args.start_year}-{args.end_year}, retrain every {args.retrain_every} races) ===")
    by_year: dict[str, dict[str, float]] = {}
    for yr in sorted(df_all["year"].unique()):
        m_yr = _compute_metrics(df_all[df_all["year"] == yr])
        by_year[str(int(yr))] = m_yr
        _print_row(f"  Walk-Forward {int(yr)}", m_yr)

    overall = _compute_metrics(df_all)
    print("-" * 126)
    _print_row(f"Model C ({args.start_year}-{args.end_year}, q={args.retrain_every})", overall)

    print("\n--- Head 1: Pit-Stop Timing Summary (2021-2024 Walk-Forward) ---")
    print(
        f"  will_pit_again    : AUC={overall['h1_will_pit_auc']:.4f} | "
        f"Brier={overall['h1_will_pit_brier']:.4f} | Log-Loss={overall['h1_will_pit_ll']:.4f}"
    )
    print(
        f"  pit_within_3_laps : AUC={overall['h1_pit3_auc']:.4f} | "
        f"Brier={overall['h1_pit3_brier']:.4f} | Log-Loss={overall['h1_pit3_ll']:.4f}"
    )
    print(f"  laps_until_pit    : MAE={overall['h1_laps_mae']:.3f} laps")

    print("\n--- Head 2: Stratified by Race Progress (2021-2024 Walk-Forward) ---")
    bucket_res: dict[str, dict[str, float]] = {}
    for b_label, lo, hi in BUCKETS:
        sub = df_all[(df_all["race_progress"] >= lo) & (df_all["race_progress"] < hi)]
        if sub.empty:
            continue
        mb = _compute_metrics(sub)
        bucket_res[b_label] = mb
        print(
            f"  {b_label:<20} | rho={mb['rho']:.4f} | MAE={mb['mae']:.4f} | "
            f"WinLL={mb['win_ll']:.4f} | PodLL={mb['pod_ll']:.4f} | W={mb['top1_acc']:.1%} Pod={mb['pod_acc']:.1%}"
        )

    min_margin = float(np.min(df_all["p_pod"].to_numpy() - df_all["p_win"].to_numpy()))
    n_viol = int((df_all["p_pod"].to_numpy() + 1e-9 < df_all["p_win"].to_numpy()).sum())
    print(f"\nCoherence check: P(Pod) >= P(Win) violations={n_viol} (min margin={min_margin:+.6f})")

    out_json = RESULTS_DIR / f"model_c_wf_{args.start_year}_{args.end_year}_q{args.retrain_every}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "overall": overall,
                "by_year": by_year,
                "buckets": bucket_res,
                "retrain_every": args.retrain_every,
                "elapsed_seconds": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f"Saved results to {out_json} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
