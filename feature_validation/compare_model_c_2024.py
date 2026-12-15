"""Compare Old (73-feat) vs New (55-feat) Model C race-by-race across all 2024 Grand Prix races."""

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
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR
import src.models.model_c.features as mc_feat
import src.models.model_c.model as mc_model
from src.models.model_b.model import make_snapshot_keys

OLD_PRE_RACE = [
    "grid_position",
    "qualifying_rank",
    "qualifying_gap_pct",
    "grid_penalty_delta",
    "drv_roll5_pos",
    "drv_roll10_pos",
    "drv_roll5_grid_gain",
    "drv_roll10_dnf_rate",
    "drv_roll5_q_gap_pct",
    "drv_season_pos",
    "con_roll3_pos",
    "con_roll8_pos",
    "con_roll3_q_gap_pct",
    "con_roll8_q_gap_pct",
    "con_roll8_podium_rate",
    "con_season_pos",
    "con_season_q_gap_pct",
    "circuit_grid_corr",
    "circuit_dnf_rate",
    "driver_id",
    "constructor_id",
    "circuit_key",
]
OLD_CATS = ["driver_id", "constructor_id", "circuit_key", "compound", "track_status_clean"]
OLD_H1 = OLD_PRE_RACE + list(mc_feat.DYNAMIC_FEATURES)
OLD_H2 = OLD_H1 + list(mc_feat.HEAD1_META_COLUMNS)

NEW_H1 = list(mc_feat.HEAD1_FEATURES)
NEW_H2 = list(mc_feat.HEAD2_FEATURES)
NEW_CATS = list(mc_feat.CATEGORICAL_COLUMNS)

_MASTER_DF: pd.DataFrame | None = None


def _init_worker(master_path: Path) -> None:
    global _MASTER_DF
    _MASTER_DF = pd.read_parquet(master_path)


def _run_race(task: dict[str, Any]) -> dict[str, Any]:
    assert _MASTER_DF is not None
    t0 = time.time()
    variant = task["variant"]
    session_key = task["session_key"]
    n_jobs = task["n_jobs"]

    if variant == "old_73":
        h1_feats, h2_feats, cat_cols = OLD_H1, OLD_H2, OLD_CATS
    else:
        h1_feats, h2_feats, cat_cols = NEW_H1, NEW_H2, NEW_CATS

    # Override module globals cleanly inside isolated spawned worker process
    mc_model.HEAD1_FEATURES = h1_feats
    mc_model.HEAD2_FEATURES = h2_feats
    mc_model.CATEGORICAL_COLUMNS = cat_cols

    # Patch n_jobs on estimators for parallel worker execution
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
        df_tr, df_te = mc_model.slice_training_before(_MASTER_DF, session_key)
        bundle = mc_model.fit_model_c(df_tr)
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
            "round",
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
        "variant": variant,
        "session_key": session_key,
        "round": int(df_te["round"].iloc[0]),
        "df": out,
        "elapsed": round(time.time() - t0, 1),
    }


def _summarize(df_all: pd.DataFrame) -> dict[str, float]:
    snaps = make_snapshot_keys(df_all)
    y_pos = df_all["final_position"].to_numpy()
    p_pos = df_all["pred_pos"].to_numpy()
    y_win = df_all["is_winner"].to_numpy()
    p_win = np.clip(df_all["p_win"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_pod = df_all["is_podium"].to_numpy()
    p_pod = np.clip(df_all["p_pod"].to_numpy(), 1e-7, 1.0 - 1e-7)

    rhos = []
    for _, g in pd.DataFrame({"sk": snaps.to_numpy(), "y": y_pos, "p": p_pos}).groupby("sk", sort=False):
        if g["y"].nunique() > 1 and g["p"].nunique() > 1:
            r, _ = spearmanr(g["p"], g["y"])
            if pd.notna(r):
                rhos.append(float(r))

    n_snaps = int(snaps.nunique())
    y_fut = df_all["has_future_pit"].to_numpy()
    p_fut = np.clip(df_all["pred_will_pit_again"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_p3 = df_all["pit_within_3_laps"].to_numpy()
    p_p3 = np.clip(df_all["pred_pit_within_3_laps"].to_numpy(), 1e-7, 1.0 - 1e-7)
    unc = (y_fut == 1) & df_all["laps_until_next_pit"].notna().to_numpy()

    return {
        "h1_will_pit_auc": float(roc_auc_score(y_fut, p_fut)),
        "h1_will_pit_brier": float(brier_score_loss(y_fut, p_fut)),
        "h1_will_pit_ll": float(log_loss(y_fut, p_fut, labels=[0, 1])),
        "h1_pit3_auc": float(roc_auc_score(y_p3, p_p3)),
        "h1_pit3_brier": float(brier_score_loss(y_p3, p_p3)),
        "h1_pit3_ll": float(log_loss(y_p3, p_p3, labels=[0, 1])),
        "h1_laps_mae": float(
            mean_absolute_error(df_all.loc[unc, "laps_until_next_pit"], df_all.loc[unc, "pred_laps_until_next_pit"])
        ),
        "rho": float(np.mean(rhos)),
        "mae": float(mean_absolute_error(y_pos, p_pos)),
        "win_brier": float(brier_score_loss(y_win, p_win)),
        "win_ll": float(log_loss(y_win, p_win, labels=[0, 1])),
        "pod_brier": float(brier_score_loss(y_pod, p_pod)),
        "pod_ll": float(log_loss(y_pod, p_pod, labels=[0, 1])),
        "top1_acc": float(((p_pos == 1) & (y_pos == 1)).sum()) / max(n_snaps, 1),
        "pod_acc": float(((p_pos <= 3) & (y_pos <= 3)).sum()) / max(n_snaps * 3, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare Old (73) vs New (55) Model C on 2024.")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    master_path = mc_feat.DEFAULT_MASTER_CACHE_PATH
    df_master = pd.read_parquet(master_path)
    races = (
        df_master.loc[df_master["year"] == args.year, ["round", "session_key"]]
        .drop_duplicates()
        .sort_values(["round", "session_key"])
    )
    sessions = races["session_key"].astype(str).tolist()
    print(f"[Model C {args.year}] Comparing Old (73) vs New (55) across {len(sessions)} races on {args.workers}x{args.threads_per_worker}t", flush=True)

    tasks = [
        {"variant": v, "session_key": sk, "n_jobs": args.threads_per_worker}
        for sk in sessions
        for v in ("old_73", "new_55")
    ]

    frames: dict[str, list[pd.DataFrame]] = {"old_73": [], "new_55": []}
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(master_path,)
    ) as pool:
        futs = [pool.submit(_run_race, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            frames[r["variant"]].append(r["df"])
            if idx % 6 == 0 or idx == len(tasks):
                print(f"  Progress: {idx}/{len(tasks)} race-fits done ({time.time() - t0:.0f}s)", flush=True)

    df_old = pd.concat(frames["old_73"], ignore_index=True).sort_values(["round", "session_key", "lap_number", "lap_position"])
    df_new = pd.concat(frames["new_55"], ignore_index=True).sort_values(["round", "session_key", "lap_number", "lap_position"])

    m_old = _summarize(df_old)
    m_new = _summarize(df_new)

    print(f"\n=== Model C {args.year} Overall Comparison ({len(sessions)} races, expanding-window race-by-race) ===")
    print(f"{'Metric':<22} | {'Old (73 feats)':>14} | {'New (55 feats)':>14} | {'Delta (New-Old)':>16}")
    print("-" * 76)
    for k in m_old:
        print(f"{k:<22} | {m_old[k]:>14.4f} | {m_new[k]:>14.4f} | {m_new[k]-m_old[k]:>+16.4f}")

    # Per-race pit timing comparison
    print(f"\n=== Per-Race Head 1 Pit Timing ({args.year}: New 55 vs Old 73) ===")
    print(f"{'Rd':<3} {'Race':<28} | {'PitAUC(Old)':>11} {'PitAUC(New)':>11} | {'LapsMAE(Old)':>12} {'LapsMAE(New)':>12} {'ΔMAE':>8}")
    print("-" * 96)
    per_race_rows = []
    for sk in sessions:
        go = df_old[df_old["session_key"] == sk]
        gn = df_new[df_new["session_key"] == sk]
        mo = _summarize(go)
        mn = _summarize(gn)
        rnd = int(go["round"].iloc[0])
        print(
            f"R{rnd:02d} {sk:<28} | {mo['h1_will_pit_auc']:>11.4f} {mn['h1_will_pit_auc']:>11.4f} | "
            f"{mo['h1_laps_mae']:>12.3f} {mn['h1_laps_mae']:>12.3f} {mn['h1_laps_mae']-mo['h1_laps_mae']:>+8.3f}"
        )
        per_race_rows.append(
            {
                "round": rnd,
                "session_key": sk,
                **{f"old_{k}": v for k, v in mo.items()},
                **{f"new_{k}": v for k, v in mn.items()},
            }
        )

    out_csv = RESULTS_DIR / f"model_c_{args.year}_old73_vs_new55.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_race_rows).to_csv(out_csv, index=False)
    print(f"\nSaved per-race comparison to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
