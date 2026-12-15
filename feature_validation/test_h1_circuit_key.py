"""Test adding circuit_key ONLY to Head 1 (keeping Head 2 free of static IDs) on Model B (WF 2021-2024) and Model C (2024)."""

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

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.compare_model_c_2024 import _summarize as _mc_summarize
from feature_validation.utils import RESULTS_DIR
from feature_validation.validate_model_b import run_model_b_walk_forward
from src import config
import src.models.model_b.features as mb_feat
import src.models.model_c.features as mc_feat
import src.models.model_c.model as mc_model

_MC_MASTER: pd.DataFrame | None = None


def _init_mc_worker(master_path: Path) -> None:
    global _MC_MASTER
    _MC_MASTER = pd.read_parquet(master_path)


def _run_mc_race_h1_ck(task: dict[str, Any]) -> dict[str, Any]:
    assert _MC_MASTER is not None
    session_key = task["session_key"]
    n_jobs = task["n_jobs"]

    h1_feats = list(mc_feat.HEAD1_FEATURES) + ["circuit_key"]
    h2_feats = list(mc_feat.HEAD2_FEATURES)  # Head 2 stays free of circuit_key!
    cat_cols = list(dict.fromkeys(list(mc_feat.CATEGORICAL_COLUMNS) + ["circuit_key"]))

    mc_model.HEAD1_FEATURES = h1_feats
    mc_model.HEAD2_FEATURES = h2_feats
    mc_model.CATEGORICAL_COLUMNS = cat_cols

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
        df_tr, df_te = mc_model.slice_training_before(_MC_MASTER, session_key)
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
    return {"session_key": session_key, "round": int(df_te["round"].iloc[0]), "df": out}


def main() -> None:
    ap = argparse.ArgumentParser(description="Test circuit_key in Head 1 only on Model B and Model C.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()

    # 1. Model B Walk-Forward CV (2021-2024)
    print("=== 1) Model B Walk-Forward CV (2021-2024): BASE_54 vs H1+circuit_key ===", flush=True)
    df_b = mb_feat.build_or_load_train_dataset()
    # Ensure circuit_key is category in df_b for the H1+circuit_key run
    df_b_ck = df_b.copy()
    df_b_ck["circuit_key"] = df_b_ck["circuit_key"].astype("string").astype("category")

    import feature_validation.validate_model_b as vmb
    vmb.CATEGORICAL_COLUMNS = list(dict.fromkeys(list(mb_feat.CATEGORICAL_COLUMNS) + ["circuit_key"]))

    m_b_base = run_model_b_walk_forward(
        df_b_ck,
        h1_features=list(mb_feat.HEAD1_FEATURES),
        h2_features=list(mb_feat.HEAD2_FEATURES),
        n_jobs=8,
    )
    m_b_h1ck = run_model_b_walk_forward(
        df_b_ck,
        h1_features=list(mb_feat.HEAD1_FEATURES) + ["circuit_key"],
        h2_features=list(mb_feat.HEAD2_FEATURES),
        n_jobs=8,
    )
    print(f"{'Metric':<20} | {'BASE_54':>12} | {'H1+circuit_key':>14} | {'Delta':>10}")
    print("-" * 66)
    for k in ["h1_will_pit_auc", "h1_will_pit_ll", "h1_pit3_auc", "h1_laps_until_mae", "rho", "mae", "win_ll", "pod_ll", "top1_acc", "pod_acc"]:
        print(f"{k:<20} | {m_b_base[k]:>12.4f} | {m_b_h1ck[k]:>14.4f} | {m_b_h1ck[k]-m_b_base[k]:>+10.4f}")

    # 2. Model C (2024 all 24 races, expanding-window race-by-race)
    print(f"\n=== 2) Model C 2024 (24 races): Old Full (73) vs New (55) vs New+H1_circuit_key (53 H1 / 55 H2) ===", flush=True)
    master_path = mc_feat.DEFAULT_MASTER_CACHE_PATH
    df_master = pd.read_parquet(master_path)
    races = (
        df_master.loc[df_master["year"] == 2024, ["round", "session_key"]]
        .drop_duplicates()
        .sort_values(["round", "session_key"])
    )
    sessions = races["session_key"].astype(str).tolist()
    tasks = [{"session_key": sk, "n_jobs": args.threads_per_worker} for sk in sessions]

    mc_frames: list[pd.DataFrame] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_mc_worker, initargs=(master_path,)
    ) as pool:
        futs = [pool.submit(_run_mc_race_h1_ck, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            mc_frames.append(r["df"])
            if idx % 6 == 0 or idx == len(tasks):
                print(f"  Model C progress: {idx}/{len(tasks)} races done ({time.time() - t0:.0f}s)", flush=True)

    df_mc_h1ck = pd.concat(mc_frames, ignore_index=True).sort_values(["round", "session_key", "lap_number", "lap_position"])
    m_mc_h1ck = _mc_summarize(df_mc_h1ck)

    # Load Old (73) and New (55) 2024 per-race CSV for direct comparison
    prev_csv = RESULTS_DIR / "model_c_2024_old73_vs_new55.csv"
    df_prev = pd.read_csv(prev_csv)

    # Known overall 2024 pooled numbers from compare_model_c_2024.py
    old_overall = {
        "h1_will_pit_auc": 0.9264,
        "h1_will_pit_brier": 0.1119,
        "h1_will_pit_ll": 0.3530,
        "h1_pit3_auc": 0.8313,
        "h1_laps_mae": 5.3345,
        "rho": 0.8745,
        "mae": 1.6100,
        "win_brier": 0.0265,
        "win_ll": 0.1028,
        "pod_brier": 0.0558,
        "pod_ll": 0.1820,
        "top1_acc": 0.7244,
        "pod_acc": 0.7934,
    }
    new_overall = {
        "h1_will_pit_auc": 0.9365,
        "h1_will_pit_brier": 0.1011,
        "h1_will_pit_ll": 0.3258,
        "h1_pit3_auc": 0.8339,
        "h1_laps_mae": 5.5048,
        "rho": 0.8761,
        "mae": 1.5686,
        "win_brier": 0.0193,
        "win_ll": 0.0719,
        "pod_brier": 0.0494,
        "pod_ll": 0.1621,
        "top1_acc": 0.7798,
        "pod_acc": 0.8130,
    }

    print(f"\n{'Metric':<20} | {'Old Full (73)':>13} | {'New (55)':>10} | {'H1+ck (53/55)':>13} | {'H1+ck vs Old':>13} | {'H1+ck vs New':>13}")
    print("-" * 98)
    for k in old_overall:
        v_o, v_n, v_h = old_overall[k], new_overall[k], m_mc_h1ck[k]
        print(f"{k:<20} | {v_o:>13.4f} | {v_n:>10.4f} | {v_h:>13.4f} | {v_h-v_o:>+13.4f} | {v_h-v_n:>+13.4f}")

    # Per-race Laps MAE on key circuits
    print("\n=== Per-Race Head 1 Laps MAE (2024: Old 73 vs New 55 vs H1+circuit_key) ===")
    print(f"{'Rd':<3} {'Race':<28} | {'Old(73)':>8} {'New(55)':>8} {'H1+ck':>8} | {'vs Old':>8} {'vs New':>8}")
    print("-" * 82)
    h1ck_rows = []
    for _, prow in df_prev.iterrows():
        sk = str(prow["session_key"])
        rnd = int(prow["round"])
        g = df_mc_h1ck[df_mc_h1ck["session_key"] == sk]
        mg = _mc_summarize(g)
        lo, ln, lh = float(prow["old_h1_laps_mae"]), float(prow["new_h1_laps_mae"]), mg["h1_laps_mae"]
        print(f"R{rnd:02d} {sk:<28} | {lo:>8.3f} {ln:>8.3f} {lh:>8.3f} | {lh-lo:>+8.3f} {lh-ln:>+8.3f}")
        h1ck_rows.append({"round": rnd, "session_key": sk, **{f"h1ck_{k}": v for k, v in mg.items()}})

    out_csv = RESULTS_DIR / "model_c_2024_h1_circuit_key.csv"
    df_prev.merge(pd.DataFrame(h1ck_rows), on=["round", "session_key"]).to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
