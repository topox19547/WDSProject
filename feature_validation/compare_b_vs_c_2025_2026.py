"""Phase-by-phase Head 1 & Head 2 comparison of Model B (2018-2024) vs Model C (expanding, q=3) on 2025-2026."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR
from feature_validation.walk_forward_model_c import BUCKETS, _compute_metrics, _init_worker, _run_block
from src.models.model_b.features import build_or_load_eval_year_dataset
from src.models.model_b.model import DEFAULT_BUNDLE_PATH, load_model_b_bundle, predict_model_b
import src.models.model_c.features as mc_feat


def _eval_split(
    split_label: str,
    df_b: pd.DataFrame,
    df_c: pd.DataFrame,
) -> dict[str, Any]:
    b_ov = _compute_metrics(df_b)
    c_ov = _compute_metrics(df_c)
    b_bk = {lbl: _compute_metrics(df_b[(df_b["race_progress"] >= lo) & (df_b["race_progress"] < hi)]) for lbl, lo, hi in BUCKETS}
    c_bk = {lbl: _compute_metrics(df_c[(df_c["race_progress"] >= lo) & (df_c["race_progress"] < hi)]) for lbl, lo, hi in BUCKETS}

    print(f"\n================ {split_label} ({b_ov['n_races']} races) ================")
    print("--- HEAD 2 (Race Outcome) by Phase ---")
    for lbl, mb, mc in [("OVERALL", b_ov, c_ov)] + [(l, b_bk[l], c_bk[l]) for l, _, _ in BUCKETS]:
        print(f"  [{lbl}]")
        print(f"    Model B | rho={mb['rho']:.4f} MAE={mb['mae']:.4f} WinLL={mb['win_ll']:.4f} PodLL={mb['pod_ll']:.4f} W={mb['top1_acc']:.1%} Pod={mb['pod_acc']:.1%}")
        print(f"    Model C | rho={mc['rho']:.4f} MAE={mc['mae']:.4f} WinLL={mc['win_ll']:.4f} PodLL={mc['pod_ll']:.4f} W={mc['top1_acc']:.1%} Pod={mc['pod_acc']:.1%}")
        print(f"    C - B   | rho={mc['rho']-mb['rho']:+.4f} MAE={mc['mae']-mb['mae']:+.4f} WinLL={mc['win_ll']-mb['win_ll']:+.4f} PodLL={mc['pod_ll']-mb['pod_ll']:+.4f} W={mc['top1_acc']-mb['top1_acc']:+.1%} Pod={mc['pod_acc']-mb['pod_acc']:+.1%}")

    print("\n--- HEAD 1 (Pit-Stop Timing) by Phase ---")
    for lbl, mb, mc in [("OVERALL", b_ov, c_ov)] + [(l, b_bk[l], c_bk[l]) for l, _, _ in BUCKETS]:
        print(f"  [{lbl}]")
        print(f"    Model B | WillPitAUC={mb['h1_will_pit_auc']:.4f} WillPitLL={mb['h1_will_pit_ll']:.4f} Pit3AUC={mb['h1_pit3_auc']:.4f} LapsMAE={mb['h1_laps_mae']:.3f}")
        print(f"    Model C | WillPitAUC={mc['h1_will_pit_auc']:.4f} WillPitLL={mc['h1_will_pit_ll']:.4f} Pit3AUC={mc['h1_pit3_auc']:.4f} LapsMAE={mc['h1_laps_mae']:.3f}")
        print(f"    C - B   | WillPitAUC={mc['h1_will_pit_auc']-mb['h1_will_pit_auc']:+.4f} WillPitLL={mc['h1_will_pit_ll']-mb['h1_will_pit_ll']:+.4f} Pit3AUC={mc['h1_pit3_auc']-mb['h1_pit3_auc']:+.4f} LapsMAE={mc['h1_laps_mae']-mb['h1_laps_mae']:+.3f}")

    return {"model_b": {"overall": b_ov, "buckets": b_bk}, "model_c": {"overall": c_ov, "buckets": c_bk}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare Model B vs Model C (q=3) by race phase on 2025-2026.")
    ap.add_argument("--retrain-every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    # 1. Model B predictions on 2025 & 2026 using saved production bundle
    bundle_b = load_model_b_bundle(DEFAULT_BUNDLE_PATH)
    b_frames = []
    for yr in (2025, 2026):
        df_te = build_or_load_eval_year_dataset(yr)
        preds = predict_model_b(df_te, bundle_b)
        out = df_te[
            [
                "session_key", "year", "round", "lap_number", "race_progress",
                "lap_position", "final_position", "is_winner", "is_podium",
                "has_future_pit", "pit_within_3_laps", "laps_until_next_pit",
            ]
        ].copy()
        for k, v in preds.items():
            out[k] = v
        b_frames.append(out)
    df_b_all = pd.concat(b_frames, ignore_index=True)
    print(f"Model B 2025-2026 inference done in {time.time() - t0:.1f}s ({len(df_b_all):,} rows)", flush=True)

    # 2. Model C expanding-window predictions on 2025 & 2026 (retrain every 3 races)
    master_path = mc_feat.DEFAULT_MASTER_CACHE_PATH
    df_master = pd.read_parquet(master_path)
    races = (
        df_master.loc[df_master["year"].isin([2025, 2026]), ["race_idx", "year", "round", "session_key"]]
        .drop_duplicates()
        .sort_values(["race_idx", "year", "round", "session_key"])
        .reset_index(drop=True)
    )
    sessions = races["session_key"].astype(str).tolist()
    blocks = [sessions[i : i + args.retrain_every] for i in range(0, len(sessions), args.retrain_every)]
    print(
        f"Running Model C on 2025-2026: {len(sessions)} races -> {len(blocks)} blocks "
        f"(retrain every {args.retrain_every} races, {args.workers}x{args.threads_per_worker}t)",
        flush=True,
    )

    tasks = [{"block_idx": i, "sessions": blk, "n_jobs": args.threads_per_worker} for i, blk in enumerate(blocks)]
    c_frames: list[pd.DataFrame] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(master_path,)
    ) as pool:
        futs = [pool.submit(_run_block, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), start=1):
            c_frames.append(fut.result()["df"])
            if done % 4 == 0 or done == len(tasks):
                print(f"  Model C progress: {done}/{len(tasks)} blocks done ({time.time() - t0:.0f}s)", flush=True)

    df_c_all = pd.concat(c_frames, ignore_index=True)

    payload = {
        "2025": _eval_split("2025 Out-of-Sample", df_b_all[df_b_all["year"] == 2025], df_c_all[df_c_all["year"] == 2025]),
        "2026": _eval_split("2026 Out-of-Sample", df_b_all[df_b_all["year"] == 2026], df_c_all[df_c_all["year"] == 2026]),
        "2025-2026": _eval_split("Pooled 2025-2026 Out-of-Sample", df_b_all, df_c_all),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    out_path = RESULTS_DIR / "model_b_vs_c_2025_2026_phases.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
