"""Non-destructive Walk-Forward CV (2021-2024) + paired race bootstrap test of combined Model B dynamic prunes."""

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

from feature_validation.bootstrap_model_b import _init_worker, _run_one, paired_race_bootstrap
from feature_validation.utils import RESULTS_DIR
from src import config
from src.models.model_b.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    HEAD1_FEATURES,
    HEAD1_META_COLUMNS,
    build_or_load_train_dataset,
)

DROP_HEURISTICS_9 = [
    "in_dirty_air",
    "dirty_air_streak",
    "rival_undercut_threat",
    "rival_ahead_pitted",
    "effective_pit_loss_sec",
    "projected_pit_rejoin_pos",
    "rolling_3lap_pace_ratio",
    "pace_trend_3lap",
    "rc_hazard_flag",
]
DROP_TEMPS_3 = ["track_temperature", "air_temperature", "track_temp_delta_5lap"]
DROP_RAIN_2 = ["rainfall", "tyre_weather_mismatch"]
DROP_NEUT_3 = ["track_status_clean", "is_neutralized", "laps_under_sc_cumulative"]

CANDIDATES: dict[str, list[str]] = {
    "BASE_54 (54)": list(HEAD1_FEATURES),
    "Prune heuristics (45)": [c for c in HEAD1_FEATURES if c not in set(DROP_HEURISTICS_9)],
    "Prune heur+temps (42)": [c for c in HEAD1_FEATURES if c not in set(DROP_HEURISTICS_9 + DROP_TEMPS_3)],
    "Prune all 17 (37)": [
        c for c in HEAD1_FEATURES if c not in set(DROP_HEURISTICS_9 + DROP_TEMPS_3 + DROP_RAIN_2 + DROP_NEUT_3)
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Test combined dynamic feature prunes for Model B (non-destructive).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    build_or_load_train_dataset(data_dir=DEFAULT_DATA_DIR, cache_path=DEFAULT_TRAIN_CACHE_PATH)

    tasks = [
        {
            "name": name,
            "h1_features": feats,
            "seed": args.seed,
            "n_jobs": args.threads_per_worker,
            "start_val_year": config.WALK_FORWARD_START_YEAR,
        }
        for name, feats in CANDIDATES.items()
    ]
    print(f"[Model B Combined Dynamic Prune] Running {len(tasks)} Walk-Forward jobs on {args.workers}x{args.threads_per_worker}t", flush=True)

    results_map: dict[str, dict[str, Any]] = {}
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(DEFAULT_TRAIN_CACHE_PATH,)
    ) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results_map[r["name"]] = r
            m = r["overall"]
            print(
                f"  Done {r['name']:<24} ({r['elapsed']:>5.1f}s) | "
                f"rho={m['rho']:.4f} MAE={m['mae']:.4f} WinLL={m['win_ll']:.4f} PodLL={m['pod_ll']:.4f} "
                f"W={m['top1_acc']:.1%} Pod={m['pod_acc']:.1%} | H1_AUC={m['h1_will_pit_auc']:.4f} H1_MAE={m['h1_laps_until_mae']:.3f}",
                flush=True,
            )

    base = results_map["BASE_54 (54)"]
    base_race = base["df_race"]

    print("\n=== Paired Race-Level Bootstrap vs BASE_54 (90 races, 2000 resamples; candidate - BASE_54) ===")
    rows = []
    boot_out: dict[str, Any] = {}
    for name in CANDIDATES:
        r = results_map[name]
        m = r["overall"]
        rows.append({"variant": name, "n_features": len(CANDIDATES[name]) + len(HEAD1_META_COLUMNS), **m})
        if name == "BASE_54 (54)":
            continue
        b = paired_race_bootstrap(base_race, r["df_race"])
        boot_out[name] = b
        print(f"\n  {name}  vs  BASE_54 (54):")
        for col in ["rho", "mae", "win_ll", "pod_ll", "top1_acc", "pod_acc", "h1_laps_until_mae"]:
            x = b[col]
            sig = "***" if x["p_worse"] < 0.005 else "**" if x["p_worse"] < 0.025 else "*" if x["p_worse"] < 0.05 else ""
            print(
                f"    {col:<18}: {x['delta']:>+8.4f}  95% CI [{x['ci_lo']:>+8.4f}, {x['ci_hi']:>+8.4f}]  "
                f"p={x['p_worse']:.4f} {sig}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_b_dynamic_combined.csv", index=False)
    (RESULTS_DIR / "model_b_dynamic_combined_boot.json").write_text(
        json.dumps({"bootstrap": boot_out, "elapsed_seconds": round(time.time() - t0, 1)}, indent=2)
    )
    print(f"\nSaved to {RESULTS_DIR / 'model_b_dynamic_combined.csv'} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
