"""Walk-Forward CV (2021-2024) + Paired Race-Level Bootstrap ablation of all 47 dynamic features in Model B (54-feat base)."""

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

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.bootstrap_model_b import (
    _init_worker,
    _run_one,
    paired_race_bootstrap,
)
from feature_validation.utils import RESULTS_DIR, build_lofo_comparison_df, print_lofo_table, save_results
from feature_validation.validate_model_b import HEAD1_EXTRA_METRICS
from src import config
from src.models.model_b.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    HEAD1_FEATURES,
    HEAD1_META_COLUMNS,
    build_or_load_train_dataset,
)

# Exhaustive, mutually exclusive breakdown of all 47 DYNAMIC_FEATURES (plus Head 1 meta-features)
DYNAMIC_SUBGROUPS: dict[str, list[str]] = {
    "pace_raw_and_field": [
        "lap_duration_clean",
        "pace_ratio_to_field",
        "pace_delta_to_field_sec",
        "pace_delta_to_leader_sec",
    ],
    "pace_rolling_trend": ["rolling_3lap_pace_ratio", "pace_trend_3lap"],
    "pace_sector_ratios": ["sector_1_ratio", "sector_2_ratio", "sector_3_ratio"],
    "pos_change_from_grid": ["pos_change_from_grid"],
    "gaps_leader_p3_lapsdown": ["gap_to_leader", "gap_to_p3", "laps_down"],
    "intervals_local": ["interval_ahead", "interval_behind", "log_interval_ahead"],
    "dirty_air": ["in_dirty_air", "dirty_air_streak"],
    "tyre_compound_and_age": [
        "compound",
        "is_wet_tyre",
        "tyre_age",
        "tyre_age_delta_ahead",
        "tyre_age_delta_behind",
    ],
    "pit_history_and_flags": [
        "stint_number",
        "stops_completed",
        "laps_since_last_pit",
        "mandatory_compound_satisfied",
        "is_pit_in_lap",
        "is_pit_out_lap",
    ],
    "rival_pit_threats": ["rival_undercut_threat", "rival_ahead_pitted"],
    "pit_loss_and_rejoin": ["effective_pit_loss_sec", "projected_pit_rejoin_pos"],
    "race_progress_counters": ["lap_number", "total_race_laps", "laps_remaining", "race_progress"],
    "track_neutralization": ["track_status_clean", "is_neutralized", "laps_under_sc_cumulative"],
    "weather_temps_and_rain": [
        "rainfall",
        "track_temperature",
        "air_temperature",
        "track_temp_delta_5lap",
        "tyre_weather_mismatch",
    ],
    "rc_hazard": ["rc_hazard_flag"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-Forward + paired bootstrap ablation of Model B dynamic feature subgroups.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    build_or_load_train_dataset(data_dir=DEFAULT_DATA_DIR, cache_path=DEFAULT_TRAIN_CACHE_PATH)

    # Verify we cover 46 of 47 dynamic features (all except lap_position, which is the structural residual anchor)
    covered = {f for fs in DYNAMIC_SUBGROUPS.values() for f in fs}
    print(
        f"[Model B Dynamic] Base model: {len(HEAD1_FEATURES)} H1 / {len(HEAD1_FEATURES)+len(HEAD1_META_COLUMNS)} H2 features. "
        f"Testing {len(DYNAMIC_SUBGROUPS)} dynamic subgroups ({len(covered)} dynamic features; lap_position kept as residual anchor).",
        flush=True,
    )

    tasks: list[dict[str, Any]] = [
        {
            "name": "BASE_54",
            "h1_features": list(HEAD1_FEATURES),
            "seed": args.seed,
            "n_jobs": args.threads_per_worker,
            "start_val_year": config.WALK_FORWARD_START_YEAR,
        }
    ]
    for gname, gfeats in DYNAMIC_SUBGROUPS.items():
        gset = set(gfeats)
        tasks.append(
            {
                "name": gname,
                "h1_features": [c for c in HEAD1_FEATURES if c not in gset],
                "seed": args.seed,
                "n_jobs": args.threads_per_worker,
                "start_val_year": config.WALK_FORWARD_START_YEAR,
            }
        )

    results_map: dict[str, dict[str, Any]] = {}
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(DEFAULT_TRAIN_CACHE_PATH,)
    ) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            results_map[r["name"]] = r
            m = r["overall"]
            print(
                f"  [{idx:>2}/{len(tasks)}] {r['name']:<26} ({r['elapsed']:>5.1f}s) | "
                f"rho={m['rho']:.4f} MAE={m['mae']:.4f} WinLL={m['win_ll']:.4f} PodLL={m['pod_ll']:.4f} "
                f"W={m['top1_acc']:.1%} Pod={m['pod_acc']:.1%} | H1_AUC={m['h1_will_pit_auc']:.4f} H1_MAE={m['h1_laps_until_mae']:.3f}",
                flush=True,
            )

    base = results_map["BASE_54"]
    base_overall = base["overall"]
    base_overall.setdefault("h1_will_pit_ll", 0.0)
    base_overall.setdefault("h1_pit3_ll", 0.0)
    base_race = base["df_race"]

    ablation_items: list[dict[str, Any]] = []
    boot_summary: dict[str, Any] = {}

    print("\n=== Model B Dynamic Subgroups: Paired Race Bootstrap (90 races; without_group - BASE_54) ===")
    print(
        f"{'Removed Subgroup':<28} | {'Δrho (p)':>16} | {'ΔMAE (p)':>16} | "
        f"{'ΔWinLL (p)':>17} | {'ΔPodLL (p)':>17} | {'ΔH1_MAE (p)':>17}"
    )
    print("-" * 124)

    for gname, gfeats in DYNAMIC_SUBGROUPS.items():
        r = results_map[gname]
        ov = r["overall"]
        ov.setdefault("h1_will_pit_ll", 0.0)
        ov.setdefault("h1_pit3_ll", 0.0)
        ablation_items.append(
            {
                "removed_feature": f"-{gname} ({len(gfeats)})",
                "feature_group": "dynamic",
                "metrics": ov,
            }
        )
        # Note: paired_race_bootstrap(base, without_group) computes (without_group - base)
        # p_worse here = P(without_group is NOT better than base) => high p_worse (>0.95) means removing HURTS (KEEP!)
        # low p_worse (<0.05) means removing HELPS (DROP CANDIDATE!)
        b = paired_race_bootstrap(base_race, r["df_race"])
        boot_summary[gname] = {"features": gfeats, "bootstrap_without_minus_base": b}
        print(
            f"-{gname + f' ({len(gfeats)})':<27} | "
            f"{b['rho']['delta']:>+7.4f} (p={b['rho']['p_worse']:.2f}) | "
            f"{b['mae']['delta']:>+7.4f} (p={b['mae']['p_worse']:.2f}) | "
            f"{b['win_ll']['delta']:>+8.4f} (p={b['win_ll']['p_worse']:.2f}) | "
            f"{b['pod_ll']['delta']:>+8.4f} (p={b['pod_ll']['p_worse']:.2f}) | "
            f"{b['h1_laps_until_mae']['delta']:>+7.3f} (p={b['h1_laps_until_mae']['p_worse']:.2f})"
        )

    comp_df = build_lofo_comparison_df(base_overall, ablation_items, extra_metric_keys=["h1_will_pit_auc", "h1_pit3_auc", "h1_laps_until_mae"])
    csv_path, _ = save_results(
        "model_b_dynamic",
        comp_df,
        {
            "model": "Model B (54-feature base) — Dynamic Feature Subgroups",
            "validation_method": "Expanding-Window Walk-Forward CV (2021-2024) + Paired Race Bootstrap",
            "seed": args.seed,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        results_dir=RESULTS_DIR,
    )
    (RESULTS_DIR / "model_b_dynamic_bootstrap.json").write_text(json.dumps(boot_summary, indent=2))
    print_lofo_table("Model B (54-feat base) Dynamic Subgroup Ablation (2021-2024)", comp_df)
    print(f"\nSaved to {csv_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
