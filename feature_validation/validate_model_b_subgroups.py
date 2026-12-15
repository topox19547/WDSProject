"""Fine-grained Walk-Forward CV (2021-2024) subgroup & architecture ablation for Model B."""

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

from feature_validation.utils import RESULTS_DIR, build_lofo_comparison_df, print_lofo_table, save_results
from feature_validation.validate_model_b import (
    HEAD1_EXTRA_METRICS,
    _init_worker,
    _precompute_full_head1,
    _worker_ablate_model_b,
    run_model_b_walk_forward,
)
from src import config
from src.models.model_b.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    DYNAMIC_FEATURES,
    HEAD1_FEATURES,
    HEAD1_META_COLUMNS,
    HEAD2_FEATURES,
    MODEL_A_PLUS_FEATURES,
    build_or_load_train_dataset,
)

# Fine-grained sub-groups covering Model B's 72 features
SUBGROUPS: dict[str, list[str]] = {
    # Pre-race sub-groups (22 total)
    "pre_static_ids": ["driver_id", "constructor_id", "circuit_key"],
    "pre_qualifying_grid": ["grid_position", "qualifying_rank", "qualifying_gap_pct", "grid_penalty_delta"],
    "pre_driver_form": [
        "drv_roll5_pos",
        "drv_roll10_pos",
        "drv_roll5_grid_gain",
        "drv_roll10_dnf_rate",
        "drv_roll5_q_gap_pct",
        "drv_season_pos",
    ],
    "pre_constructor_form": [
        "con_roll3_pos",
        "con_roll8_pos",
        "con_roll3_q_gap_pct",
        "con_roll8_q_gap_pct",
        "con_roll8_podium_rate",
        "con_season_pos",
        "con_season_q_gap_pct",
    ],
    "pre_circuit_profile": ["circuit_grid_corr", "circuit_dnf_rate"],
    # Dynamic sub-groups (for surgical pruning checks)
    "dyn_sector_ratios": ["sector_1_ratio", "sector_2_ratio", "sector_3_ratio"],
    "dyn_dirty_air": ["in_dirty_air", "dirty_air_streak"],
    "dyn_rival_pit_threats": ["rival_undercut_threat", "rival_ahead_pitted"],
    "dyn_weather": ["rainfall", "track_temperature", "air_temperature", "track_temp_delta_5lap", "tyre_weather_mismatch"],
    "dyn_rc_hazard": ["rc_hazard_flag"],
}

# Candidate pruned architectures to compare directly on Walk-Forward CV
CANDIDATE_ARCHITECTURES: dict[str, list[str]] = {
    "ARCH:dynamic_only (50)": list(DYNAMIC_FEATURES),
    "ARCH:dynamic+qual_grid (54)": list(DYNAMIC_FEATURES) + SUBGROUPS["pre_qualifying_grid"],
    "ARCH:dynamic+qual_grid+con_pace (58)": list(DYNAMIC_FEATURES)
    + SUBGROUPS["pre_qualifying_grid"]
    + ["con_roll3_pos", "con_roll8_q_gap_pct", "con_roll8_podium_rate", "circuit_dnf_rate"],
    "ARCH:no_static_ids (69)": [c for c in HEAD1_FEATURES if c not in set(SUBGROUPS["pre_static_ids"])],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-grained Walk-Forward subgroup ablation for Model B.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    df = build_or_load_train_dataset(data_dir=DEFAULT_DATA_DIR, cache_path=DEFAULT_TRAIN_CACHE_PATH)
    val_years = sorted(int(y) for y in df["year"].unique() if y >= config.WALK_FORWARD_START_YEAR)
    total_threads = args.workers * args.threads_per_worker
    print(
        f"[Model B Subgroups] Loaded {len(df):,} rows across {df['session_key'].nunique()} races. "
        f"WF years: {val_years} | workers={args.workers}x{args.threads_per_worker}t"
    )

    full_h1 = _precompute_full_head1(df, start_val_year=config.WALK_FORWARD_START_YEAR, n_jobs=total_threads)
    full_metrics = run_model_b_walk_forward(
        df,
        h1_features=HEAD1_FEATURES,
        h2_features=HEAD2_FEATURES,
        start_val_year=config.WALK_FORWARD_START_YEAR,
        n_jobs=total_threads,
        use_residual_target=True,
        precomputed_h1=full_h1,
    )
    print(
        f"[Model B Subgroups] FULL (72 feats): rho={full_metrics['rho']:.4f}, MAE={full_metrics['mae']:.4f}, "
        f"WinLL={full_metrics['win_ll']:.4f}, PodLL={full_metrics['pod_ll']:.4f} | "
        f"H1 PitAUC={full_metrics['h1_will_pit_auc']:.4f}, LapsMAE={full_metrics['h1_laps_until_mae']:.3f}",
        flush=True,
    )

    tasks: list[dict[str, Any]] = []
    # 1. Leave-one-subgroup-out tasks
    for name, feats in SUBGROUPS.items():
        fset = set(feats)
        tasks.append(
            {
                "label": f"-{name} ({len(feats)})",
                "group": "subgroup_removal",
                "h1_features": [c for c in HEAD1_FEATURES if c not in fset],
                "h2_features": [c for c in HEAD2_FEATURES if c not in fset],
                "start_val_year": config.WALK_FORWARD_START_YEAR,
                "n_jobs": args.threads_per_worker,
                "use_residual": "lap_position" not in fset,
                "precomputed_h1": None,
            }
        )

    # 2. Candidate architecture tasks (all include Head 1 meta-features in Head 2)
    for name, h1_feats in CANDIDATE_ARCHITECTURES.items():
        tasks.append(
            {
                "label": name,
                "group": "candidate_arch",
                "h1_features": h1_feats,
                "h2_features": h1_feats + list(HEAD1_META_COLUMNS),
                "start_val_year": config.WALK_FORWARD_START_YEAR,
                "n_jobs": args.threads_per_worker,
                "use_residual": True,
                "precomputed_h1": None,
            }
        )

    results: list[dict[str, Any]] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(DEFAULT_TRAIN_CACHE_PATH,)
    ) as pool:
        futs = [pool.submit(_worker_ablate_model_b, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            item = fut.result()
            results.append(item)
            m = item["metrics"]
            print(
                f"  [{idx:>2}/{len(tasks)}] {item['removed_feature']:<38} ({item['elapsed']:>5.1f}s) -> "
                f"rho={m['rho']:.4f} ({m['rho']-full_metrics['rho']:+.4f}), "
                f"MAE={m['mae']:.4f} ({m['mae']-full_metrics['mae']:+.4f}), "
                f"WinLL={m['win_ll']:.4f} ({m['win_ll']-full_metrics['win_ll']:+.4f}), "
                f"PodLL={m['pod_ll']:.4f} ({m['pod_ll']-full_metrics['pod_ll']:+.4f}) | "
                f"H1 AUC={m['h1_will_pit_auc']:.4f} MAE={m['h1_laps_until_mae']:.3f}",
                flush=True,
            )

    comp_df = build_lofo_comparison_df(full_metrics, results, extra_metric_keys=HEAD1_EXTRA_METRICS)
    elapsed = time.time() - t0
    csv_path, _ = save_results(
        "model_b_subgroups",
        comp_df,
        {
            "model": "Model B (Subgroups & Candidate Architectures)",
            "validation_method": "Expanding-Window Walk-Forward CV",
            "val_years": val_years,
            "elapsed_seconds": round(elapsed, 2),
        },
        results_dir=RESULTS_DIR,
    )
    print_lofo_table(f"Model B Subgroup & Architecture Walk-Forward CV ({val_years[0]}-{val_years[-1]})", comp_df)
    print(f"\nSaved to {csv_path} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
