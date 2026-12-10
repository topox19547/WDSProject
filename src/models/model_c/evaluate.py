"""Sequential race-by-race expanding-window backtest for Model C."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.data.ingest import sync_up_to
from src.models.model_b.evaluate import _print_head1_and_head2_report, _snapshot_metrics
from src.models.model_b.model import (
    _platt_podium_per_snapshot,
    _softmax_per_snapshot,
    make_snapshot_keys,
)
from src.models.model_c.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_MASTER_CACHE_PATH,
    build_or_load_master_dataset,
)
from src.models.model_c.model import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DECAY_PER_SEASON,
    fit_or_load_model_c,
    predict_model_c,
    slice_training_before,
)


def run_sequential_backtest(
    df_master: pd.DataFrame,
    target_year: int,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
    retrain_every: int = 1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    show_per_race: bool = True,
) -> pd.DataFrame:
    """Evaluate Model C sequentially across every classified race in ``target_year``.

    For each race ``r`` (retraining every ``retrain_every`` rounds, default 1 = every single race),
    fits Model C strictly on all classified races with ``race_idx < r`` and evaluates on all laps of ``r``.
    """
    df_yr = df_master.loc[
        (df_master["year"] == int(target_year))
        & df_master["is_classified_race"].astype(bool)
        & df_master["final_position"].notna()
    ].copy()
    if df_yr.empty:
        raise ValueError(f"No classified races found for {target_year} in master dataset.")

    race_order = (
        df_yr[["race_idx", "round", "session_key"]]
        .drop_duplicates()
        .sort_values(["race_idx", "round", "session_key"])
        .reset_index(drop=True)
    )

    n_races = len(race_order)
    print(
        f"\n=== Model C Sequential Expanding Backtest: {target_year} "
        f"({n_races} races, retrain_every={retrain_every}, decay={decay_per_season}) ==="
    )

    eval_frames: list[pd.DataFrame] = []
    current_bundle: dict | None = None
    win_lr: LogisticRegression | None = None
    pod_lr: LogisticRegression | None = None

    for idx, row in race_order.iterrows():
        sk = str(row["session_key"])
        rnd = int(row["round"])
        df_train, df_race = slice_training_before(df_master, sk)

        if current_bundle is None or (idx % max(int(retrain_every), 1) == 0):
            current_bundle, cache_hit, _ = fit_or_load_model_c(
                df_train=df_train,
                cache_dir=cache_dir,
                decay_per_season=decay_per_season,
                use_cache=use_cache,
            )
            win_lr = LogisticRegression(random_state=42).fit(
                df_train[["lap_position", "race_progress"]], df_train["is_winner"].astype(int)
            )
            pod_lr = LogisticRegression(random_state=42).fit(
                df_train[["lap_position", "race_progress"]], df_train["is_podium"].astype(int)
            )
            tag = "cache" if cache_hit else "fit"
            print(f"  [R{rnd:02d}] {sk:<30} trained on {df_train['session_key'].nunique():>3} prior races ({tag})")

        assert current_bundle is not None and win_lr is not None and pod_lr is not None
        preds = predict_model_c(df_race, current_bundle)

        snap_te = make_snapshot_keys(df_race)
        p_win_live = _softmax_per_snapshot(
            snap_te, win_lr.decision_function(df_race[["lap_position", "race_progress"]]), temperature=1.0
        )
        p_pod_live = _platt_podium_per_snapshot(
            snap_te,
            pod_lr.decision_function(df_race[["lap_position", "race_progress"]]),
            1.0,
            0.0,
            p_win=p_win_live,
        )

        out = df_race[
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
        eval_frames.append(out)

    df_all = pd.concat(eval_frames, ignore_index=True)
    _print_head1_and_head2_report(df_all, title_suffix=f"{target_year} Sequential Model C")

    if show_per_race:
        print(f"\n--- Per-Race Breakdown ({target_year}, Model C Sequential) ---")
        print(
            f"  {'Rd':<3} {'Race':<28} {'Laps':>4} | {'rho(C)':>7} {'rho(L)':>7} | "
            f"{'MAE(C)':>6} {'MAE(L)':>6} | {'Win(C)':>6} {'Pod(C)':>6}"
        )
        print("  " + "-" * 86)
        for (rnd, sk), grp in df_all.groupby(["round", "session_key"], sort=True):
            mc = _snapshot_metrics(grp, grp["pred_pos"].to_numpy(), grp["p_win"].to_numpy(), grp["p_pod"].to_numpy())
            ml = _snapshot_metrics(
                grp, grp["lap_position"].to_numpy(), grp["p_win_live_base"].to_numpy(), grp["p_pod_live_base"].to_numpy()
            )
            n_laps = int(grp["lap_number"].nunique())
            print(
                f"  R{int(rnd):02d} {str(sk):<28} {n_laps:>4} | "
                f"{mc['rho']:>7.4f} {ml['rho']:>7.4f} | "
                f"{mc['mae']:>6.2f} {ml['mae']:>6.2f} | "
                f"{mc['top1_acc']:>5.1%} {mc['pod_acc']:>5.1%}"
            )

    return df_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequential race-by-race expanding backtest for Model C.")
    parser.add_argument("--years", type=int, nargs="+", default=list(config.EVAL_YEARS))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--master-cache", type=Path, default=DEFAULT_MASTER_CACHE_PATH)
    parser.add_argument("--bundle-cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY_PER_SEASON)
    parser.add_argument("--retrain-every", type=int, default=1, help="Retrain cadence in rounds (1 = every race).")
    parser.add_argument("--sync", action="store_true", help="Sync F1Archive up to max(--years) before evaluating.")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    if args.sync and args.years:
        sync_up_to(max(args.years), cleaned_dir=args.data_dir)

    df_master = build_or_load_master_dataset(
        data_dir=args.data_dir,
        cache_path=args.master_cache,
        refresh=args.refresh_data,
    )
    for yr in args.years:
        run_sequential_backtest(
            df_master=df_master,
            target_year=yr,
            decay_per_season=args.decay,
            retrain_every=args.retrain_every,
            cache_dir=args.bundle_cache_dir,
            use_cache=not args.no_cache,
        )


if __name__ == "__main__":
    main()
