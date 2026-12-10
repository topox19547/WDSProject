"""CLI entrypoint to sync F1Archive data, build the Model C master dataset, and pre-warm cutoff bundles."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.ingest import sync_up_to
from src.models.model_c.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_MASTER_CACHE_PATH,
    build_or_load_master_dataset,
)
from src.models.model_c.model import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DECAY_PER_SEASON,
    fit_or_load_model_c,
    slice_training_before,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Model C causal master dataset and fit/cache an expanding-window bundle."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--master-cache", type=Path, default=DEFAULT_MASTER_CACHE_PATH)
    parser.add_argument("--bundle-cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--sync-up-to",
        type=int,
        default=None,
        help="Optional season year to incrementally sync from F1Archive API before building.",
    )
    parser.add_argument(
        "--before-race",
        type=str,
        default=None,
        help="Target session_key (e.g. 2025-british-race) to train strictly before. Defaults to all classified races.",
    )
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY_PER_SEASON)
    parser.add_argument("--refresh-data", action="store_true", help="Rebuild the master lap-by-lap parquet cache.")
    parser.add_argument("--retrain", action="store_true", help="Force refitting even if a cached cutoff bundle exists.")
    args = parser.parse_args()

    if args.sync_up_to is not None:
        sync_up_to(args.sync_up_to, cleaned_dir=args.data_dir)

    df_master = build_or_load_master_dataset(
        data_dir=args.data_dir,
        cache_path=args.master_cache,
        refresh=args.refresh_data,
    )
    print(
        f"Loaded Model C master dataset: {len(df_master):,} driver-lap rows across "
        f"{df_master['session_key'].nunique()} races "
        f"({int(df_master['year'].min())}-{int(df_master['year'].max())})"
    )

    if args.before_race:
        df_train, _ = slice_training_before(df_master, args.before_race)
    else:
        df_train = df_master.loc[
            df_master["is_classified_race"].astype(bool) & df_master["final_position"].notna()
        ].reset_index(drop=True)

    bundle, cache_hit, cache_path = fit_or_load_model_c(
        df_train=df_train,
        cache_dir=args.bundle_cache_dir,
        decay_per_season=args.decay,
        use_cache=True,
        retrain=args.retrain,
    )
    meta = bundle["metadata"]
    status = "loaded from cache" if cache_hit else "fitted and cached"
    print(
        f"Model C bundle {status}: {cache_path}\n"
        f"  Cutoff: {meta['first_train_session']} -> {meta['last_train_session']} "
        f"({meta['n_train_races']} races, {meta['n_train_rows']:,} laps)"
    )


if __name__ == "__main__":
    main()
