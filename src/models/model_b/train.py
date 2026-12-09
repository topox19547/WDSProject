"""CLI entrypoint to build the lap-by-lap dataset, run Walk-Forward CV, train, and save Model B."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.model_b.evaluate import evaluate_out_of_sample, run_walk_forward_cv
from src.models.model_b.features import (
    DEFAULT_DATA_DIR,
    DEFAULT_PRIORS_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_or_load_eval_year_dataset,
    build_or_load_train_dataset,
)
from src.models.model_b.model import (
    DEFAULT_BUNDLE_PATH,
    fit_model_b,
    load_model_b_bundle,
    save_model_b_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, validate, train, and evaluate Model B (lap-by-lap, configured training years).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--priors-dir", type=Path, default=DEFAULT_PRIORS_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--refresh", action="store_true", help="Rebuild cached Model B parquet dataset.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip Walk-Forward CV and only fit final bundle.")
    parser.add_argument("--eval-only", action="store_true", help="Load existing bundle instead of retraining.")
    parser.add_argument("--eval-years", type=int, nargs="*", default=[], help="Out-of-sample years to evaluate (e.g. 2025).")
    args = parser.parse_args()

    df_18_24 = build_or_load_train_dataset(
        data_dir=args.data_dir,
        cache_path=args.cache,
        priors_dir=args.priors_dir,
        refresh=args.refresh,
    )
    print(
        f"Loaded Model B {config.TRAIN_FIRST_YEAR}-{config.TRAIN_LAST_YEAR} dataset: {len(df_18_24):,} driver-lap rows across "
        f"{df_18_24['session_key'].nunique()} races ({len(df_18_24.columns)} columns)"
    )

    if args.eval_only:
        final_bundle = load_model_b_bundle(args.bundle)
    else:
        if not args.skip_cv:
            run_walk_forward_cv(df_18_24, start_val_year=config.WALK_FORWARD_START_YEAR)

        final_bundle = fit_model_b(df_18_24)
        save_model_b_bundle(final_bundle, args.bundle)
        w_cfg = final_bundle["win_classifier"]
        p_cfg = final_bundle["podium_classifier"]
        print(
            f"\nSaved Model B bundle ({config.TRAIN_FIRST_YEAR}-{config.TRAIN_LAST_YEAR}) to: {args.bundle} "
            f"(T_win(0)={w_cfg['temperature']:.3f}, k_win={w_cfg['temperature_decay']:+.3f} | "
            f"a_pod={p_cfg['slope']:.3f}{p_cfg['slope_progress']:+.3f}*p, "
            f"b_pod={p_cfg['intercept']:+.3f}{p_cfg['intercept_progress']:+.3f}*p)"
        )

    for yr in args.eval_years:
        df_test = build_or_load_eval_year_dataset(
            target_year=yr,
            data_dir=args.data_dir,
            priors_dir=args.priors_dir,
            refresh=args.refresh,
        )
        evaluate_out_of_sample(df_18_24, df_test, final_bundle, target_year=yr)


if __name__ == "__main__":
    main()
