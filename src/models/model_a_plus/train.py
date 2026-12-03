"""CLI entrypoint to build dataset, run Walk-Forward CV, train, and save Model A+."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.model_a_plus.evaluate import evaluate_out_of_sample, run_walk_forward_cv
from src.models.model_a_plus.features import (
    DEFAULT_RAW_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    build_eval_year_dataset,
    build_or_load_train_dataset,
)
from src.models.model_a_plus.model import DEFAULT_BUNDLE_PATH, fit_plus_models, save_plus_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, validate, and train Model A+ (strictly 2018-2024 dataset).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument(
        "--eval-years",
        type=int,
        nargs="*",
        default=[],
        help="Optional out-of-sample years to evaluate in-memory (e.g. 2025 2026).",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    df_18_24 = build_or_load_train_dataset(args.raw_dir, args.cache, refresh=args.refresh)
    print(f"Loaded Model A+ 2018-2024 dataset: {len(df_18_24)} rows across {df_18_24['session_key'].nunique()} races")

    # 1. Expanding-window Temporal Walk-Forward CV (2021-2024)
    run_walk_forward_cv(df_18_24, start_val_year=2021)

    # 2. Fit & save final Model A+ bundle trained strictly on 2018-2024
    final_models = fit_plus_models(df_18_24)
    save_plus_bundle(df_18_24, final_models, args.bundle)
    print(
        f"\nSaved Model A+ bundle (2018-2024) to: {args.bundle} "
        f"(T_win={final_models[1]['temperature']:.3f}, a_pod={final_models[2]['slope']:.3f}, "
        f"b_pod={final_models[2]['intercept']:+.3f})"
    )

    # 3. Optional in-memory out-of-sample evaluation (never saved to training dataset)
    for yr in args.eval_years:
        df_test = build_eval_year_dataset(args.raw_dir, yr)
        evaluate_out_of_sample(df_18_24, df_test, final_models, target_year=yr)


if __name__ == "__main__":
    main()
