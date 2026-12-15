"""Run Walk-Forward LOFO feature validation for Model A, Model A+, and Model B (ignoring Model C)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.generate_report import generate_summary_report
from feature_validation.validate_model_a import validate_model_a
from feature_validation.validate_model_a_plus import validate_model_a_plus
from feature_validation.validate_model_b import validate_model_b


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Walk-Forward Leave-One-Feature-Out validation across Model A, Model A+, and Model B."
    )
    parser.add_argument(
        "--model-b-mode",
        choices=["groups", "features", "all", "skip"],
        default="all",
        help="Model B ablation granularity.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Worker processes for Model A+ / Model B.")
    parser.add_argument("--threads-per-worker", type=int, default=2, help="LightGBM threads per worker for Model B.")
    args = parser.parse_args()

    validate_model_a()
    validate_model_a_plus(max_workers=args.workers)
    if args.model_b_mode != "skip":
        validate_model_b(
            mode=args.model_b_mode,
            max_workers=args.workers,
            n_jobs_per_worker=args.threads_per_worker,
        )
    generate_summary_report()


if __name__ == "__main__":
    main()
