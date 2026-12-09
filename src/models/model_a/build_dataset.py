"""Build the Model A (Pre-Race Baseline) training dataset from 2018-2024 f1archive parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.common import (
    CAR_DNF_KEYWORDS,
    DRIVER_DNF_KEYWORDS,
    classify_dnf_status,
    fill_unranked_positions,
    filter_sunday_races,
    load_parquet_table,
    standardize_constructor_id,
)

DEFAULT_RAW_DIRS = (
    config.PROJECT_ROOT / "data" / "raw_training_data",
    config.RAW_DIR,
)
DEFAULT_OUTPUT_PATH = config.DATASETS_DIR / f"model_a_train_{config.TRAIN_TAG}.parquet"


def resolve_raw_dir(raw_dir: Path | None) -> Path:
    """Resolve the raw training data directory."""
    if raw_dir is not None:
        if not raw_dir.exists():
            raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
        return raw_dir

    for candidate in DEFAULT_RAW_DIRS:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_RAW_DIRS)
    raise FileNotFoundError(f"Could not find raw training data directory in: {searched}")


def build_model_a_dataset(raw_dir: Path, output_path: Path) -> pd.DataFrame:
    """Assemble and save the Model A 2018-2024 training parquet dataset."""
    sessions = load_parquet_table(raw_dir, "sessions")
    results = load_parquet_table(raw_dir, "results")
    drivers = load_parquet_table(raw_dir, "drivers")

    races = filter_sunday_races(sessions, config.TRAIN_YEARS)
    race_keys = set(races["session_key"])

    race_results = results.loc[results["session_key"].isin(race_keys)].copy()
    race_drivers = drivers.loc[drivers["session_key"].isin(race_keys)].copy()

    race_results["driver_number_key"] = race_results["driver_number"].astype("string").str.strip()
    race_drivers["driver_number_key"] = race_drivers["driver_number"].astype("string").str.strip()
    race_drivers = race_drivers.drop_duplicates(subset=["session_key", "driver_number_key"])

    driver_cols = ["session_key", "driver_number_key"]
    for col in ("full_name", "name_acronym", "abbreviation", "team_name", "driver_id"):
        if col in race_drivers.columns:
            driver_cols.append(col)

    merged = race_results.merge(
        race_drivers[driver_cols],
        on=["session_key", "driver_number_key"],
        how="left",
        suffixes=("", "_drv"),
    )

    circuit_col = next(
        (c for c in ("circuit_key", "circuit_short_name", "circuit") if c in races.columns),
        None,
    )
    if circuit_col is None:
        raise KeyError("sessions table must contain circuit_key or circuit_short_name")

    session_meta_cols = ["session_key", circuit_col]
    if "year" in races.columns:
        session_meta_cols.append("year")
    date_col = next((c for c in ("date_start", "scheduled_start_utc") if c in races.columns), None)
    if date_col is not None:
        session_meta_cols.append(date_col)

    merged = merged.merge(races[session_meta_cols], on="session_key", how="left")

    # Canonical driver_id: standardized uppercase full_name, fallback to acronym / abbreviation / existing id
    acronym_col = "name_acronym" if "name_acronym" in merged.columns else "abbreviation"
    driver_name = merged["full_name"] if "full_name" in merged.columns else pd.Series(pd.NA, index=merged.index)
    if acronym_col in merged.columns:
        driver_name = driver_name.fillna(merged[acronym_col])
    if "driver_id" in merged.columns:
        driver_name = driver_name.fillna(merged["driver_id"])
    driver_id = driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN")

    # Canonical constructor_id with lineage normalization
    team_col = merged["team_name"] if "team_name" in merged.columns else merged.get("team_name_drv")
    if team_col is None:
        raise KeyError("Neither results nor drivers contains team_name")
    if "team_name_drv" in merged.columns:
        team_col = team_col.fillna(merged["team_name_drv"])
    constructor_id = standardize_constructor_id(team_col)

    # Canonical circuit_key
    circuit_key = merged[circuit_col].astype("string").str.strip().str.upper().fillna("UNKNOWN")

    # Numeric grid_position (pit-lane starters <= 0 or NaN default to 20)
    grid_col = "grid" if "grid" in merged.columns else "grid_position"
    grid_numeric = pd.to_numeric(merged[grid_col], errors="coerce")
    grid_position = grid_numeric.where(grid_numeric > 0, np.nan).fillna(20).astype(int)

    # Targets
    final_position = fill_unranked_positions(merged)
    is_winner = (final_position == 1).astype(int)
    is_podium = (final_position <= 3).astype(int)

    # Diagnostic metadata (not fed as model features)
    status_series = merged["status"] if "status" in merged.columns else pd.Series("", index=merged.index)
    is_driver_dnf, is_car_dnf = classify_dnf_status(status_series)

    dataset = pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int) if "year" in merged.columns else pd.NA,
            "driver_number": merged["driver_number_key"],
            "grid_position": grid_position,
            "driver_id": driver_id.astype("category"),
            "constructor_id": constructor_id.astype("category"),
            "circuit_key": circuit_key.astype("category"),
            "final_position": final_position,
            "is_winner": is_winner,
            "is_podium": is_podium,
            "is_driver_dnf": is_driver_dnf,
            "is_car_dnf": is_car_dnf,
            "status": status_series.astype("string"),
        }
    )

    if date_col and date_col in merged.columns:
        dataset["_sort_date"] = merged[date_col]
        dataset = dataset.sort_values(["year", "_sort_date", "session_key", "final_position"]).drop(
            columns=["_sort_date"]
        )
    else:
        dataset = dataset.sort_values(["session_key", "final_position"])

    dataset = dataset.reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output_path, index=False)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Model A 2018-2024 training dataset.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Path to raw f1archive parquet directory.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output parquet path.")
    args = parser.parse_args()

    raw_dir = resolve_raw_dir(args.raw_dir)
    dataset = build_model_a_dataset(raw_dir, args.output)

    print(f"Loaded raw data from: {raw_dir}")
    print(f"Saved Model A dataset to: {args.output}")
    print(f"Rows: {len(dataset)} | Races (session_key): {dataset['session_key'].nunique()}")
    print(
        f"Unique categories -> driver_id: {dataset['driver_id'].nunique()}, "
        f"constructor_id: {dataset['constructor_id'].nunique()}, "
        f"circuit_key: {dataset['circuit_key'].nunique()}"
    )
    print(
        f"Targets -> winners: {dataset['is_winner'].sum()}, "
        f"podiums: {dataset['is_podium'].sum()}, "
        f"driver_dnfs: {dataset['is_driver_dnf'].sum()}, "
        f"car_dnfs: {dataset['is_car_dnf'].sum()}"
    )


if __name__ == "__main__":
    main()
