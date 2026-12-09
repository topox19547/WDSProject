"""Dataset loading and strictly pre-race feature engineering for Model A+."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.data.clean_training_data import DEFAULT_OUT_DIR, ensure_cleaned_data, require_year
from src.data.vocab import normalize_driver_name, to_model_label
from src.models.common import (
    classify_dnf_status,
    fill_unranked_positions,
    filter_sunday_races,
    load_parquet_table,
)

DEFAULT_RAW_DIR = DEFAULT_OUT_DIR
DEFAULT_TRAIN_CACHE_PATH = config.DATASETS_DIR / f"model_a_plus_train_{config.TRAIN_TAG}.parquet"

BASE_FEATURES = [
    "grid_position",
    "qualifying_rank",
    "qualifying_gap_pct",
    "grid_penalty_delta",
    "drv_roll5_pos",
    "drv_roll10_pos",
    "drv_roll5_grid_gain",
    "drv_roll10_dnf_rate",
    "drv_roll5_q_gap_pct",
    "drv_season_pos",
    "con_roll3_pos",
    "con_roll8_pos",
    "con_roll3_q_gap_pct",
    "con_roll8_q_gap_pct",
    "con_roll8_podium_rate",
    "con_season_pos",
    "con_season_q_gap_pct",
    "circuit_grid_corr",
    "circuit_dnf_rate",
    "driver_id",
    "constructor_id",
    "circuit_key",
]
CATEGORICAL_COLUMNS = ["driver_id", "constructor_id", "circuit_key"]


def _extract_best_qual_ns(df: pd.DataFrame) -> pd.Series:
    """Compute best qualifying lap time in nanoseconds from q1_ns, q2_ns, q3_ns."""
    q_cols = [c for c in ("q1_ns", "q2_ns", "q3_ns") if c in df.columns]
    if not q_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    q_mat = df[q_cols].apply(pd.to_numeric, errors="coerce")
    q_mat = q_mat.where(q_mat > 0, np.nan)
    return q_mat.min(axis=1)


def _resolve_data_dir(raw_dir: Path) -> Path:
    """Ensure cleaned-training-data exists when requested, or prefer cleaned sibling when raw is passed."""
    cleaned_sibling = raw_dir.parent / "cleaned-training-data"
    if raw_dir.name in ("raw-training-data", "raw_training_data") and cleaned_sibling.exists():
        return cleaned_sibling
    if raw_dir.name == "cleaned-training-data":
        ensure_cleaned_data(raw_dir)
    return raw_dir


def load_race_results(raw_dir: Path, years: Iterable[int] | None = None) -> pd.DataFrame:
    """Load race + qualifying results for ``years`` from the cleaned parquet files.

    Every season (static export or API) comes from the same cleaned tables, so training and
    evaluation seasons share one code path. ``years=None`` loads the training window.
    """
    years = tuple(config.TRAIN_YEARS if years is None else years)
    data_dir = _resolve_data_dir(raw_dir)
    sessions = load_parquet_table(data_dir, "sessions")
    results = load_parquet_table(data_dir, "results")
    drivers = load_parquet_table(data_dir, "drivers")

    races = filter_sunday_races(sessions, years)
    race_keys = set(races["session_key"])

    # Match qualifying sessions by (year, round)
    qual_mask = sessions["session_kind"].astype("string").str.strip().str.lower() == "qualifying"
    quals = sessions.loc[qual_mask & sessions["year"].isin(list(years))].copy()
    qual_results = results.loc[results["session_key"].isin(set(quals["session_key"]))].copy()
    qual_results = qual_results.merge(
        quals[["session_key", "year", "round"]].drop_duplicates("session_key"),
        on="session_key",
        how="left",
    )
    qual_results["driver_number_key"] = qual_results["driver_number"].astype("string").str.strip()
    qual_results["q_best_ns"] = _extract_best_qual_ns(qual_results)
    qual_lookup = qual_results[["year", "round", "driver_number_key", "q_best_ns"]].drop_duplicates(
        ["year", "round", "driver_number_key"]
    )

    race_res = results.loc[results["session_key"].isin(race_keys)].copy()
    race_drv = drivers.loc[drivers["session_key"].isin(race_keys)].copy()
    race_res["driver_number_key"] = race_res["driver_number"].astype("string").str.strip()
    race_drv["driver_number_key"] = race_drv["driver_number"].astype("string").str.strip()
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    drv_cols = ["session_key", "driver_number_key"] + [
        c for c in ("full_name", "name_acronym", "abbreviation", "team_name", "constructor_id") if c in race_drv.columns
    ]
    merged = race_res.merge(
        race_drv[drv_cols], on=["session_key", "driver_number_key"], how="left", suffixes=("", "_drv")
    )
    merged = merged.merge(
        races[["session_key", "year", "round", "circuit_key"]].drop_duplicates("session_key"),
        on="session_key",
        how="left",
    )
    merged = merged.merge(qual_lookup, on=["year", "round", "driver_number_key"], how="left")

    driver_name = merged["full_name"].fillna(merged.get("abbreviation", pd.Series(pd.NA, index=merged.index)))
    if "driver_id" in merged.columns:
        driver_name = driver_name.fillna(merged["driver_id"])

    if "constructor_id" in merged.columns:
        con_src = merged["constructor_id"].fillna(merged.get("constructor_id_drv", pd.Series(pd.NA, index=merged.index)))
        con_src = con_src.fillna(merged["team_name"])
    else:
        con_src = (
            merged["team_name"].fillna(merged["team_name_drv"])
            if "team_name_drv" in merged.columns
            else merged["team_name"]
        )

    grid_num = pd.to_numeric(merged["grid_position"], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = fill_unranked_positions(merged)

    return pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int),
            "round": merged["round"].astype(int),
            "driver_id": normalize_driver_name(driver_name),
            "constructor_id": to_model_label(con_src),
            "circuit_key": merged["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "grid_position": grid_position,
            "q_best_ns": merged["q_best_ns"].astype(float),
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": merged["status"].astype("string"),
        }
    )


def engineer_pre_race_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-race qualifying pace, rolling form, and circuit features."""
    df = df.sort_values(["year", "round", "session_key", "final_position"]).reset_index(drop=True)

    # 1. Qualifying pace gap (%) & grid penalty delta with fallback when qualifying is missing
    pole_ns = df.groupby("session_key")["q_best_ns"].transform("min")
    df["qualifying_gap_pct"] = ((df["q_best_ns"] - pole_ns) / pole_ns) * 100.0
    raw_q_rank = df.groupby("session_key")["q_best_ns"].rank(method="min")
    df["qualifying_rank"] = raw_q_rank.fillna(df["grid_position"].astype(float))
    df["grid_penalty_delta"] = (df["grid_position"] - df["qualifying_rank"]).fillna(0.0)

    # DNF flag & grid gain for historical rolling rates
    is_drv_dnf, is_car_dnf = classify_dnf_status(df["status"])
    df["is_dnf"] = ((is_drv_dnf == 1) | (is_car_dnf == 1)).astype(float)
    df["grid_gain"] = (df["grid_position"] - df["final_position"]).astype(float)

    # 2. Strictly lagged Driver Rolling Form (shift(1) per driver)
    drv_grp = df.groupby("driver_id", sort=False)
    df["drv_roll5_pos"] = drv_grp["final_position"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_roll10_pos"] = drv_grp["final_position"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df["drv_roll5_grid_gain"] = drv_grp["grid_gain"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_roll10_dnf_rate"] = drv_grp["is_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df["drv_roll5_q_gap_pct"] = drv_grp["qualifying_gap_pct"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )

    drv_yr_grp = df.groupby(["year", "driver_id"], sort=False)
    df["drv_season_pos"] = drv_yr_grp["final_position"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())

    # 3. Strictly lagged Constructor Rolling Form (aggregate per race first to avoid teammate leakage)
    con_race = (
        df.groupby(["year", "round", "session_key", "constructor_id"], as_index=False, sort=False)
        .agg(
            con_pos=("final_position", "mean"),
            con_q_gap=("qualifying_gap_pct", "mean"),
            con_pod=("is_podium", "mean"),
        )
        .sort_values(["year", "round", "session_key", "constructor_id"])
        .reset_index(drop=True)
    )
    c_grp = con_race.groupby("constructor_id", sort=False)
    con_race["con_roll3_pos"] = c_grp["con_pos"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    con_race["con_roll8_pos"] = c_grp["con_pos"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    con_race["con_roll3_q_gap_pct"] = c_grp["con_q_gap"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    con_race["con_roll8_q_gap_pct"] = c_grp["con_q_gap"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    con_race["con_roll8_podium_rate"] = c_grp["con_pod"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())

    c_yr_grp = con_race.groupby(["year", "constructor_id"], sort=False)
    con_race["con_season_pos"] = c_yr_grp["con_pos"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    con_race["con_season_q_gap_pct"] = c_yr_grp["con_q_gap"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    df = df.merge(
        con_race[
            [
                "session_key",
                "constructor_id",
                "con_roll3_pos",
                "con_roll8_pos",
                "con_roll3_q_gap_pct",
                "con_roll8_q_gap_pct",
                "con_roll8_podium_rate",
                "con_season_pos",
                "con_season_q_gap_pct",
            ]
        ],
        on=["session_key", "constructor_id"],
        how="left",
    )

    # 4. Strictly lagged Circuit Overtaking Profile with Empirical Bayes shrinkage (k=2)
    race_meta = (
        df.groupby(["year", "round", "session_key", "circuit_key"], as_index=False, sort=False)
        .agg(dnf_rate=("is_dnf", "mean"))
        .sort_values(["year", "round", "session_key"])
        .reset_index(drop=True)
    )
    corrs = {}
    for sk, grp in df.groupby("session_key", sort=False):
        if grp["grid_position"].nunique() <= 1 or grp["final_position"].nunique() <= 1:
            corrs[sk] = np.nan
        else:
            rho, _ = spearmanr(grp["grid_position"], grp["final_position"])
            corrs[sk] = float(rho) if pd.notna(rho) else np.nan
    race_meta["race_grid_corr"] = race_meta["session_key"].map(corrs)

    circ_grp = race_meta.groupby("circuit_key", sort=False)
    race_meta["circuit_grid_corr"] = circ_grp["race_grid_corr"].transform(
        lambda s: (s.shift(1).expanding(min_periods=1).sum() + 2.0 * 0.62)
        / (s.shift(1).expanding(min_periods=1).count() + 2.0)
    ).fillna(0.62)
    race_meta["circuit_dnf_rate"] = circ_grp["dnf_rate"].transform(
        lambda s: (s.shift(1).expanding(min_periods=1).sum() + 2.0 * 0.15)
        / (s.shift(1).expanding(min_periods=1).count() + 2.0)
    ).fillna(0.15)

    df = df.merge(
        race_meta[["session_key", "circuit_grid_corr", "circuit_dnf_rate"]],
        on="session_key",
        how="left",
    )

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    return df.drop(columns=["q_best_ns", "is_dnf", "grid_gain"])


def build_or_load_train_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_path: Path = DEFAULT_TRAIN_CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    """Build or load the Model A+ training feature dataset (``config.TRAIN_YEARS``)."""
    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        if all(col in df.columns for col in BASE_FEATURES):
            for col in CATEGORICAL_COLUMNS:
                df[col] = df[col].astype("category")
            return df

    df_train = load_race_results(raw_dir, config.TRAIN_YEARS)
    featured = engineer_pre_race_features(df_train)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(cache_path, index=False)
    return featured


def build_eval_year_dataset(raw_dir: Path, target_year: int) -> pd.DataFrame:
    """Strictly lagged pre-race features for ``target_year`` (any season in the cleaned data).

    Rolling-form features chain through every season between the first training season and
    ``target_year``, so each intermediate API season must have been ingested and cleaned
    (``python -m src.data.ingest`` then ``python -m src.data.clean_training_data``).
    """
    cleaned_dir = _resolve_data_dir(raw_dir)
    for yr in range(config.TRAIN_LAST_YEAR + 1, int(target_year) + 1):
        require_year(yr, cleaned_dir)
    if int(target_year) <= config.TRAIN_LAST_YEAR:
        require_year(target_year, cleaned_dir)

    combined = load_race_results(cleaned_dir, config.years_up_to(target_year))
    featured = engineer_pre_race_features(combined)
    out = featured.loc[featured["year"] == target_year].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No completed race results found for {target_year}.")
    return out
