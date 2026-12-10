"""Strictly causal universal lap-by-lap feature pipeline for Model C (all seasons, all GPs)."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.data.clean_training_data import DEFAULT_OUT_DIR, MAX_VALID_SESSION_TS_NS, ensure_cleaned_data
from src.data.vocab import normalize_driver_name, to_model_label
from src.models.common import (
    classify_dnf_status,
    fill_unranked_positions,
    filter_sunday_races,
    load_parquet_table,
)

DEFAULT_DATA_DIR = DEFAULT_OUT_DIR
MASTER_CACHE_VERSION = "v1"
DEFAULT_MASTER_CACHE_PATH = config.DATASETS_DIR / f"model_c_laps_all_{MASTER_CACHE_VERSION}.parquet"

TRACK_SHRINKAGE_K = 3.0
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
RED_FLAG_PIT_MAX_SEC = 90.0
DEFAULT_PIT_LOSS_SEC = 22.0
NEUTRALIZED_PIT_LOSS_FACTOR = 0.55

MODEL_A_PLUS_FEATURES = [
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

# Dynamic lap-by-lap features observable strictly at or before the end of lap t
DYNAMIC_FEATURES = [
    # 1. Normalized pace & car physics (circuit-invariant)
    "lap_duration_clean",
    "pace_ratio_to_field",
    "pace_delta_to_field_sec",
    "pace_delta_to_leader_sec",
    "rolling_3lap_pace_ratio",
    "pace_trend_3lap",
    "sector_1_ratio",
    "sector_2_ratio",
    "sector_3_ratio",
    # 2. Live track position, wall-clock gaps & dirty air
    "lap_position",
    "pos_change_from_grid",
    "gap_to_leader",
    "gap_to_p3",
    "laps_down",
    "interval_ahead",
    "interval_behind",
    "log_interval_ahead",
    "in_dirty_air",
    "dirty_air_streak",
    # 3. Tyre & pit-stop strategy state
    "compound",
    "is_wet_tyre",
    "tyre_age",
    "tyre_age_delta_ahead",
    "tyre_age_delta_behind",
    "stint_number",
    "stops_completed",
    "laps_since_last_pit",
    "mandatory_compound_satisfied",
    "is_pit_in_lap",
    "is_pit_out_lap",
    "rival_undercut_threat",
    "rival_ahead_pitted",
    "effective_pit_loss_sec",
    "projected_pit_rejoin_pos",
    # 4. Race progress, track neutralization, weather & dynamic grid size
    "lap_number",
    "total_race_laps",
    "laps_remaining",
    "race_progress",
    "track_status_clean",
    "is_neutralized",
    "laps_under_sc_cumulative",
    "rainfall",
    "track_temperature",
    "air_temperature",
    "track_temp_delta_5lap",
    "tyre_weather_mismatch",
    "rc_hazard_flag",
    "field_size",
]

HEAD1_META_COLUMNS = [
    "pred_will_pit_again",
    "pred_pit_within_3_laps",
    "pred_laps_until_next_pit",
]

HEAD1_FEATURES = MODEL_A_PLUS_FEATURES + DYNAMIC_FEATURES
HEAD2_FEATURES = HEAD1_FEATURES + HEAD1_META_COLUMNS

CATEGORICAL_COLUMNS = [
    "driver_id",
    "constructor_id",
    "circuit_key",
    "compound",
    "track_status_clean",
]


def _extract_best_qual_ns(df: pd.DataFrame) -> pd.Series:
    """Compute best qualifying lap time in nanoseconds from q1_ns, q2_ns, q3_ns."""
    q_cols = [c for c in ("q1_ns", "q2_ns", "q3_ns") if c in df.columns]
    if not q_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    q_mat = df[q_cols].apply(pd.to_numeric, errors="coerce")
    q_mat = q_mat.where(q_mat > 0, np.nan)
    return q_mat.min(axis=1)


def _classify_track_status_code(series: pd.Series) -> pd.Series:
    """Map F1 per-lap raw track status code string to highest-severity regime."""
    s = series.fillna("").astype(str)
    out = np.full(len(s), "GREEN", dtype=object)
    out = np.where(s.str.contains("2", regex=False), "YELLOW", out)
    out = np.where(s.str.contains("6|7", regex=True), "VSC", out)
    out = np.where(s.str.contains("4", regex=False), "SC", out)
    out = np.where(s.str.contains("5", regex=False), "RED", out)
    return pd.Series(out, index=series.index, dtype="string")


def _compute_streak(mask: pd.Series) -> pd.Series:
    """Compute consecutive True streak length within a single driver's sorted race laps."""
    m = mask.to_numpy(dtype=bool)
    out = np.zeros(len(m), dtype=np.int32)
    run = 0
    for i, flag in enumerate(m):
        run = run + 1 if flag else 0
        out[i] = run
    return pd.Series(out, index=mask.index)


def _compute_mandatory_compound_flag(compounds: pd.Series) -> pd.Series:
    """FIA dry-race rule: satisfied once >= 2 distinct dry compounds or any wet/inter tyre has been used."""
    seen_dry: set[str] = set()
    used_wet = False
    out = np.zeros(len(compounds), dtype=np.int8)
    for i, comp in enumerate(compounds.astype(str)):
        c = comp.strip().upper()
        if c in WET_COMPOUNDS:
            used_wet = True
        elif c and c not in ("UNKNOWN", "NAN", "<NA>"):
            seen_dry.add(c)
        if used_wet or len(seen_dry) >= 2:
            out[i] = 1
    return pd.Series(out, index=compounds.index)


def _compute_pit_targets_for_driver(
    lap_nums: np.ndarray,
    total_laps: int,
    pit_laps: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (has_future_pit, pit_within_3_laps, laps_until_next_pit) for one driver's sorted laps."""
    n = len(lap_nums)
    has_future = np.zeros(n, dtype=np.int8)
    pit_within_3 = np.zeros(n, dtype=np.int8)
    laps_until = np.full(n, np.nan, dtype=np.float64)
    if not pit_laps:
        return has_future, pit_within_3, laps_until

    pit_arr = np.sort(np.asarray(pit_laps, dtype=np.int64))
    idx = np.searchsorted(pit_arr, lap_nums, side="right")
    valid = idx < len(pit_arr)
    has_future[valid] = 1
    deltas = np.where(valid, pit_arr[np.minimum(idx, len(pit_arr) - 1)] - lap_nums, np.nan)
    laps_until[valid] = deltas[valid]
    pit_within_3[valid & (deltas <= 3)] = 1
    return has_future, pit_within_3, laps_until


def _normalize_driver_number_key(series: pd.Series) -> pd.Series:
    """Normalize driver numbers (int, float, or str) into clean string keys like '1', '44'."""
    num = pd.to_numeric(series, errors="coerce")
    s_clean = series.astype("string").str.strip()
    int_str = num.round().astype("Int64").astype("string")
    return int_str.where(num.notna(), s_clean)


def _canonical_circuit_key(races: pd.DataFrame) -> pd.Series:
    """Return stable circuit key string; fall back to normalized circuit/event slug when circuit_key == 0."""
    ck_num = pd.to_numeric(races.get("circuit_key"), errors="coerce")
    ck_str = ck_num.round().astype("Int64").astype("string")

    name_src = (
        races["circuit"].astype("string")
        if "circuit" in races.columns
        else pd.Series(pd.NA, index=races.index, dtype="string")
    )
    if "event_slug" in races.columns:
        name_src = name_src.fillna(races["event_slug"].astype("string"))
    if "session_key" in races.columns:
        name_src = name_src.fillna(races["session_key"].astype("string"))

    def _slug(val: object) -> str:
        if pd.isna(val):
            return "UNKNOWN"
        cleaned = re.sub(r"[^A-Z0-9]+", "_", str(val).strip().upper()).strip("_")
        return f"CIRCUIT_{cleaned}" if cleaned else "UNKNOWN"

    fallback = name_src.map(_slug).astype("string")
    valid_ck = ck_num.notna() & (ck_num > 0)
    return ck_str.where(valid_ck, fallback).fillna("UNKNOWN").astype("string")


def compute_causal_circuit_pit_loss(races: pd.DataFrame, laps: pd.DataFrame) -> pd.Series:
    """Compute strictly lagged (shift-1) Empirical Bayes circuit pit-lane time loss directly from cleaned laps."""
    races_ord = races.sort_values(["year", "round", "session_key"], kind="mergesort").reset_index(drop=True)
    race_keys = set(races_ord["session_key"])

    laps_r = laps.loc[laps["session_key"].isin(race_keys)].copy()
    if laps_r.empty:
        return pd.Series(DEFAULT_PIT_LOSS_SEC, index=races.index, dtype=float)

    laps_r["lap_number"] = pd.to_numeric(laps_r["lap"], errors="coerce")
    laps_r["lap_duration"] = pd.to_numeric(laps_r["lap_time_ns"], errors="coerce").astype(float) / 1e9
    is_red = (
        laps_r["track_status"].fillna("").astype(str).str.contains("5|RED", case=False, regex=True)
        if "track_status" in laps_r.columns
        else pd.Series(False, index=laps_r.index)
    )
    is_out = laps_r["pit_out_ns"].notna() & (laps_r["lap_number"] > 1) & (~is_red)
    is_in = laps_r["pit_in_ns"].notna() & (laps_r["lap_number"] >= 1) & (~is_red)
    laps_r["is_pit_lap"] = is_in | is_out

    clean_mask = (~laps_r["is_pit_lap"]) & (laps_r["lap_number"] > 1) & laps_r["lap_duration"].notna()
    drv_med = (
        laps_r.loc[clean_mask]
        .groupby(["session_key", "driver_number"])["lap_duration"]
        .median()
        .rename("_clean_pace")
    )
    laps_r = laps_r.merge(drv_med, on=["session_key", "driver_number"], how="left")

    pit_laps = laps_r.loc[laps_r["is_pit_lap"] & laps_r["lap_duration"].notna()].copy()
    pit_laps["excess_sec"] = pit_laps["lap_duration"] - pit_laps["_clean_pace"]
    valid_pit = pit_laps.loc[(pit_laps["excess_sec"] > 5.0) & (pit_laps["excess_sec"] < 45.0)]
    race_pit_loss = (
        valid_pit.groupby("session_key")["excess_sec"].median().mul(2.0).rename("_race_pit_loss")
    )

    races_ord["_race_pit_loss"] = races_ord["session_key"].map(race_pit_loss).astype(float)
    races_ord["_ck"] = _canonical_circuit_key(races_ord)

    # Strictly lagged expanding circuit prior with Empirical Bayes shrinkage toward lagged global prior
    grp = races_ord.groupby("_ck", sort=False)["_race_pit_loss"]
    n_visits = grp.transform(lambda s: s.shift(1).expanding(min_periods=1).count()).fillna(0.0)
    circ_sum = grp.transform(lambda s: s.shift(1).expanding(min_periods=1).sum()).fillna(0.0)
    global_prior = (
        races_ord["_race_pit_loss"].shift(1).expanding(min_periods=1).mean().fillna(DEFAULT_PIT_LOSS_SEC)
    )
    causal_loss = (circ_sum + TRACK_SHRINKAGE_K * global_prior) / (n_visits + TRACK_SHRINKAGE_K)
    lookup = pd.Series(causal_loss.to_numpy(dtype=float), index=races_ord["session_key"])
    return races["session_key"].map(lookup).fillna(DEFAULT_PIT_LOSS_SEC).astype(float)


def load_all_race_results(
    data_dir: Path,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Load Sunday GP race + qualifying results across all available seasons with dynamic field_size."""
    ensure_cleaned_data(data_dir)
    sessions = load_parquet_table(data_dir, "sessions")
    results = load_parquet_table(data_dir, "results")
    drivers = load_parquet_table(data_dir, "drivers")

    races = filter_sunday_races(sessions, years=years).copy()
    races["canon_circuit_key"] = _canonical_circuit_key(races)
    race_keys = set(races["session_key"])
    kept_years = set(races["year"].unique())

    # Qualifying lookup by (year, round, driver_number_key)
    qual_mask = sessions["session_kind"].astype("string").str.strip().str.lower() == "qualifying"
    quals = sessions.loc[qual_mask & sessions["year"].isin(kept_years)].copy()
    qual_results = results.loc[results["session_key"].isin(set(quals["session_key"]))].copy()
    qual_results = qual_results.merge(
        quals[["session_key", "year", "round"]].drop_duplicates("session_key"),
        on="session_key",
        how="left",
    )
    qual_results["driver_number_key"] = _normalize_driver_number_key(qual_results["driver_number"])
    qual_results["q_best_ns"] = _extract_best_qual_ns(qual_results)
    qual_lookup = qual_results[["year", "round", "driver_number_key", "q_best_ns"]].drop_duplicates(
        ["year", "round", "driver_number_key"]
    )

    race_res = results.loc[results["session_key"].isin(race_keys)].copy()
    race_drv = drivers.loc[drivers["session_key"].isin(race_keys)].copy()
    race_res["driver_number_key"] = _normalize_driver_number_key(race_res["driver_number"])
    race_drv["driver_number_key"] = _normalize_driver_number_key(race_drv["driver_number"])
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    drv_cols = ["session_key", "driver_number_key"] + [
        c for c in ("full_name", "name_acronym", "abbreviation", "team_name", "constructor_id") if c in race_drv.columns
    ]
    merged = race_res.merge(
        race_drv[drv_cols], on=["session_key", "driver_number_key"], how="left", suffixes=("", "_drv")
    )
    merged = merged.merge(
        races[["session_key", "year", "round", "canon_circuit_key"]].drop_duplicates("session_key"),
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

    # Dynamic field_size per race (20 for 2018-2025, 22 for 2026+, etc.)
    field_size = merged.groupby("session_key")["driver_number_key"].transform("count").astype(int)
    grid_num = pd.to_numeric(merged["grid_position"], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(field_size).astype(int)

    # Detect whether each race has finalized classification vs in-progress/unclassified
    pos_num = pd.to_numeric(merged["position"], errors="coerce")
    status_str = merged["status"].fillna("").astype("string")
    is_unclassified_row = status_str.str.upper() == "UNCLASSIFIED"
    has_ranked = (pos_num.notna() & (~is_unclassified_row)).groupby(merged["session_key"]).transform("any")

    final_pos = pd.Series(np.nan, index=merged.index, dtype=float)
    if has_ranked.any():
        classified_sub = merged.loc[has_ranked]
        final_pos.loc[has_ranked] = fill_unranked_positions(classified_sub).astype(float).to_numpy()

    is_winner = np.where(has_ranked, (final_pos == 1.0).astype(float), np.nan)
    is_podium = np.where(has_ranked, (final_pos <= 3.0).astype(float), np.nan)

    return pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int),
            "round": merged["round"].astype(int),
            "driver_id": normalize_driver_name(driver_name),
            "constructor_id": to_model_label(con_src),
            "circuit_key": merged["canon_circuit_key"].astype("string"),
            "field_size": field_size,
            "grid_position": grid_position,
            "q_best_ns": merged["q_best_ns"].astype(float),
            "final_position": final_pos,
            "is_winner": is_winner,
            "is_podium": is_podium,
            "is_classified_race": has_ranked.astype(bool),
            "status": status_str,
        }
    )


def engineer_causal_pre_race_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly lagged pre-race qualifying, rolling form, and circuit features across all seasons."""
    df = df.sort_values(["year", "round", "session_key", "grid_position", "driver_id"], kind="mergesort").reset_index(
        drop=True
    )

    # 1. Qualifying pace gap (%) & grid penalty delta
    pole_ns = df.groupby("session_key")["q_best_ns"].transform("min")
    df["qualifying_gap_pct"] = ((df["q_best_ns"] - pole_ns) / pole_ns) * 100.0
    raw_q_rank = df.groupby("session_key")["q_best_ns"].rank(method="min")
    df["qualifying_rank"] = raw_q_rank.fillna(df["grid_position"].astype(float))
    df["grid_penalty_delta"] = (df["grid_position"] - df["qualifying_rank"]).fillna(0.0)

    # Historical outcome helpers (NaN for unclassified/in-progress races so rolling windows ignore them)
    is_drv_dnf, is_car_dnf = classify_dnf_status(df["status"])
    df["is_dnf"] = np.where(
        df["is_classified_race"],
        ((is_drv_dnf == 1) | (is_car_dnf == 1)).astype(float),
        np.nan,
    )
    df["grid_gain"] = np.where(
        df["is_classified_race"],
        (df["grid_position"] - df["final_position"]).astype(float),
        np.nan,
    )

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

    # 3. Strictly lagged Constructor Rolling Form (race-aggregated first to prevent teammate leakage)
    con_race = (
        df.groupby(["year", "round", "session_key", "constructor_id"], as_index=False, sort=False)
        .agg(
            con_pos=("final_position", "mean"),
            con_q_gap=("qualifying_gap_pct", "mean"),
            con_pod=("is_podium", "mean"),
        )
        .sort_values(["year", "round", "session_key", "constructor_id"], kind="mergesort")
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
        .sort_values(["year", "round", "session_key"], kind="mergesort")
        .reset_index(drop=True)
    )
    corrs: dict[str, float] = {}
    for sk, grp in df.groupby("session_key", sort=False):
        valid = grp.dropna(subset=["grid_position", "final_position"])
        if valid["grid_position"].nunique() <= 1 or valid["final_position"].nunique() <= 1:
            corrs[str(sk)] = np.nan
        else:
            rho, _ = spearmanr(valid["grid_position"], valid["final_position"])
            corrs[str(sk)] = float(rho) if pd.notna(rho) else np.nan
    race_meta["race_grid_corr"] = race_meta["session_key"].astype(str).map(corrs)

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

    return df.drop(columns=["q_best_ns", "is_dnf", "grid_gain"])


def _assemble_universal_lap_features(
    races: pd.DataFrame,
    race_drv: pd.DataFrame,
    laps: pd.DataFrame,
    stints: pd.DataFrame,
    pit_stops: pd.DataFrame,
    weather: pd.DataFrame,
    race_control: pd.DataFrame,
    df_pre: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal lap-by-lap feature & target assembly across all Sunday GPs."""
    races = races.sort_values(["year", "round", "session_key"], kind="mergesort").reset_index(drop=True)
    races["race_idx"] = np.arange(len(races), dtype=np.int32)
    race_keys = set(races["session_key"])

    race_drv = race_drv.loc[race_drv["session_key"].isin(race_keys)].copy()
    race_drv["driver_number_key"] = _normalize_driver_number_key(race_drv["driver_number"])
    drv_name_src = race_drv["full_name"] if "full_name" in race_drv.columns else pd.Series(pd.NA, index=race_drv.index)
    if "abbreviation" in race_drv.columns:
        drv_name_src = drv_name_src.fillna(race_drv["abbreviation"])
    if "driver_id" in race_drv.columns:
        drv_name_src = drv_name_src.fillna(race_drv["driver_id"])
    race_drv["canon_driver_id"] = normalize_driver_name(drv_name_src)
    if "driver_id" not in race_drv.columns:
        race_drv["driver_id"] = race_drv["canon_driver_id"]
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    # Filter laps to Sunday races and drop incomplete retirement laps with missing position/end time
    df = laps.loc[laps["session_key"].isin(race_keys)].copy()
    df["driver_number_key"] = _normalize_driver_number_key(df["driver_number"])
    df["lap_number"] = pd.to_numeric(df["lap"], errors="coerce")
    df["lap_position"] = pd.to_numeric(df["position"], errors="coerce")
    df["lap_end_ns_num"] = pd.to_numeric(df["lap_end_ns"], errors="coerce")
    df = df.loc[df["lap_position"].notna() & (df["lap_number"] >= 1) & df["lap_end_ns_num"].notna()].copy()
    df["lap_number"] = df["lap_number"].astype(int)
    df["lap_position"] = df["lap_position"].astype(int)
    df = df.drop_duplicates(subset=["session_key", "driver_number_key", "lap_number"], keep="last")

    # Attach canonical driver_id & Jolpica driver_id
    df = df.merge(
        race_drv[["session_key", "driver_number_key", "canon_driver_id", "driver_id"]].rename(
            columns={"driver_id": "jolpica_driver_id"}
        ),
        on=["session_key", "driver_number_key"],
        how="left",
    )
    abbr_fallback = (
        normalize_driver_name(df["abbreviation"])
        if "abbreviation" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    df["driver_id"] = df["canon_driver_id"].fillna(abbr_fallback)

    # Attach race metadata (year, round, race_idx, total_race_laps, causal circuit_pit_loss_sec)
    df = df.merge(
        races[["session_key", "year", "round", "race_idx", "total_race_laps", "circuit_pit_loss_sec"]],
        on="session_key",
        how="left",
    )
    max_lap_seen = df.groupby("session_key")["lap_number"].transform("max")
    df["total_race_laps"] = df["total_race_laps"].fillna(max_lap_seen).astype(int)
    df["total_race_laps"] = np.maximum(df["total_race_laps"], df["lap_number"])

    # Attach pre-race features & optional targets on (session_key, driver_id)
    pre_cols = [
        "session_key",
        "driver_id",
        "field_size",
        "final_position",
        "is_winner",
        "is_podium",
        "is_classified_race",
        "status",
    ] + [c for c in MODEL_A_PLUS_FEATURES if c != "driver_id"]
    df_pre_join = df_pre[pre_cols].copy()
    df_pre_join["driver_id"] = df_pre_join["driver_id"].astype("string")
    df_pre_join = df_pre_join.drop_duplicates(["session_key", "driver_id"])
    df = df.merge(df_pre_join, on=["session_key", "driver_id"], how="inner")

    # Sort deterministically for causal per-driver operations
    df = df.sort_values(["race_idx", "session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)

    # Clean lap durations & sector splits
    lap_time_s = pd.to_numeric(df["lap_time_ns"], errors="coerce").astype(float) / 1e9
    fallback_dur_s = (
        pd.to_numeric(df["lap_end_ns"], errors="coerce").astype(float)
        - pd.to_numeric(df["lap_start_ns"], errors="coerce").astype(float)
    ) / 1e9
    fallback_dur_s = fallback_dur_s.where(fallback_dur_s.between(40.0, 300.0), np.nan)
    df["lap_duration_clean"] = lap_time_s.fillna(fallback_dur_s)

    for sec_idx, src_col in ((1, "s1_ns"), (2, "s2_ns"), (3, "s3_ns")):
        sec_s = pd.to_numeric(df[src_col], errors="coerce").astype(float) / 1e9
        sec_s = sec_s.where(sec_s.between(10.0, 120.0), np.nan)
        df[f"_s{sec_idx}_s"] = sec_s

    df["track_status_clean"] = _classify_track_status_code(df["track_status"])
    df["is_neutralized"] = df["track_status_clean"].isin(["VSC", "SC"]).astype(np.int8)

    df["is_pit_in_lap"] = (df["pit_in_ns"].notna() & (df["lap_number"] >= 1)).astype(np.int8)
    df["is_pit_out_lap"] = (df["pit_out_ns"].notna() & (df["lap_number"] > 1)).astype(np.int8)

    # Normalized Pace & Car Physics (field medians per (session_key, lap_number))
    non_pit_dur = df["lap_duration_clean"].where((df["is_pit_in_lap"] == 0) & (df["is_pit_out_lap"] == 0))
    field_med = non_pit_dur.groupby([df["session_key"], df["lap_number"]]).transform("median")
    field_med = field_med.fillna(df.groupby(["session_key", "lap_number"])["lap_duration_clean"].transform("median"))

    leader_dur_map = (
        df.loc[df["lap_position"] == 1, ["session_key", "lap_number", "lap_duration_clean"]]
        .drop_duplicates(["session_key", "lap_number"])
        .rename(columns={"lap_duration_clean": "_leader_lap_dur"})
    )
    df = df.merge(leader_dur_map, on=["session_key", "lap_number"], how="left")

    df["pace_ratio_to_field"] = (df["lap_duration_clean"] / field_med).clip(0.80, 1.80)
    df["pace_delta_to_field_sec"] = (df["lap_duration_clean"] - field_med).clip(-15.0, 60.0)
    df["pace_delta_to_leader_sec"] = (df["lap_duration_clean"] - df["_leader_lap_dur"]).clip(-15.0, 60.0)

    for sec_idx in (1, 2, 3):
        s_col = f"_s{sec_idx}_s"
        s_med = df.groupby(["session_key", "lap_number"])[s_col].transform("median")
        df[f"sector_{sec_idx}_ratio"] = (df[s_col] / s_med).clip(0.80, 1.80)

    # Rolling 3-lap pace ratio & trend
    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    drv_race_grp = df.groupby(["session_key", "driver_number_key"], sort=False)
    df["rolling_3lap_pace_ratio"] = drv_race_grp["pace_ratio_to_field"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    df["pace_trend_3lap"] = df["pace_ratio_to_field"] - drv_race_grp["pace_ratio_to_field"].shift(2)

    # Live Track Position, Wall-Clock Gaps & Strictly Causal Laps Down
    df["lap_end_s"] = pd.to_numeric(df["lap_end_ns"], errors="coerce").astype(float) / 1e9
    leader_end_s = df.groupby(["session_key", "lap_number"])["lap_end_s"].transform("min")
    df["gap_to_leader"] = (df["lap_end_s"] - leader_end_s).clip(lower=0.0)
    df["pos_change_from_grid"] = df["grid_position"] - df["lap_position"]

    # Strictly causal expanding green-flag median lap time up to lap t
    green_lap_med = (
        df.loc[df["track_status_clean"] == "GREEN"]
        .groupby(["session_key", "lap_number"], as_index=False, sort=True)["lap_duration_clean"]
        .median()
        .rename(columns={"lap_duration_clean": "_green_lap_med"})
    )
    race_lap_index = (
        df[["session_key", "lap_number"]].drop_duplicates().sort_values(["session_key", "lap_number"]).reset_index(drop=True)
    )
    race_lap_index = race_lap_index.merge(green_lap_med, on=["session_key", "lap_number"], how="left")
    race_lap_index["_causal_med_lap_s"] = (
        race_lap_index.groupby("session_key", sort=False)["_green_lap_med"]
        .transform(lambda s: s.expanding(min_periods=1).median())
        .fillna(90.0)
        .clip(lower=50.0)
    )
    df = df.merge(
        race_lap_index[["session_key", "lap_number", "_causal_med_lap_s"]],
        on=["session_key", "lap_number"],
        how="left",
    )
    df["laps_down"] = np.floor(df["gap_to_leader"] / df["_causal_med_lap_s"]).astype(np.int8)

    p3_gap_map = (
        df.loc[df["lap_position"] == 3, ["session_key", "lap_number", "gap_to_leader"]]
        .drop_duplicates(["session_key", "lap_number"])
        .rename(columns={"gap_to_leader": "_p3_gap"})
    )
    df = df.merge(p3_gap_map, on=["session_key", "lap_number"], how="left")
    df["gap_to_p3"] = df["gap_to_leader"] - df["_p3_gap"]

    df = df.sort_values(["session_key", "lap_number", "lap_position"]).reset_index(drop=True)
    lap_grp = df.groupby(["session_key", "lap_number"], sort=False)
    df["interval_ahead"] = lap_grp["gap_to_leader"].diff(1).fillna(0.0).clip(lower=0.0)
    df["interval_behind"] = lap_grp["gap_to_leader"].diff(-1).abs()
    df["log_interval_ahead"] = np.log(np.clip(df["interval_ahead"].to_numpy(dtype=float), 0.0, 10.0) + 0.1)
    df["in_dirty_air"] = ((df["lap_position"] > 1) & (df["interval_ahead"] < 1.2)).astype(np.int8)

    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    df["dirty_air_streak"] = (
        df.groupby(["session_key", "driver_number_key"], sort=False)["in_dirty_air"]
        .transform(_compute_streak)
        .astype(np.int16)
    )

    # Tyre & Stint State (strictly causal backward merge_asof on lap_end_ns; NO future bfill)
    df["compound"] = df["compound"].astype("string").str.strip().str.upper().fillna("UNKNOWN")
    df["_row_id"] = np.arange(len(df))
    df["lap_end_ns_i64"] = pd.to_numeric(df["lap_end_ns"], errors="coerce").astype("int64")

    race_stints = (
        stints.loc[stints["session_key"].isin(race_keys)].copy()
        if stints is not None and not stints.empty and "session_key" in stints.columns
        else pd.DataFrame()
    )
    if not race_stints.empty:
        race_stints["session_key"] = race_stints["session_key"].astype(str)
        race_stints["driver_number_key"] = _normalize_driver_number_key(race_stints["driver_number"]).astype(str)
        race_stints["ts_ns"] = pd.to_numeric(race_stints["ts_ns"], errors="coerce")
        race_stints = race_stints.loc[
            race_stints["ts_ns"].notna()
            & (race_stints["ts_ns"] >= 0)
            & (race_stints["ts_ns"] < MAX_VALID_SESSION_TS_NS)
        ].copy()
        race_stints["ts_ns"] = race_stints["ts_ns"].astype("int64")
        race_stints["_stint_compound"] = race_stints["compound"].astype("string").str.strip().str.upper()
        race_stints = race_stints.sort_values(["ts_ns", "stint"], kind="mergesort")

        laps_for_stint = pd.DataFrame(
            {
                "_row_id": df["_row_id"].to_numpy(),
                "session_key": df["session_key"].astype(str).to_numpy(),
                "driver_number_key": df["driver_number_key"].astype(str).to_numpy(),
                "lap_end_ns_i64": df["lap_end_ns_i64"].to_numpy(),
            }
        ).sort_values("lap_end_ns_i64", kind="mergesort")
        stint_join = pd.merge_asof(
            laps_for_stint,
            race_stints[["session_key", "driver_number_key", "ts_ns", "stint", "stint_age", "start_lap", "_stint_compound"]],
            left_on="lap_end_ns_i64",
            right_on="ts_ns",
            by=["session_key", "driver_number_key"],
            direction="backward",
        ).set_index("_row_id")

        df["stint_number"] = stint_join.loc[df["_row_id"], "stint"].to_numpy()
        stint_age_vals = pd.Series(stint_join.loc[df["_row_id"], "stint_age"].to_numpy(), index=df.index)
        stint_comp_vals = pd.Series(
            stint_join.loc[df["_row_id"], "_stint_compound"].to_numpy(), index=df.index, dtype="string"
        )
        unk_mask = (
            df["compound"].isin(["UNKNOWN", "", "NAN", "<NA>"])
            & stint_comp_vals.notna()
            & (~stint_comp_vals.isin(["UNKNOWN", ""]))
        )
        df.loc[unk_mask, "compound"] = stint_comp_vals.loc[unk_mask]
    else:
        df["stint_number"] = np.nan
        stint_age_vals = pd.Series(np.nan, index=df.index)

    df["tyre_age"] = pd.to_numeric(stint_age_vals, errors="coerce")
    df["is_wet_tyre"] = df["compound"].isin(WET_COMPOUNDS).astype(np.int8)

    # Strictly causal fallback for opening laps before the first stint telemetry message arrived
    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    drv_grp = df.groupby(["session_key", "driver_number_key"], sort=False)
    df["stint_number"] = drv_grp["stint_number"].ffill().fillna(1).astype(int)
    fallback_age = df.groupby(["session_key", "driver_number_key", "stint_number"], sort=False).cumcount() + 1
    df["tyre_age"] = pd.to_numeric(df["tyre_age"], errors="coerce").fillna(fallback_age).clip(lower=0).astype(int)

    df["mandatory_compound_satisfied"] = (
        df.groupby(["session_key", "driver_number_key"], sort=False)["compound"]
        .transform(_compute_mandatory_compound_flag)
        .astype(np.int8)
    )

    # Racing Pit Stops (with fallback to laps.pit_in_ns when Jolpica pit_stops is absent for a session)
    ps = (
        pit_stops.loc[pit_stops["session_key"].isin(race_keys)].copy()
        if pit_stops is not None and not pit_stops.empty and "session_key" in pit_stops.columns
        else pd.DataFrame(columns=["session_key", "driver_id", "lap", "duration_ns"])
    )
    sessions_with_ps: set[str] = set()
    if not ps.empty:
        sessions_with_ps = set(ps["session_key"].dropna().astype(str).unique())
        ps["duration_s"] = pd.to_numeric(ps["duration_ns"], errors="coerce").astype(float) / 1e9
        ps["lap"] = pd.to_numeric(ps["lap"], errors="coerce")
        ps = ps.merge(
            race_drv[["session_key", "driver_id", "driver_number_key"]],
            on=["session_key", "driver_id"],
            how="left",
        )
        lap_red_flag = df[["session_key", "driver_number_key", "lap_number", "track_status_clean"]].rename(
            columns={"lap_number": "lap"}
        )
        ps = ps.merge(lap_red_flag, on=["session_key", "driver_number_key", "lap"], how="left")
        is_green_sc_stop = (
            ps["duration_s"].notna()
            & (ps["duration_s"] > 0.0)
            & (ps["duration_s"] <= RED_FLAG_PIT_MAX_SEC)
            & (ps["track_status_clean"].fillna("GREEN") != "RED")
        )
        racing_pits = ps.loc[is_green_sc_stop, ["session_key", "driver_number_key", "lap"]].dropna().copy()
        racing_pits["lap"] = racing_pits["lap"].astype(int)
        racing_pits["_is_racing_pit_lap"] = 1
        racing_pits = racing_pits.drop_duplicates(["session_key", "driver_number_key", "lap"])
    else:
        racing_pits = pd.DataFrame(columns=["session_key", "driver_number_key", "lap", "_is_racing_pit_lap"])

    # Fallback: for sessions missing from pit_stops table entirely, infer racing stops from laps.pit_in_ns
    missing_ps_mask = ~df["session_key"].astype(str).isin(sessions_with_ps)
    if missing_ps_mask.any():
        inferred = df.loc[
            missing_ps_mask
            & (df["is_pit_in_lap"] == 1)
            & (df["track_status_clean"] != "RED")
            & (df["lap_number"] >= 1)
            & (df["lap_number"] < df["total_race_laps"]),
            ["session_key", "driver_number_key", "lap_number"],
        ].rename(columns={"lap_number": "lap"})
        if not inferred.empty:
            inferred["_is_racing_pit_lap"] = 1
            racing_pits = pd.concat([racing_pits, inferred], ignore_index=True).drop_duplicates(
                ["session_key", "driver_number_key", "lap"]
            )

    df = df.merge(
        racing_pits.rename(columns={"lap": "lap_number"}),
        on=["session_key", "driver_number_key", "lap_number"],
        how="left",
    )
    df["_is_racing_pit_lap"] = df["_is_racing_pit_lap"].fillna(0).astype(np.int8)

    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    drv_grp = df.groupby(["session_key", "driver_number_key"], sort=False)
    df["stops_completed"] = drv_grp["_is_racing_pit_lap"].cumsum().astype(np.int8)

    last_pit_lap = df["lap_number"].where(df["_is_racing_pit_lap"] == 1)
    last_pit_lap = last_pit_lap.groupby([df["session_key"], df["driver_number_key"]]).ffill().fillna(0)
    df["laps_since_last_pit"] = (df["lap_number"] - last_pit_lap).astype(np.int16)
    df["_pitted_last_2_laps"] = (
        drv_grp["_is_racing_pit_lap"].transform(lambda s: s.rolling(2, min_periods=1).max()).astype(np.int8)
    )

    df = df.sort_values(["session_key", "lap_number", "lap_position"]).reset_index(drop=True)
    lap_grp = df.groupby(["session_key", "lap_number"], sort=False)
    age_ahead = lap_grp["tyre_age"].shift(1)
    age_behind = lap_grp["tyre_age"].shift(-1)
    df["tyre_age_delta_ahead"] = (df["tyre_age"] - age_ahead).astype(float)
    df["tyre_age_delta_behind"] = (df["tyre_age"] - age_behind).astype(float)

    behind_pitted_2 = lap_grp["_pitted_last_2_laps"].shift(-1).fillna(0)
    ahead_pitted_2 = lap_grp["_pitted_last_2_laps"].shift(1).fillna(0)
    df["rival_undercut_threat"] = ((behind_pitted_2 == 1) & (df["interval_behind"].fillna(999.0) < 4.0)).astype(np.int8)
    df["rival_ahead_pitted"] = ((ahead_pitted_2 == 1) & (df["interval_ahead"] < 4.0)).astype(np.int8)

    df["effective_pit_loss_sec"] = np.where(
        df["is_neutralized"] == 1,
        df["circuit_pit_loss_sec"] * NEUTRALIZED_PIT_LOSS_FACTOR,
        df["circuit_pit_loss_sec"],
    )

    rejoin_pos = np.empty(len(df), dtype=np.int16)
    gaps_arr = df["gap_to_leader"].to_numpy(dtype=float)
    loss_arr = df["effective_pit_loss_sec"].to_numpy(dtype=float)
    for _, idx in df.groupby(["session_key", "lap_number"], sort=False).groups.items():
        g = gaps_arr[idx]
        g_sorted = np.sort(g)
        target_g = g + loss_arr[idx]
        rejoin_pos[idx] = np.searchsorted(g_sorted, target_g, side="right")
    df["projected_pit_rejoin_pos"] = rejoin_pos

    # Race progress, cumulative neutralization, weather & race control
    df["laps_remaining"] = (df["total_race_laps"] - df["lap_number"]).clip(lower=0).astype(int)
    df["race_progress"] = (df["lap_number"] / np.maximum(df["total_race_laps"], 1)).clip(0.0, 1.0)

    race_lap_sc = (
        df.groupby(["session_key", "lap_number"], as_index=False, sort=True)["is_neutralized"]
        .max()
        .rename(columns={"is_neutralized": "_race_lap_neut"})
    )
    race_lap_sc["laps_under_sc_cumulative"] = (
        race_lap_sc.groupby("session_key", sort=False)["_race_lap_neut"].cumsum().astype(np.int16)
    )
    df = df.merge(
        race_lap_sc[["session_key", "lap_number", "laps_under_sc_cumulative"]],
        on=["session_key", "lap_number"],
        how="left",
    )

    race_weather = (
        weather.loc[weather["session_key"].isin(race_keys)].copy()
        if weather is not None and not weather.empty and "session_key" in weather.columns
        else pd.DataFrame()
    )
    if not race_weather.empty:
        race_weather["session_key"] = race_weather["session_key"].astype(str)
        race_weather["ts_ns"] = pd.to_numeric(race_weather["ts_ns"], errors="coerce")
        race_weather = race_weather.loc[
            race_weather["ts_ns"].notna()
            & (race_weather["ts_ns"] >= 0)
            & (race_weather["ts_ns"] < MAX_VALID_SESSION_TS_NS)
        ].copy()
        race_weather["ts_ns"] = race_weather["ts_ns"].astype("int64")
        race_weather = race_weather.sort_values("ts_ns", kind="mergesort")

        df["_row_id"] = np.arange(len(df))
        laps_for_weather = pd.DataFrame(
            {
                "_row_id": df["_row_id"].to_numpy(),
                "session_key": df["session_key"].astype(str).to_numpy(),
                "lap_end_ns_i64": df["lap_end_ns_i64"].to_numpy(),
            }
        ).sort_values("lap_end_ns_i64", kind="mergesort")
        w_join = pd.merge_asof(
            laps_for_weather,
            race_weather[["session_key", "ts_ns", "rainfall", "track_temp_c", "air_temp_c"]],
            left_on="lap_end_ns_i64",
            right_on="ts_ns",
            by="session_key",
            direction="backward",
        ).set_index("_row_id")

        df["rainfall"] = w_join.loc[df["_row_id"], "rainfall"].fillna(False).astype(np.int8).to_numpy()
        df["track_temperature"] = pd.to_numeric(w_join.loc[df["_row_id"], "track_temp_c"], errors="coerce").to_numpy()
        df["air_temperature"] = pd.to_numeric(w_join.loc[df["_row_id"], "air_temp_c"], errors="coerce").to_numpy()
    else:
        df["rainfall"] = np.int8(0)
        df["track_temperature"] = np.nan
        df["air_temperature"] = np.nan

    race_temp = (
        df.groupby(["session_key", "lap_number"], as_index=False, sort=True)["track_temperature"]
        .median()
        .rename(columns={"track_temperature": "_lap_track_temp"})
    )
    race_temp["track_temp_delta_5lap"] = (
        race_temp["_lap_track_temp"] - race_temp.groupby("session_key", sort=False)["_lap_track_temp"].shift(5)
    )
    df = df.merge(
        race_temp[["session_key", "lap_number", "track_temp_delta_5lap"]],
        on=["session_key", "lap_number"],
        how="left",
    )

    majority_slicks = df.groupby(["session_key", "lap_number"])["is_wet_tyre"].transform("mean") < 0.5
    df["tyre_weather_mismatch"] = (
        ((df["rainfall"] == 1) & (df["is_wet_tyre"] == 0))
        | ((df["rainfall"] == 0) & majority_slicks & (df["is_wet_tyre"] == 1))
    ).astype(np.int8)

    rc = (
        race_control.loc[race_control["session_key"].isin(race_keys)].copy()
        if race_control is not None and not race_control.empty and "session_key" in race_control.columns
        else pd.DataFrame()
    )
    if not rc.empty and "lap" in rc.columns:
        rc_msg = rc["message"].fillna("").astype(str).str.upper()
        rc_flag = rc["flag"].fillna("").astype(str).str.upper()
        is_hazard = (
            rc_flag.isin(["YELLOW", "DOUBLE YELLOW", "RED"])
            | rc_msg.str.contains("STOPPED CAR|DEBRIS|INCIDENT|VIRTUAL SAFETY CAR|SAFETY CAR", regex=True)
        )
        rc_haz_laps = (
            rc.loc[is_hazard & rc["lap"].notna(), ["session_key", "lap"]]
            .drop_duplicates()
            .rename(columns={"lap": "lap_number"})
        )
        rc_haz_laps["lap_number"] = pd.to_numeric(rc_haz_laps["lap_number"], errors="coerce")
        rc_haz_laps = rc_haz_laps.dropna(subset=["lap_number"]).copy()
        rc_haz_laps["lap_number"] = rc_haz_laps["lap_number"].astype(int)
        rc_haz_laps["rc_hazard_flag"] = np.int8(1)
        df = df.merge(rc_haz_laps, on=["session_key", "lap_number"], how="left")
        df["rc_hazard_flag"] = df["rc_hazard_flag"].fillna(0).astype(np.int8)
    else:
        df["rc_hazard_flag"] = np.int8(0)

    # Head 1 Pit-Stop Targets (for historical/classified training rows; NaN for unclassified races)
    df = df.sort_values(["race_idx", "session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    pit_map: dict[tuple[str, str], list[int]] = (
        racing_pits.groupby(["session_key", "driver_number_key"])["lap"].apply(list).to_dict()
        if not racing_pits.empty
        else {}
    )

    has_future_arr = np.zeros(len(df), dtype=np.int8)
    pit_within_3_arr = np.zeros(len(df), dtype=np.int8)
    laps_until_arr = np.full(len(df), np.nan, dtype=np.float64)

    lap_nums_all = df["lap_number"].to_numpy(dtype=np.int64)
    total_laps_all = df["total_race_laps"].to_numpy(dtype=np.int64)
    for key, idx in df.groupby(["session_key", "driver_number_key"], sort=False).groups.items():
        pit_laps = pit_map.get(key, [])
        hf, p3, lu = _compute_pit_targets_for_driver(lap_nums_all[idx], int(total_laps_all[idx[0]]), pit_laps)
        has_future_arr[idx] = hf
        pit_within_3_arr[idx] = p3
        laps_until_arr[idx] = lu

    df["has_future_pit"] = has_future_arr
    df["pit_within_3_laps"] = pit_within_3_arr
    df["laps_until_next_pit"] = laps_until_arr

    keep_cols = (
        [
            "session_key",
            "year",
            "round",
            "race_idx",
            "is_classified_race",
            "driver_number_key",
            "final_position",
            "is_winner",
            "is_podium",
            "status",
            "has_future_pit",
            "pit_within_3_laps",
            "laps_until_next_pit",
        ]
        + HEAD1_FEATURES
    )
    keep_cols = list(dict.fromkeys(keep_cols))
    out = df[keep_cols].rename(columns={"driver_number_key": "driver_number"}).copy()
    out = out.sort_values(["race_idx", "session_key", "lap_number", "lap_position"]).reset_index(drop=True)

    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("category")

    return out


def build_master_lap_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Build the strictly causal master lap-by-lap dataset across all available Sunday GPs."""
    ensure_cleaned_data(data_dir)
    sessions = load_parquet_table(data_dir, "sessions")
    drivers = load_parquet_table(data_dir, "drivers")
    laps = load_parquet_table(data_dir, "laps")
    stints = load_parquet_table(data_dir, "stints")
    pit_stops = load_parquet_table(data_dir, "pit_stops")
    weather = load_parquet_table(data_dir, "weather")
    race_control = load_parquet_table(data_dir, "race_control")

    races = filter_sunday_races(sessions, years=years).copy()
    races["total_race_laps"] = pd.to_numeric(races["total_laps"], errors="coerce")
    races["circuit_pit_loss_sec"] = compute_causal_circuit_pit_loss(races, laps)

    df_raw_pre = load_all_race_results(data_dir, years=years)
    df_pre = engineer_causal_pre_race_features(df_raw_pre)

    return _assemble_universal_lap_features(
        races=races,
        race_drv=drivers,
        laps=laps,
        stints=stints,
        pit_stops=pit_stops,
        weather=weather,
        race_control=race_control,
        df_pre=df_pre,
    )


def build_or_load_master_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_path: Path = DEFAULT_MASTER_CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    """Build or load the cached Model C master lap-by-lap dataset (auto-invalidates when cleaned data updates)."""
    ensure_cleaned_data(data_dir)
    cleaned_marker = data_dir / "sessions.parquet"
    cache_fresh = (
        cache_path.exists()
        and not refresh
        and (not cleaned_marker.exists() or cache_path.stat().st_mtime >= cleaned_marker.stat().st_mtime)
    )
    if cache_fresh:
        df = pd.read_parquet(cache_path)
        required = set(HEAD1_FEATURES) | {"race_idx", "is_classified_race", "session_key"}
        if required.issubset(df.columns):
            for col in CATEGORICAL_COLUMNS:
                df[col] = df[col].astype("category")
            return df

    df = build_master_lap_dataset(data_dir=data_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df
