"""Strictly causal lap-by-lap feature engineering and target construction for Model B."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.clean_training_data import DEFAULT_OUT_DIR, MAX_VALID_SESSION_TS_NS, ensure_cleaned_data
from src.data.f1archive import F1ArchiveClient
from src.models.common import fill_unranked_positions, filter_sunday_races, load_parquet_table
from src.models.model_a_plus.features import (
    BASE_FEATURES as MODEL_A_PLUS_FEATURES,
    DEFAULT_TRAIN_CACHE_PATH as MODEL_A_PLUS_CACHE_PATH,
    _extract_best_qual_ns,
    _normalize_constructor,
    _normalize_driver_name,
    build_or_load_train_dataset as build_or_load_model_a_plus_dataset,
    engineer_pre_race_features,
    load_2018_2024_raw,
)

DEFAULT_DATA_DIR = DEFAULT_OUT_DIR
DEFAULT_PRIORS_DIR = Path("data/processed_priors")
DEFAULT_API_CACHE_DIR = Path("data/api_cache")
DEFAULT_TRAIN_CACHE_PATH = Path("data/datasets/model_b_train_2018_2024.parquet")

WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
RED_FLAG_PIT_MAX_SEC = 90.0
DEFAULT_PIT_LOSS_SEC = 22.0
NEUTRALIZED_PIT_LOSS_FACTOR = 0.55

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
    # 4. Race progress, track neutralization & weather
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
]

HEAD1_META_COLUMNS = [
    "pred_will_pit_again",
    "pred_pit_within_3_laps",
    "pred_laps_until_next_pit",
]

# Head 1 (Pit-Stop Timing) consumes all pre-race Model A+ features + all dynamic race-state features
HEAD1_FEATURES = MODEL_A_PLUS_FEATURES + DYNAMIC_FEATURES

# Head 2 (Final Position, Win & Podium) adds Head 1 out-of-fold pit predictions
HEAD2_FEATURES = HEAD1_FEATURES + HEAD1_META_COLUMNS

CATEGORICAL_COLUMNS = [
    "driver_id",
    "constructor_id",
    "circuit_key",
    "compound",
    "track_status_clean",
]


def _classify_track_status_code(series: pd.Series) -> pd.Series:
    """Map F1 per-lap raw track status code string (e.g. '1', '12', '14', '167') to highest-severity regime."""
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
        if flag:
            run += 1
        else:
            run = 0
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
        elif c and c != "UNKNOWN" and c != "NAN" and c != "<NA>":
            seen_dry.add(c)
        if used_wet or len(seen_dry) >= 2:
            out[i] = 1
    return pd.Series(out, index=compounds.index)


def _compute_pit_targets_for_driver(lap_nums: np.ndarray, total_laps: int, pit_laps: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (has_future_pit, pit_within_3_laps, laps_until_next_pit) for one driver's sorted laps."""
    n = len(lap_nums)
    has_future = np.zeros(n, dtype=np.int8)
    pit_within_3 = np.zeros(n, dtype=np.int8)
    laps_until = np.full(n, np.nan, dtype=np.float64)

    if not pit_laps:
        return has_future, pit_within_3, laps_until

    pit_arr = np.sort(np.asarray(pit_laps, dtype=np.int64))
    # For each lap t, next pit stop is strictly after lap t (pit_lap > t)
    # Wait: if a driver pits at the end of lap t (is_pit_in_lap == 1), that stop already happened on lap t;
    # so from lap t we predict future stops strictly > t.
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


def _build_lagged_circuit_pit_loss(
    races: pd.DataFrame,
    priors_dir: Path,
) -> pd.Series:
    """Load strictly lagged circuit pit-lane time loss from track_features.parquet and 2018-2024 track_summary."""
    out = pd.Series(np.nan, index=races.index, dtype=float)
    tf_path = priors_dir / "track_features.parquet"
    if tf_path.exists():
        tf = pd.read_parquet(tf_path)
        if "session_key" in tf.columns and "circuit_pit_loss_sec" in tf.columns:
            lookup = tf.drop_duplicates("session_key").set_index("session_key")["circuit_pit_loss_sec"]
            out = races["session_key"].map(lookup).astype(float)

    # For out-of-sample years (e.g. 2025+), map circuit name against strictly 2018-2024 track_summary medians
    ts_path = priors_dir / "track_summary.parquet"
    fallback_val = DEFAULT_PIT_LOSS_SEC
    if out.isna().any() and ts_path.exists():
        ts = pd.read_parquet(ts_path)
        if "circuit" in ts.columns and "pit_loss_sec_median" in ts.columns:
            circ_lookup = (
                ts.assign(_ck=ts["circuit"].astype(str).str.strip().str.lower())
                .drop_duplicates("_ck")
                .set_index("_ck")["pit_loss_sec_median"]
            )
            if "circuit" in races.columns:
                mapped = races["circuit"].astype(str).str.strip().str.lower().map(circ_lookup).astype(float)
                out = out.fillna(mapped)
            med_val = float(pd.to_numeric(ts["pit_loss_sec_median"], errors="coerce").median())
            if np.isfinite(med_val):
                fallback_val = med_val

    return out.fillna(fallback_val).astype(float)


def _assemble_lap_by_lap_features(
    races: pd.DataFrame,
    race_drv: pd.DataFrame,
    laps: pd.DataFrame,
    stints: pd.DataFrame,
    pit_stops: pd.DataFrame,
    weather: pd.DataFrame,
    race_control: pd.DataFrame,
    df_pre: pd.DataFrame,
) -> pd.DataFrame:
    """Core strictly causal lap-by-lap feature & target assembly shared by 2018-2024 and API eval seasons."""
    race_keys = set(races["session_key"])

    race_drv = race_drv.loc[race_drv["session_key"].isin(race_keys)].copy()
    race_drv["driver_number_key"] = _normalize_driver_number_key(race_drv["driver_number"])
    drv_name_src = race_drv["full_name"] if "full_name" in race_drv.columns else pd.Series(pd.NA, index=race_drv.index)
    if "abbreviation" in race_drv.columns:
        drv_name_src = drv_name_src.fillna(race_drv["abbreviation"])
    if "driver_id" in race_drv.columns:
        drv_name_src = drv_name_src.fillna(race_drv["driver_id"])
    race_drv["canon_driver_id"] = _normalize_driver_name(drv_name_src)
    if "driver_id" not in race_drv.columns:
        race_drv["driver_id"] = race_drv["canon_driver_id"]
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    # Filter laps to Sunday races and drop incomplete retirement laps with missing official position
    df = laps.loc[laps["session_key"].isin(race_keys)].copy()
    if "lap_start_ns" not in df.columns and "start_ns" in df.columns:
        df["lap_start_ns"] = df["start_ns"]
    if "lap_end_ns" not in df.columns and "end_ns" in df.columns:
        df["lap_end_ns"] = df["end_ns"]
    drv_num_col = "driver_number" if "driver_number" in df.columns else "driver"
    df["driver_number_key"] = _normalize_driver_number_key(df[drv_num_col])
    df["lap_number"] = pd.to_numeric(df["lap"] if "lap" in df.columns else df["lap_number"], errors="coerce")
    df["lap_position"] = pd.to_numeric(df["position"], errors="coerce")
    df["lap_end_ns_num"] = pd.to_numeric(df["lap_end_ns"], errors="coerce")
    df = df.loc[df["lap_position"].notna() & (df["lap_number"] >= 1) & df["lap_end_ns_num"].notna()].copy()
    df["lap_number"] = df["lap_number"].astype(int)
    df["lap_position"] = df["lap_position"].astype(int)
    df = df.drop_duplicates(subset=["session_key", "driver_number_key", "lap_number"], keep="last")

    # Preserve API-supplied tyre_age if present (cleaned-training-data gets tyre_age from stints.parquet)
    has_lap_tyre_age = "tyre_age" in df.columns
    if has_lap_tyre_age:
        df["_lap_tyre_age"] = pd.to_numeric(df["tyre_age"], errors="coerce")

    # Attach canonical driver_id & Jolpica driver_id (needed to join pit_stops)
    df = df.merge(
        race_drv[["session_key", "driver_number_key", "canon_driver_id", "driver_id"]].rename(
            columns={"driver_id": "jolpica_driver_id"}
        ),
        on=["session_key", "driver_number_key"],
        how="left",
    )
    abbr_fallback = (
        _normalize_driver_name(df["abbreviation"])
        if "abbreviation" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    df["driver_id"] = df["canon_driver_id"].fillna(abbr_fallback)

    # Attach race metadata (year, round, total_race_laps, circuit_pit_loss_sec)
    df = df.merge(
        races[["session_key", "year", "round", "total_race_laps", "circuit_pit_loss_sec"]],
        on="session_key",
        how="left",
    )
    # Fallback if total_race_laps is ever missing or exceeded
    max_lap_seen = df.groupby("session_key")["lap_number"].transform("max")
    df["total_race_laps"] = df["total_race_laps"].fillna(max_lap_seen).astype(int)
    df["total_race_laps"] = np.maximum(df["total_race_laps"], df["lap_number"])

    # Attach Model A+ pre-race features & race targets on (session_key, driver_id)
    pre_cols = ["session_key", "driver_id", "final_position", "is_winner", "is_podium", "status"] + [
        c for c in MODEL_A_PLUS_FEATURES if c != "driver_id"
    ]
    df_pre_join = df_pre[pre_cols].copy()
    df_pre_join["driver_id"] = df_pre_join["driver_id"].astype("string")
    df_pre_join = df_pre_join.drop_duplicates(["session_key", "driver_id"])
    df = df.merge(df_pre_join, on=["session_key", "driver_id"], how="inner")

    # Sort deterministically for causal per-driver operations
    df = df.sort_values(["year", "round", "session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)

    # 3. Clean lap durations & sector splits (strictly causal: uses same-lap lap_end_ns - lap_start_ns)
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

    # Track status clean per lap
    df["track_status_clean"] = _classify_track_status_code(df["track_status"])
    df["is_neutralized"] = df["track_status_clean"].isin(["VSC", "SC"]).astype(np.int8)

    # Pit in / out flags (excluding Lap 1 standing start reconnaissance)
    df["is_pit_in_lap"] = (df["pit_in_ns"].notna() & (df["lap_number"] >= 1)).astype(np.int8)
    df["is_pit_out_lap"] = (df["pit_out_ns"].notna() & (df["lap_number"] > 1)).astype(np.int8)

    # 4. Normalized Pace & Car Physics (field medians per (session_key, lap_number))
    non_pit_dur = df["lap_duration_clean"].where((df["is_pit_in_lap"] == 0) & (df["is_pit_out_lap"] == 0))
    field_med = non_pit_dur.groupby([df["session_key"], df["lap_number"]]).transform("median")
    field_med = field_med.fillna(df.groupby(["session_key", "lap_number"])["lap_duration_clean"].transform("median"))

    # Leader lap duration on lap t (position == 1 on that lap)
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

    # Rolling 3-lap pace ratio & trend (strictly causal per driver-race)
    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    drv_race_grp = df.groupby(["session_key", "driver_number_key"], sort=False)
    df["rolling_3lap_pace_ratio"] = drv_race_grp["pace_ratio_to_field"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    df["pace_trend_3lap"] = df["pace_ratio_to_field"] - drv_race_grp["pace_ratio_to_field"].shift(2)

    # 5. Live Track Position, Wall-Clock Gaps & Dirty Air
    df["lap_end_s"] = pd.to_numeric(df["lap_end_ns"], errors="coerce").astype(float) / 1e9
    leader_end_s = df.groupby(["session_key", "lap_number"])["lap_end_s"].transform("min")
    df["gap_to_leader"] = (df["lap_end_s"] - leader_end_s).clip(lower=0.0)
    df["pos_change_from_grid"] = df["grid_position"] - df["lap_position"]

    # Estimate laps down relative to race leader using session median green lap time
    race_med_lookup = (
        df.loc[df["track_status_clean"] == "GREEN"]
        .groupby("session_key")["lap_duration_clean"]
        .median()
    )
    df["_race_med_lap_s"] = df["session_key"].map(race_med_lookup).fillna(90.0).clip(lower=50.0)
    df["laps_down"] = np.floor(df["gap_to_leader"] / df["_race_med_lap_s"]).astype(np.int8)

    # Gap to P3 on lap t
    p3_gap_map = (
        df.loc[df["lap_position"] == 3, ["session_key", "lap_number", "gap_to_leader"]]
        .drop_duplicates(["session_key", "lap_number"])
        .rename(columns={"gap_to_leader": "_p3_gap"})
    )
    df = df.merge(p3_gap_map, on=["session_key", "lap_number"], how="left")
    df["gap_to_p3"] = df["gap_to_leader"] - df["_p3_gap"]

    # Sort by (session_key, lap_number, lap_position) to compute exact intervals ahead/behind
    df = df.sort_values(["session_key", "lap_number", "lap_position"]).reset_index(drop=True)
    lap_grp = df.groupby(["session_key", "lap_number"], sort=False)
    df["interval_ahead"] = lap_grp["gap_to_leader"].diff(1).fillna(0.0).clip(lower=0.0)
    df["interval_behind"] = lap_grp["gap_to_leader"].diff(-1).abs()
    df["log_interval_ahead"] = np.log(np.clip(df["interval_ahead"].to_numpy(dtype=float), 0.0, 10.0) + 0.1)
    df["in_dirty_air"] = ((df["lap_position"] > 1) & (df["interval_ahead"] < 1.2)).astype(np.int8)

    # Dirty-air consecutive streak per (session_key, driver_number_key)
    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    df["dirty_air_streak"] = (
        df.groupby(["session_key", "driver_number_key"], sort=False)["in_dirty_air"]
        .transform(_compute_streak)
        .astype(np.int16)
    )

    # 6. Tyre & Stint State (strictly causal backward merge_asof on lap_end_ns)
    df["compound"] = df["compound"].astype("string").str.strip().str.upper().fillna("UNKNOWN")
    df["_row_id"] = np.arange(len(df))
    df["lap_end_ns_i64"] = pd.to_numeric(df["lap_end_ns"], errors="coerce").astype("int64")

    race_stints = (
        stints.loc[stints["session_key"].isin(race_keys)].copy()
        if stints is not None and not stints.empty and "session_key" in stints.columns
        else pd.DataFrame()
    )
    if not race_stints.empty:
        stint_drv_col = "driver_number" if "driver_number" in race_stints.columns else "driver"
        stint_ts_col = "ts_ns" if "ts_ns" in race_stints.columns else "from_ns"
        race_stints["session_key"] = race_stints["session_key"].astype(str)
        race_stints["driver_number_key"] = _normalize_driver_number_key(race_stints[stint_drv_col]).astype(str)
        race_stints["ts_ns"] = pd.to_numeric(race_stints[stint_ts_col], errors="coerce")
        race_stints = race_stints.loc[
            race_stints["ts_ns"].notna()
            & (race_stints["ts_ns"] >= 0)
            & (race_stints["ts_ns"] < MAX_VALID_SESSION_TS_NS)
        ].copy()
        race_stints["ts_ns"] = race_stints["ts_ns"].astype("int64")
        if "stint_age" not in race_stints.columns:
            race_stints["stint_age"] = np.nan
        if "start_lap" not in race_stints.columns:
            race_stints["start_lap"] = np.nan
        if "compound" in race_stints.columns:
            race_stints["_stint_compound"] = race_stints["compound"].astype("string").str.strip().str.upper()
        else:
            race_stints["_stint_compound"] = pd.NA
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
        stint_comp_vals = pd.Series(stint_join.loc[df["_row_id"], "_stint_compound"].to_numpy(), index=df.index, dtype="string")
        # Backfill UNKNOWN lap compounds from stint compound when available
        unk_mask = df["compound"].isin(["UNKNOWN", "", "NAN", "<NA>"]) & stint_comp_vals.notna() & (~stint_comp_vals.isin(["UNKNOWN", ""]))
        df.loc[unk_mask, "compound"] = stint_comp_vals.loc[unk_mask]
    else:
        df["stint_number"] = np.nan
        stint_age_vals = pd.Series(np.nan, index=df.index)

    if has_lap_tyre_age:
        df["tyre_age"] = pd.to_numeric(stint_age_vals, errors="coerce").fillna(df["_lap_tyre_age"])
    else:
        df["tyre_age"] = pd.to_numeric(stint_age_vals, errors="coerce")

    df["is_wet_tyre"] = df["compound"].isin(WET_COMPOUNDS).astype(np.int8)

    # Fallback for opening laps before the first stint telemetry message arrived
    df = df.sort_values(["session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
    drv_grp = df.groupby(["session_key", "driver_number_key"], sort=False)
    df["stint_number"] = drv_grp["stint_number"].bfill().fillna(1).astype(int)
    fallback_age = df.groupby(["session_key", "driver_number_key", "stint_number"], sort=False).cumcount() + 1
    df["tyre_age"] = pd.to_numeric(df["tyre_age"], errors="coerce").fillna(fallback_age).clip(lower=0).astype(int)

    # Mandatory 2-compound FIA rule indicator (strictly causal cumulative over laps 1..t)
    df["mandatory_compound_satisfied"] = (
        df.groupby(["session_key", "driver_number_key"], sort=False)["compound"]
        .transform(_compute_mandatory_compound_flag)
        .astype(np.int8)
    )

    # 7. Racing Pit Stops (excluding Red-Flag pit passes from pit_stops)
    ps = (
        pit_stops.loc[pit_stops["session_key"].isin(race_keys)].copy()
        if pit_stops is not None and not pit_stops.empty and "session_key" in pit_stops.columns
        else pd.DataFrame(columns=["session_key", "driver_id", "lap", "duration_ns"])
    )
    if not ps.empty:
        ps["duration_s"] = pd.to_numeric(ps["duration_ns"], errors="coerce").astype(float) / 1e9
        ps["lap"] = pd.to_numeric(ps["lap"], errors="coerce")
        if "driver_number" in ps.columns:
            ps["driver_number_key"] = _normalize_driver_number_key(ps["driver_number"])
        else:
            ps["driver_number_key"] = pd.NA
        if ps["driver_number_key"].isna().any() and "driver_id" in ps.columns:
            ps = ps.merge(
                race_drv[["session_key", "driver_id", "driver_number_key"]].rename(
                    columns={"driver_number_key": "_drv_num_lookup"}
                ),
                on=["session_key", "driver_id"],
                how="left",
            )
            ps["driver_number_key"] = ps["driver_number_key"].fillna(ps["_drv_num_lookup"])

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

    # Neighbor tyre age deltas, undercut/overcut threats, and projected pit rejoin position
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

    # Effective pit loss (circuit-specific prior, discounted under VSC/SC) & projected rejoin position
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

    # 8. Race Progress, Cumulative Neutralization, Weather & Race Control Hazards
    df["laps_remaining"] = (df["total_race_laps"] - df["lap_number"]).clip(lower=0).astype(int)
    df["race_progress"] = (df["lap_number"] / df["total_race_laps"]).clip(0.0, 1.0)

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

    # Weather merged strictly backward via merge_asof on lap_end_ns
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

    # 5-lap track temperature delta (computed at race-lap level)
    race_temp = (
        df.groupby(["session_key", "lap_number"], as_index=False, sort=True)["track_temperature"]
        .median()
        .rename(columns={"track_temperature": "_lap_track_temp"})
    )
    race_temp["track_temp_delta_5lap"] = (
        race_temp["_lap_track_temp"] - race_temp.groupby("session_key", sort=False)["_lap_track_temp"].shift(5)
    )
    df = df.merge(race_temp[["session_key", "lap_number", "track_temp_delta_5lap"]], on=["session_key", "lap_number"], how="left")

    # Tyre-weather mismatch flag
    majority_slicks = (df.groupby(["session_key", "lap_number"])["is_wet_tyre"].transform("mean") < 0.5)
    df["tyre_weather_mismatch"] = (
        ((df["rainfall"] == 1) & (df["is_wet_tyre"] == 0))
        | ((df["rainfall"] == 0) & majority_slicks & (df["is_wet_tyre"] == 1))
    ).astype(np.int8)

    # Race control hazard flag on lap t (YELLOW, DOUBLE YELLOW, STOPPED CAR, DEBRIS)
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

    # 9. Head 1 Pit-Stop Targets (computed strictly from future racing pit stops > lap t)
    df = df.sort_values(["year", "round", "session_key", "driver_number_key", "lap_number"]).reset_index(drop=True)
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
    out = out.sort_values(["year", "round", "session_key", "lap_number", "lap_position"]).reset_index(drop=True)

    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("category")

    return out


def build_lap_by_lap_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    priors_dir: Path = DEFAULT_PRIORS_DIR,
    model_a_plus_cache: Path = MODEL_A_PLUS_CACHE_PATH,
    refresh_pre_race: bool = False,
) -> pd.DataFrame:
    """Assemble the strictly causal 2018-2024 lap-by-lap Model B dataset from cleaned-training-data."""
    ensure_cleaned_data(data_dir)

    sessions = load_parquet_table(data_dir, "sessions")
    drivers = load_parquet_table(data_dir, "drivers")
    laps = load_parquet_table(data_dir, "laps")
    stints = load_parquet_table(data_dir, "stints")
    pit_stops = load_parquet_table(data_dir, "pit_stops")
    weather = load_parquet_table(data_dir, "weather")
    race_control = load_parquet_table(data_dir, "race_control")

    races = filter_sunday_races(sessions).copy()
    races["total_race_laps"] = pd.to_numeric(races["total_laps"], errors="coerce")
    races["circuit_pit_loss_sec"] = _build_lagged_circuit_pit_loss(races, priors_dir)

    df_pre = build_or_load_model_a_plus_dataset(data_dir, model_a_plus_cache, refresh=refresh_pre_race)
    return _assemble_lap_by_lap_features(
        races=races,
        race_drv=drivers,
        laps=laps,
        stints=stints,
        pit_stops=pit_stops,
        weather=weather,
        race_control=race_control,
        df_pre=df_pre,
    )


_API_CACHE_TABLES = (
    "sessions",
    "results",
    "qualifying_results",
    "laps",
    "stints",
    "pit_stops",
    "weather",
    "race_control",
)


def fetch_api_season_tables(
    year: int,
    api_cache_dir: Path = DEFAULT_API_CACHE_DIR,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch (or load cached) lap-by-lap race tables for an out-of-sample season from F1Archive API."""
    year_dir = api_cache_dir / str(year)
    if not refresh and all((year_dir / f"{t}.parquet").exists() for t in _API_CACHE_TABLES):
        return {t: pd.read_parquet(year_dir / f"{t}.parquet") for t in _API_CACHE_TABLES}

    client = F1ArchiveClient()
    season = client.get_season(year)
    gp_events = [e for e in season.get("events", []) if not e.get("is_testing")]

    sessions_rows: list[dict[str, object]] = []
    results_frames: list[pd.DataFrame] = []
    qual_frames: list[pd.DataFrame] = []
    laps_frames: list[pd.DataFrame] = []
    stints_frames: list[pd.DataFrame] = []
    pits_frames: list[pd.DataFrame] = []
    weather_frames: list[pd.DataFrame] = []
    rc_frames: list[pd.DataFrame] = []

    print(f"Fetching {year} season telemetry from F1Archive API ({len(gp_events)} events)...")
    for event in gp_events:
        slug = event["slug"]
        rnd = int(event.get("round", 0))
        sessions_list = event.get("sessions", [])
        session_slugs = {(s.get("slug") or s.get("session_slug") or s.get("name", "")).lower() for s in sessions_list}
        if "race" not in session_slugs:
            continue

        try:
            race_res = client.get_session_results(year, slug, "race")
        except Exception:
            continue
        if race_res.empty:
            continue

        try:
            race_laps = client.get_session_laps(year, slug, "race", convert_durations=False)
        except Exception:
            continue
        if race_laps.empty:
            continue

        session_key = f"{year}-{slug}-race"
        race_res = race_res.copy()
        race_res["session_key"] = session_key
        race_res["year"] = year
        race_res["round"] = rnd
        race_res["circuit"] = str(event.get("circuit", "UNKNOWN")).strip()
        race_res["circuit_key"] = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()
        results_frames.append(race_res)

        total_laps = pd.to_numeric(race_res.get("laps"), errors="coerce").max()
        if pd.isna(total_laps):
            total_laps = pd.to_numeric(race_laps.get("lap"), errors="coerce").max()
        sessions_rows.append(
            {
                "session_key": session_key,
                "year": year,
                "round": rnd,
                "slug": slug,
                "circuit": str(event.get("circuit", "UNKNOWN")).strip(),
                "circuit_key": str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper(),
                "total_laps": int(total_laps) if pd.notna(total_laps) else 0,
            }
        )

        # Qualifying results (for Model A+ pre-race features)
        if "qualifying" in session_slugs:
            try:
                q_res = client.get_session_results(year, slug, "qualifying")
                if not q_res.empty:
                    q_res = q_res.copy()
                    q_res["session_key"] = session_key
                    q_res["year"] = year
                    q_res["round"] = rnd
                    qual_frames.append(q_res)
            except Exception:
                pass

        race_laps = race_laps.copy()
        race_laps["session_key"] = session_key
        laps_frames.append(race_laps)

        for ep_name, target_list, fn in (
            ("stints", stints_frames, lambda s=slug: client.get_stints(year, s, "race")),
            ("pit_stops", pits_frames, lambda s=slug: client.get_pit_stops(year, s, "race")),
            ("weather", weather_frames, lambda s=slug: client.get_weather(year, s, "race")),
            ("race_control", rc_frames, lambda s=slug: client.get_race_control(year, s, "race")),
        ):
            try:
                tbl = fn()
                if not tbl.empty:
                    tbl = tbl.copy()
                    tbl["session_key"] = session_key
                    target_list.append(tbl)
            except Exception:
                pass

        print(f"  [R{rnd:02d}] {session_key}: {len(race_laps)} laps")

    if not sessions_rows:
        raise ValueError(f"No completed races with lap data found for {year}.")

    tables = {
        "sessions": pd.DataFrame(sessions_rows),
        "results": pd.concat(results_frames, ignore_index=True),
        "qualifying_results": pd.concat(qual_frames, ignore_index=True) if qual_frames else pd.DataFrame(columns=["session_key", "driver_number"]),
        "laps": pd.concat(laps_frames, ignore_index=True),
        "stints": pd.concat(stints_frames, ignore_index=True) if stints_frames else pd.DataFrame(columns=["session_key"]),
        "pit_stops": pd.concat(pits_frames, ignore_index=True) if pits_frames else pd.DataFrame(columns=["session_key"]),
        "weather": pd.concat(weather_frames, ignore_index=True) if weather_frames else pd.DataFrame(columns=["session_key"]),
        "race_control": pd.concat(rc_frames, ignore_index=True) if rc_frames else pd.DataFrame(columns=["session_key"]),
    }

    year_dir.mkdir(parents=True, exist_ok=True)
    for name, df_tbl in tables.items():
        # Convert object columns that mix None/str cleanly before writing parquet
        out_tbl = df_tbl.copy()
        for col in out_tbl.columns:
            if out_tbl[col].dtype == object:
                out_tbl[col] = out_tbl[col].astype("string")
        out_tbl.to_parquet(year_dir / f"{name}.parquet", index=False)

    print(f"Cached {year} API tables ({len(sessions_rows)} races) to: {year_dir}")
    return tables


def _impute_zero_circuit_keys(raw: pd.DataFrame, data_dir: Path) -> pd.Series:
    """Impute circuit_key == '0' in API responses using known circuit -> circuit_key from cleaned sessions."""
    ck = raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN")
    zero_mask = ck.isin(["0", "", "UNKNOWN", "NAN", "<NA>"])
    if zero_mask.any() and "circuit" in raw.columns:
        sess_path = data_dir / "sessions.parquet"
        if sess_path.exists():
            hist_s = pd.read_parquet(sess_path, columns=["circuit", "circuit_key"])
            hist_s = hist_s.loc[pd.to_numeric(hist_s["circuit_key"], errors="coerce").fillna(0) > 0].copy()
            lookup = (
                hist_s.assign(_c=hist_s["circuit"].astype(str).str.strip().str.lower())
                .drop_duplicates("_c")
                .set_index("_c")["circuit_key"]
                .astype(int)
                .astype(str)
            )
            imputed = raw.loc[zero_mask, "circuit"].astype(str).str.strip().str.lower().map(lookup)
            ck = ck.mask(zero_mask & imputed.notna(), imputed.astype("string"))
    return ck


def _format_api_results_for_pre_race(
    results_tbl: pd.DataFrame,
    qual_tbl: pd.DataFrame | None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Normalize cached API race + qualifying results into Model A+ raw schema."""
    raw = results_tbl.copy()
    raw["driver_number_key"] = _normalize_driver_number_key(raw["driver_number"])
    if qual_tbl is not None and not qual_tbl.empty:
        q = qual_tbl.copy()
        q["driver_number_key"] = _normalize_driver_number_key(q["driver_number"])
        q["q_best_ns"] = _extract_best_qual_ns(q)
        q_lookup = q[["session_key", "driver_number_key", "q_best_ns"]].drop_duplicates(["session_key", "driver_number_key"])
        raw = raw.merge(q_lookup, on=["session_key", "driver_number_key"], how="left")
    else:
        raw["q_best_ns"] = np.nan

    driver_name = raw["full_name"] if "full_name" in raw.columns else pd.Series(pd.NA, index=raw.index)
    if "abbreviation" in raw.columns:
        driver_name = driver_name.fillna(raw["abbreviation"])
    if "name_acronym" in raw.columns:
        driver_name = driver_name.fillna(raw["name_acronym"])
    if "driver_id" in raw.columns:
        driver_name = driver_name.fillna(raw["driver_id"])

    grid_col = "grid" if "grid" in raw.columns else "grid_position"
    grid_num = pd.to_numeric(raw[grid_col], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = fill_unranked_positions(raw)

    return pd.DataFrame(
        {
            "session_key": raw["session_key"].astype("string"),
            "year": raw["year"].astype(int),
            "round": raw["round"].astype(int),
            "driver_id": _normalize_driver_name(driver_name),
            "constructor_id": _normalize_constructor(raw["team_name"]),
            "circuit_key": _impute_zero_circuit_keys(raw, data_dir),
            "grid_position": grid_position,
            "q_best_ns": raw["q_best_ns"].astype(float),
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": raw["status"].astype("string") if "status" in raw.columns else "",
        }
    )


def _build_pre_race_from_api_tables(
    data_dir: Path,
    results_tbl: pd.DataFrame,
    qual_tbl: pd.DataFrame,
    target_year: int,
    api_cache_dir: Path = DEFAULT_API_CACHE_DIR,
) -> pd.DataFrame:
    """Compute strictly lagged Model A+ pre-race features for target_year using 2018..(target_year-1) + target_year."""
    frames: list[pd.DataFrame] = [load_2018_2024_raw(data_dir)]

    # Chain intermediate seasons (e.g. 2025 when evaluating 2026) so rolling form features are never stale
    for prev_yr in range(2025, target_year):
        prev_tables = fetch_api_season_tables(prev_yr, api_cache_dir=api_cache_dir, refresh=False)
        frames.append(_format_api_results_for_pre_race(prev_tables["results"], prev_tables["qualifying_results"], data_dir=data_dir))

    frames.append(_format_api_results_for_pre_race(results_tbl, qual_tbl, data_dir=data_dir))
    combined = pd.concat(frames, ignore_index=True)
    featured = engineer_pre_race_features(combined)
    return featured.loc[featured["year"] == target_year].reset_index(drop=True)


def build_or_load_eval_year_dataset(
    target_year: int,
    data_dir: Path = DEFAULT_DATA_DIR,
    priors_dir: Path = DEFAULT_PRIORS_DIR,
    api_cache_dir: Path = DEFAULT_API_CACHE_DIR,
    dataset_cache_path: Path | None = None,
    refresh: bool = False,
    refresh_api: bool = False,
) -> pd.DataFrame:
    """Build or load the strictly causal lap-by-lap Model B evaluation dataset for an out-of-sample season."""
    cache_path = dataset_cache_path or Path(f"data/datasets/model_b_test_{target_year}.parquet")
    if cache_path.exists() and not refresh and not refresh_api:
        df = pd.read_parquet(cache_path)
        if all(col in df.columns for col in HEAD1_FEATURES):
            for col in CATEGORICAL_COLUMNS:
                df[col] = df[col].astype("category")
            return df

    ensure_cleaned_data(data_dir)
    tables = fetch_api_season_tables(target_year, api_cache_dir=api_cache_dir, refresh=refresh_api)

    races = tables["sessions"].copy()
    races["total_race_laps"] = pd.to_numeric(races["total_laps"], errors="coerce")
    races["circuit_pit_loss_sec"] = _build_lagged_circuit_pit_loss(races, priors_dir)

    df_pre = _build_pre_race_from_api_tables(
        data_dir=data_dir,
        results_tbl=tables["results"],
        qual_tbl=tables["qualifying_results"],
        target_year=target_year,
        api_cache_dir=api_cache_dir,
    )

    df = _assemble_lap_by_lap_features(
        races=races,
        race_drv=tables["results"],
        laps=tables["laps"],
        stints=tables["stints"],
        pit_stops=tables["pit_stops"],
        weather=tables["weather"],
        race_control=tables["race_control"],
        df_pre=df_pre,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def build_or_load_train_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_path: Path = DEFAULT_TRAIN_CACHE_PATH,
    priors_dir: Path = DEFAULT_PRIORS_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Build or load the cached 2018-2024 Model B lap-by-lap dataset."""
    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        if all(col in df.columns for col in HEAD1_FEATURES):
            for col in CATEGORICAL_COLUMNS:
                df[col] = df[col].astype("category")
            return df

    df = build_lap_by_lap_dataset(data_dir=data_dir, priors_dir=priors_dir, refresh_pre_race=refresh)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df
