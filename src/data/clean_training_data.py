"""Clean raw F1Archive parquet exports from raw-training-data into cleaned-training-data.

Usage:
    python -m src.data.clean_training_data
    python src/data/clean_training_data.py --raw-dir data/raw-training-data --out-dir data/cleaned-training-data

Fixes documented inconsistencies in the F1Archive export while preserving the
original 9-table parquet layout and column names so cleaned-training-data can be
used as a drop-in replacement for raw-training-data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw-training-data")
DEFAULT_OUT_DIR = Path("data/cleaned-training-data")

REQUIRED_CLEANED_FILES = (
    "sessions.parquet",
    "drivers.parquet",
    "results.parquet",
    "stints.parquet",
    "laps.parquet",
    "pit_stops.parquet",
    "weather.parquet",
    "track_status.parquet",
    "race_control.parquet",
)

MAX_VALID_SESSION_TS_NS = 24 * 3600 * 10**9  # 24h sentinel threshold
INVALID_COMPOUNDS = {"UNKNOWN", "TEST_SOFT", "TEST_UNKNOWN", ""}

# Canonical constructor_id -> list of historical team names referring to the same constructor lineage
CONSTRUCTOR_ALIASES: dict[str, list[str]] = {
    "alpine": ["Renault", "Alpine"],
    "aston_martin": ["Force India", "Racing Point", "Aston Martin"],
    "ferrari": ["Ferrari"],
    "haas": ["Haas F1 Team"],
    "mclaren": ["McLaren"],
    "mercedes": ["Mercedes"],
    "rb": ["Toro Rosso", "AlphaTauri", "RB"],
    "red_bull": ["Red Bull Racing"],
    "sauber": ["Sauber", "Alfa Romeo Racing", "Alfa Romeo", "Kick Sauber"],
    "williams": ["Williams"],
}


def _slugify_constructor(name: str) -> str:
    """Fallback slug generator if an unseen constructor name appears in future data."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def build_constructor_mapping(
    tables_with_team_name: list[pd.DataFrame],
) -> tuple[dict[str, list[str]], dict[str, str], list[str]]:
    """Build (constructor_id -> names, team_name -> constructor_id, unmapped_names) across datasets."""
    id_to_names: dict[str, list[str]] = {
        cid: list(names) for cid, names in CONSTRUCTOR_ALIASES.items()
    }
    name_to_id: dict[str, str] = {}
    for cid, names in id_to_names.items():
        for name in names:
            name_to_id[name] = cid

    observed_names: set[str] = set()
    for df in tables_with_team_name:
        if "team_name" in df.columns:
            vals = df["team_name"].dropna().astype(str).str.strip()
            observed_names.update(v for v in vals.unique() if v)

    unmapped_names: list[str] = []
    for name in sorted(observed_names):
        if name not in name_to_id:
            cid = _slugify_constructor(name)
            name_to_id[name] = cid
            id_to_names.setdefault(cid, []).append(name)
            unmapped_names.append(name)

    # Keep only constructors present in the dataset (preserving ordered alias lists)
    active_ids = {name_to_id[n] for n in observed_names}
    active_id_to_names = {
        cid: [n for n in names if n in observed_names]
        for cid, names in sorted(id_to_names.items())
        if cid in active_ids
    }
    return active_id_to_names, name_to_id, unmapped_names


def _attach_constructor_id(df: pd.DataFrame, name_to_id: dict[str, str]) -> pd.DataFrame:
    """Add or update constructor_id right after team_name."""
    out = df.copy()
    if "team_name" not in out.columns:
        return out
    mapped = out["team_name"].astype("string").str.strip().map(name_to_id).astype("string")
    if "constructor_id" in out.columns:
        out["constructor_id"] = mapped
    else:
        insert_pos = out.columns.get_loc("team_name") + 1
        out.insert(insert_pos, "constructor_id", mapped)
    return out


def _empty_strings_to_na(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace empty or whitespace-only strings with pd.NA in selected string columns."""
    out = df.copy()
    replaced: dict[str, int] = {}
    cols = columns if columns is not None else list(out.select_dtypes(include=["string", "object"]).columns)
    for col in cols:
        if col not in out.columns:
            continue
        series = out[col].astype("string")
        mask = series.notna() & (series.str.strip() == "")
        count = int(mask.sum())
        if count > 0:
            series = series.mask(mask, pd.NA)
            replaced[col] = count
        out[col] = series
    return out, replaced


def clean_sessions(sessions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean sessions.parquet: missing strings, circuit_key==0 imputation, qualifying total_laps."""
    stats: dict[str, Any] = {"rows_in": int(len(sessions))}
    df = sessions.drop_duplicates(subset=["session_key"], keep="first").copy()
    stats["duplicates_dropped"] = int(len(sessions) - len(df))

    df, empty_replaced = _empty_strings_to_na(df)
    stats["empty_strings_to_na"] = empty_replaced

    # Impute circuit_key == 0 from known non-zero circuit_key values for the same circuit
    known_ck = (
        df.loc[df["circuit_key"] > 0, ["circuit", "circuit_key"]]
        .drop_duplicates("circuit")
        .set_index("circuit")["circuit_key"]
    )
    zero_ck_mask = df["circuit_key"] == 0
    imputed_ck = df.loc[zero_ck_mask, "circuit"].map(known_ck)
    fixable_ck = zero_ck_mask & df["circuit"].isin(known_ck.index)
    df.loc[fixable_ck, "circuit_key"] = imputed_ck.loc[fixable_ck].astype("int64")
    stats["circuit_key_imputed"] = int(fixable_ck.sum())

    # Qualifying sessions should not carry race/sprint total_laps
    qual_total_laps_mask = (df["session_kind"] == "qualifying") & df["total_laps"].notna()
    df.loc[qual_total_laps_mask, "total_laps"] = pd.NA
    df["total_laps"] = df["total_laps"].astype("Int64")
    stats["qualifying_total_laps_cleared"] = int(qual_total_laps_mask.sum())

    df = df.sort_values(
        ["year", "round", "scheduled_start_utc", "session_key"], kind="mergesort"
    ).reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_drivers(
    drivers: pd.DataFrame, constructor_name_to_id: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean drivers.parquet: empty strings -> NA, attach constructor_id, deduplicate, sort."""
    stats: dict[str, Any] = {"rows_in": int(len(drivers))}
    df = drivers.drop_duplicates(subset=["session_key", "driver_number"], keep="first").copy()
    stats["duplicates_dropped"] = int(len(drivers) - len(df))

    df, empty_replaced = _empty_strings_to_na(df)
    stats["empty_strings_to_na"] = empty_replaced

    df = _attach_constructor_id(df, constructor_name_to_id)
    stats["unique_constructors"] = int(df["constructor_id"].nunique(dropna=True))

    df = df.sort_values(["session_key", "driver_number"], kind="mergesort").reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_results(
    results: pd.DataFrame,
    drivers_clean: pd.DataFrame,
    constructor_name_to_id: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean results.parquet: empty strings -> NA, backfill driver_id from drivers, attach constructor_id, sort."""
    stats: dict[str, Any] = {"rows_in": int(len(results))}
    df = results.drop_duplicates(subset=["session_key", "driver_number"], keep="first").copy()
    stats["duplicates_dropped"] = int(len(results) - len(df))

    df, empty_replaced = _empty_strings_to_na(df)
    stats["empty_strings_to_na"] = empty_replaced

    # Backfill missing driver_id from drivers table on (session_key, driver_number)
    drv_lookup = drivers_clean[["session_key", "driver_number", "driver_id"]].rename(
        columns={"driver_id": "_drv_driver_id"}
    )
    df = df.merge(drv_lookup, on=["session_key", "driver_number"], how="left")
    missing_id_mask = df["driver_id"].isna() & df["_drv_driver_id"].notna()
    df.loc[missing_id_mask, "driver_id"] = df.loc[missing_id_mask, "_drv_driver_id"]
    df = df.drop(columns=["_drv_driver_id"])
    stats["driver_id_backfilled"] = int(missing_id_mask.sum())

    df = _attach_constructor_id(df, constructor_name_to_id)
    stats["unique_constructors"] = int(df["constructor_id"].nunique(dropna=True))

    # Preserve nullable integer columns cleanly
    for col in [
        "position",
        "grid_position",
        "q1_ns",
        "q2_ns",
        "q3_ns",
        "laps",
        "time_ns",
        "fastest_lap_rank",
        "fastest_lap_number",
        "fastest_lap_time_ns",
    ]:
        if col in df.columns:
            df[col] = df[col].astype("Int64")

    df = df.sort_values(
        ["session_key", "position", "driver_number"], na_position="last", kind="mergesort"
    ).reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_stints(stints: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean stints.parquet to remove rapid compound flickers, retroactive updates, and glitches.

    Root causes addressed:
    1. Exact duplicates and sentinel timestamps (ts_ns < 0 or ts_ns >= 24h, e.g. 86400.001s).
    2. Multiple compounds reported under the same (session_key, driver_number, stint):
       - Initial UNKNOWN placeholders later resolved by Pirelli (including retroactive resolutions).
       - Temporary misreported compounds or single-row end-of-stint glitches (including TEST_SOFT).
       Canonical compound per stint is computed as the mode of valid compounds (tie-break: latest ts_ns)
       BEFORE dropping retroactive rows so late UNKNOWN->compound resolutions are preserved.
    3. Retroactive updates to earlier stints (stint < max_stint_so_far), caused by F1 live timing
       clearing lap_flags on old stints when a driver sets a faster lap on a newer stint — the main
       cause of impossible compound switches within 0 seconds.
    4. Same-timestamp (session_key, driver_number, ts_ns) collisions (keep highest stint & stint_age).
    5. Stale tyres_changed==False echoes where stint_age drops below previously recorded stint_age.
    6. Consecutive redundant rows with identical stint state (keep first timestamp of each state).
    """
    stats: dict[str, Any] = {"rows_in": int(len(stints))}
    orig_cols = list(stints.columns)

    df = stints.copy()
    df["_orig_idx"] = np.arange(len(df))

    # 1. Exact duplicates (ignoring _orig_idx)
    before = len(df)
    df = df.drop_duplicates(subset=orig_cols, keep="first")
    stats["exact_duplicates_dropped"] = int(before - len(df))

    # 2. Invalid / sentinel timestamps
    before = len(df)
    df = df[(df["ts_ns"] >= 0) & (df["ts_ns"] < MAX_VALID_SESSION_TS_NS)].copy()
    stats["invalid_ts_dropped"] = int(before - len(df))

    # Normalize compound strings
    df["compound"] = df["compound"].astype("string").str.strip().str.upper()

    # Deterministic chronological sort
    df = df.sort_values(
        ["session_key", "driver_number", "ts_ns", "stint", "_orig_idx"], kind="mergesort"
    ).reset_index(drop=True)

    # 3. Canonicalize compound (and initial stint metadata) per (session_key, driver_number, stint)
    #    BEFORE dropping retroactive rows so late UNKNOWN -> real compound updates are captured.
    valid_mask = df["compound"].notna() & (~df["compound"].isin(INVALID_COMPOUNDS))
    valid_df = df.loc[valid_mask]

    counts = (
        valid_df.groupby(["session_key", "driver_number", "stint", "compound"], sort=False)
        .agg(cnt=("ts_ns", "size"), max_ts=("ts_ns", "max"))
        .reset_index()
    )
    canon_compound = (
        counts.sort_values(["cnt", "max_ts"], kind="mergesort")
        .groupby(["session_key", "driver_number", "stint"], sort=False)["compound"]
        .last()
        .rename("_canon_compound")
    )
    df = df.merge(canon_compound, on=["session_key", "driver_number", "stint"], how="left")

    # Drop rows with a non-UNKNOWN (or TEST_*) compound that disagrees with the stint's canonical compound
    is_unknown = df["compound"].isna() | (df["compound"] == "UNKNOWN")
    misreported_mask = (~is_unknown) & df["_canon_compound"].notna() & (df["compound"] != df["_canon_compound"])
    stats["misreported_compound_rows_dropped"] = int(misreported_mask.sum())
    df = df.loc[~misreported_mask].copy()

    # Backfill metadata (new, tyres_changed, start_lap) for placeholder UNKNOWN rows from the
    # first valid canonical row of the same stint, then replace UNKNOWN with canonical compound.
    canonical_rows = df.loc[df["compound"] == df["_canon_compound"]]
    first_meta = (
        canonical_rows.groupby(["session_key", "driver_number", "stint"], sort=False)
        .first()[["new", "tyres_changed", "start_lap"]]
        .rename(
            columns={
                "new": "_canon_new",
                "tyres_changed": "_canon_tyres_changed",
                "start_lap": "_canon_start_lap",
            }
        )
    )
    df = df.merge(first_meta, on=["session_key", "driver_number", "stint"], how="left")

    unknown_resolved_mask = (df["compound"].isna() | (df["compound"] == "UNKNOWN")) & df["_canon_compound"].notna()
    stats["unknown_compound_rows_resolved"] = int(unknown_resolved_mask.sum())
    df.loc[unknown_resolved_mask, "compound"] = df.loc[unknown_resolved_mask, "_canon_compound"]
    df.loc[unknown_resolved_mask, "new"] = df.loc[unknown_resolved_mask, "_canon_new"].astype(bool)
    df.loc[unknown_resolved_mask, "tyres_changed"] = df.loc[
        unknown_resolved_mask, "_canon_tyres_changed"
    ].astype(bool)
    df.loc[unknown_resolved_mask, "start_lap"] = df.loc[
        unknown_resolved_mask, "_canon_start_lap"
    ].astype("int64")

    # Any remaining unresolved UNKNOWN becomes pd.NA
    unresolved_mask = df["compound"].isna() | df["compound"].isin(INVALID_COMPOUNDS)
    stats["unresolved_compound_rows_set_na"] = int(unresolved_mask.sum())
    df.loc[unresolved_mask, "compound"] = pd.NA

    df = df.drop(
        columns=["_canon_compound", "_canon_new", "_canon_tyres_changed", "_canon_start_lap"]
    )

    # 4. Drop retroactive updates to earlier stints (stint < max_stint_so_far)
    df = df.sort_values(
        ["session_key", "driver_number", "ts_ns", "stint", "_orig_idx"], kind="mergesort"
    )
    max_stint_so_far = df.groupby(["session_key", "driver_number"], sort=False)["stint"].cummax()
    retro_mask = df["stint"] < max_stint_so_far
    stats["retroactive_old_stint_rows_dropped"] = int(retro_mask.sum())
    df = df.loc[~retro_mask].copy()

    # 5. Drop stale tyres_changed==False echoes where stint_age regresses below cummax within same stint
    max_age_so_far = df.groupby(["session_key", "driver_number", "stint"], sort=False)["stint_age"].cummax()
    stale_age_mask = (~df["tyres_changed"]) & (df["stint_age"] < max_age_so_far)
    stats["stale_age_regression_rows_dropped"] = int(stale_age_mask.sum())
    df = df.loc[~stale_age_mask].copy()

    # 6. Deduplicate same-timestamp rows per (session_key, driver_number, ts_ns)
    #    Keep the most advanced state (highest stint, highest stint_age, latest original order)
    before = len(df)
    df = df.sort_values(
        ["session_key", "driver_number", "ts_ns", "stint", "stint_age", "_orig_idx"], kind="mergesort"
    )
    df = df.drop_duplicates(subset=["session_key", "driver_number", "ts_ns"], keep="last")
    stats["same_ts_collisions_resolved"] = int(before - len(df))

    # 7. Collapse consecutive identical state rows per (session_key, driver_number),
    #    preserving the earliest ts_ns when each state started.
    state_cols = ["stint", "compound", "new", "tyres_changed", "stint_age", "start_lap", "lap_flags"]
    same_group = (df["session_key"] == df["session_key"].shift(1)) & (
        df["driver_number"] == df["driver_number"].shift(1)
    )
    same_state = same_group.copy()
    for col in state_cols:
        cur = df[col]
        prev = df[col].shift(1)
        same_state &= (cur == prev).fillna(False) | (cur.isna() & prev.isna())

    stats["redundant_noop_rows_dropped"] = int(same_state.sum())
    df = df.loc[~same_state, orig_cols].reset_index(drop=True)

    # Restore exact column dtypes
    df["stint"] = df["stint"].astype("int64")
    df["stint_age"] = df["stint_age"].astype("int64")
    df["start_lap"] = df["start_lap"].astype("int64")
    df["lap_flags"] = df["lap_flags"].astype("int64")
    df["new"] = df["new"].astype(bool)
    df["tyres_changed"] = df["tyres_changed"].astype(bool)

    stats["rows_out"] = int(len(df))
    return df, stats


def clean_laps(
    laps: pd.DataFrame, stints_clean: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean laps.parquet: drop lap==0, renumber qualifying lap==-1, fix corrupt timestamps, recompute compound."""
    stats: dict[str, Any] = {"rows_in": int(len(laps))}
    orig_cols = list(laps.columns)

    df, empty_replaced = _empty_strings_to_na(laps, ["track_status", "deleted_reason"])
    stats["empty_strings_to_na"] = empty_replaced

    # 1. Drop corrupt lap == 0 rows (all NaN lap_time, duplicated, bogus positions > 22 / negative ts)
    lap0_mask = df["lap"] == 0
    stats["lap_zero_rows_dropped"] = int(lap0_mask.sum())
    df = df.loc[~lap0_mask].reset_index(drop=True)

    # 2. Renumber qualifying sentinel lap == -1 (final pit in-lap) to max_lap + 1 per (session, driver)
    neg_lap_mask = df["lap"] < 0
    stats["negative_lap_renumbered"] = int(neg_lap_mask.sum())
    if neg_lap_mask.any():
        pos_max_lap = (
            df.loc[~neg_lap_mask]
            .groupby(["session_key", "driver_number"], sort=False)["lap"]
            .max()
            .rename("_max_lap")
        )
        df = df.merge(pos_max_lap, on=["session_key", "driver_number"], how="left")
        neg_lap_mask = df["lap"] < 0
        neg_offsets = (
            df.loc[neg_lap_mask]
            .sort_values(["session_key", "driver_number", "lap_start_ns"], kind="mergesort")
            .groupby(["session_key", "driver_number"], sort=False)
            .cumcount()
            + 1
        )
        df.loc[neg_offsets.index, "lap"] = (
            df.loc[neg_offsets.index, "_max_lap"].fillna(0).astype("int64") + neg_offsets.astype("int64")
        )
        df = df.drop(columns=["_max_lap"])

    # Drop any remaining exact duplicates on (session_key, driver_number, lap)
    before = len(df)
    df = df.sort_values(
        ["session_key", "driver_number", "lap", "is_accurate", "lap_end_ns"], kind="mergesort"
    )
    df = df.drop_duplicates(subset=["session_key", "driver_number", "lap"], keep="last")
    stats["duplicate_laps_dropped"] = int(before - len(df))

    # 3. Repair corrupt lap_start_ns (< 0 or > lap_end_ns)
    df = df.sort_values(["session_key", "driver_number", "lap"], kind="mergesort").reset_index(drop=True)
    prev_end = df.groupby(["session_key", "driver_number"], sort=False)["lap_end_ns"].shift(1)
    bad_start_mask = (df["lap_start_ns"] < 0) | (df["lap_start_ns"] > df["lap_end_ns"])

    # Prefer lap_end_ns - lap_time_ns when lap_time_ns is valid
    fix_from_time = bad_start_mask & (df["lap_end_ns"] > 0) & df["lap_time_ns"].notna() & (df["lap_time_ns"] > 0)
    df.loc[fix_from_time, "lap_start_ns"] = (
        df.loc[fix_from_time, "lap_end_ns"] - df.loc[fix_from_time, "lap_time_ns"].astype("int64")
    )

    # Fallback: use previous lap's lap_end_ns if valid and <= current lap_end_ns
    still_bad = (df["lap_start_ns"] < 0) | (df["lap_start_ns"] > df["lap_end_ns"])
    fix_from_prev = still_bad & prev_end.notna() & (prev_end >= 0) & (prev_end <= df["lap_end_ns"])
    df.loc[fix_from_prev, "lap_start_ns"] = prev_end.loc[fix_from_prev].astype("int64")

    remaining_bad = (df["lap_start_ns"] < 0) | (df["lap_start_ns"] > df["lap_end_ns"])
    stats["lap_start_ns_repaired_from_lap_time"] = int(fix_from_time.sum())
    stats["lap_start_ns_repaired_from_prev_lap"] = int(fix_from_prev.sum())
    stats["lap_start_ns_still_invalid"] = int(remaining_bad.sum())

    # 4. Re-derive laps.compound from CLEANED stints.parquet:
    #    latest stint record at or before lap_end_ns, plus backfill opening laps from stint 1
    #    when the first stint telemetry message arrived slightly after Lap 1 finished.
    raw_compound = df["compound"].astype("string").copy()

    df["_row_id"] = np.arange(len(df))
    stints_for_join = (
        stints_clean[["session_key", "driver_number", "ts_ns", "compound"]]
        .rename(columns={"compound": "_clean_compound"})
        .sort_values("ts_ns", kind="mergesort")
    )
    laps_for_join = df[["_row_id", "session_key", "driver_number", "lap_end_ns"]].sort_values(
        "lap_end_ns", kind="mergesort"
    )
    joined = pd.merge_asof(
        laps_for_join,
        stints_for_join,
        left_on="lap_end_ns",
        right_on="ts_ns",
        by=["session_key", "driver_number"],
        direction="backward",
    ).set_index("_row_id")

    new_compound = joined.loc[df["_row_id"], "_clean_compound"].reset_index(drop=True).astype("string")

    # Backfill opening laps that occurred before the driver's first stint record arrived
    first_stint_compound = (
        stints_clean.sort_values(["session_key", "driver_number", "stint", "ts_ns"], kind="mergesort")
        .groupby(["session_key", "driver_number"], sort=False)["compound"]
        .first()
        .rename("_first_compound")
    )
    df = df.merge(first_stint_compound, on=["session_key", "driver_number"], how="left")
    backfill_mask = new_compound.isna() & df["_first_compound"].notna()
    new_compound = new_compound.mask(backfill_mask, df["_first_compound"])

    changed_compound_mask = (raw_compound != new_compound).fillna(raw_compound.notna() ^ new_compound.notna())
    stats["compound_updated_from_clean_stints"] = int(changed_compound_mask.sum())
    stats["compound_opening_laps_backfilled"] = int(backfill_mask.sum())
    stats["compound_remaining_na"] = int(new_compound.isna().sum())

    df["compound"] = new_compound
    df = df.drop(columns=["_row_id", "_first_compound"])

    # Clean nullable integer columns where appropriate while keeping float speed traps
    for col in ["lap_time_ns", "s1_ns", "s2_ns", "s3_ns", "pit_in_ns", "pit_out_ns", "position"]:
        df[col] = df[col].astype("Int64")

    df = df[orig_cols].sort_values(["session_key", "driver_number", "lap"], kind="mergesort").reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_pit_stops(
    pit_stops: pd.DataFrame, drivers_clean: pd.DataFrame, laps_clean: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean pit_stops.parquet: impute missing duration_ns==0 from laps pit_in/pit_out timings."""
    stats: dict[str, Any] = {"rows_in": int(len(pit_stops))}
    orig_cols = list(pit_stops.columns)

    df = pit_stops.drop_duplicates(subset=["session_key", "driver_id", "stop_number"], keep="first").copy()
    stats["duplicates_dropped"] = int(len(pit_stops) - len(df))

    # Map driver_id -> driver_number to align with laps_clean
    df = df.merge(
        drivers_clean[["session_key", "driver_id", "driver_number"]],
        on=["session_key", "driver_id"],
        how="left",
    )
    l_in = laps_clean[["session_key", "driver_number", "lap", "pit_in_ns"]]
    l_out = laps_clean[["session_key", "driver_number", "lap", "pit_out_ns"]].copy()
    l_out["lap"] = l_out["lap"] - 1
    l_out = l_out.rename(columns={"pit_out_ns": "_next_pit_out_ns"})

    df = df.merge(l_in, on=["session_key", "driver_number", "lap"], how="left")
    df = df.merge(l_out, on=["session_key", "driver_number", "lap"], how="left")

    df["duration_ns"] = df["duration_ns"].astype("Int64")
    zero_dur_mask = df["duration_ns"].notna() & (df["duration_ns"] <= 0)
    calc_dur = df["_next_pit_out_ns"] - df["pit_in_ns"]
    imputable = zero_dur_mask & calc_dur.notna() & (calc_dur > 0)
    unimputable = zero_dur_mask & (~imputable)

    df.loc[imputable, "duration_ns"] = calc_dur.loc[imputable].astype("Int64")
    df.loc[unimputable, "duration_ns"] = pd.NA

    stats["zero_duration_imputed_from_laps"] = int(imputable.sum())
    stats["zero_duration_set_na"] = int(unimputable.sum())

    df = (
        df[orig_cols]
        .sort_values(["session_key", "lap", "time_of_day_ns", "driver_id", "stop_number"], kind="mergesort")
        .reset_index(drop=True)
    )
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_weather(weather: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean weather.parquet: normalize wind_direction_deg to [0, 360), deduplicate, sort."""
    stats: dict[str, Any] = {"rows_in": int(len(weather))}
    df = weather.copy()

    out_of_range_wind = (df["wind_direction_deg"] < 0) | (df["wind_direction_deg"] >= 360)
    stats["wind_direction_normalized"] = int(out_of_range_wind.sum())
    df.loc[out_of_range_wind, "wind_direction_deg"] = df.loc[out_of_range_wind, "wind_direction_deg"] % 360.0

    df = df.sort_values(["session_key", "ts_ns"], kind="mergesort")
    before = len(df)
    df = df.drop_duplicates(subset=["session_key", "ts_ns"], keep="last").reset_index(drop=True)
    stats["duplicates_dropped"] = int(before - len(df))
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_track_status(track_status: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean track_status.parquet: resolve exact & same-timestamp conflicts and consecutive no-ops."""
    stats: dict[str, Any] = {"rows_in": int(len(track_status))}
    orig_cols = list(track_status.columns)

    df = track_status.copy()
    df["_orig_idx"] = np.arange(len(df))

    before = len(df)
    df = df.drop_duplicates(subset=orig_cols, keep="first")
    stats["exact_duplicates_dropped"] = int(before - len(df))

    df = df.sort_values(["session_key", "ts_ns", "_orig_idx"], kind="mergesort")
    before = len(df)
    df = df.drop_duplicates(subset=["session_key", "ts_ns"], keep="last")
    stats["same_ts_conflicts_resolved"] = int(before - len(df))

    # Collapse consecutive identical status values per session_key
    same_status = (df["session_key"] == df["session_key"].shift(1)) & (df["status"] == df["status"].shift(1))
    stats["consecutive_identical_status_dropped"] = int(same_status.sum())
    df = df.loc[~same_status, orig_cols].reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def clean_race_control(race_control: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean race_control.parquet: empty strings -> NA, lap==0 -> NA, deduplicate, sort."""
    stats: dict[str, Any] = {"rows_in": int(len(race_control))}
    orig_cols = list(race_control.columns)

    df, empty_replaced = _empty_strings_to_na(race_control)
    stats["empty_strings_to_na"] = empty_replaced

    # lap == 0 represents missing/not-applicable lap (e.g. qualifying or pre-race messages)
    df["lap"] = df["lap"].astype("Int64")
    lap_zero_mask = df["lap"] == 0
    df.loc[lap_zero_mask, "lap"] = pd.NA
    stats["lap_zero_set_na"] = int(lap_zero_mask.sum())

    if "sector" in df.columns:
        df["sector"] = df["sector"].astype("Int64")

    before = len(df)
    df = df.drop_duplicates(subset=orig_cols, keep="first")
    stats["exact_duplicates_dropped"] = int(before - len(df))

    df = df.sort_values(["session_key", "ts_ns"], kind="mergesort").reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def run_pipeline(raw_dir: Path, out_dir: Path, write_report: bool = True) -> dict[str, Any]:
    """Run the complete cleaning pipeline from raw_dir to out_dir."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    sessions_raw = pd.read_parquet(raw_dir / "sessions.parquet")
    drivers_raw = pd.read_parquet(raw_dir / "drivers.parquet")
    results_raw = pd.read_parquet(raw_dir / "results.parquet")
    stints_raw = pd.read_parquet(raw_dir / "stints.parquet")
    laps_raw = pd.read_parquet(raw_dir / "laps.parquet")
    pit_stops_raw = pd.read_parquet(raw_dir / "pit_stops.parquet")
    weather_raw = pd.read_parquet(raw_dir / "weather.parquet")
    track_status_raw = pd.read_parquet(raw_dir / "track_status.parquet")
    race_control_raw = pd.read_parquet(raw_dir / "race_control.parquet")

    constructors_map, constructor_name_to_id, unmapped_constructors = build_constructor_mapping(
        [drivers_raw, results_raw]
    )

    sessions_clean, sessions_stats = clean_sessions(sessions_raw)
    drivers_clean, drivers_stats = clean_drivers(drivers_raw, constructor_name_to_id)
    results_clean, results_stats = clean_results(results_raw, drivers_clean, constructor_name_to_id)
    stints_clean, stints_stats = clean_stints(stints_raw)
    laps_clean, laps_stats = clean_laps(laps_raw, stints_clean)
    pit_stops_clean, pit_stops_stats = clean_pit_stops(pit_stops_raw, drivers_clean, laps_clean)
    weather_clean, weather_stats = clean_weather(weather_raw)
    track_status_clean, track_status_stats = clean_track_status(track_status_raw)
    race_control_clean, race_control_stats = clean_race_control(race_control_raw)

    tables = {
        "sessions.parquet": (sessions_clean, sessions_stats),
        "drivers.parquet": (drivers_clean, drivers_stats),
        "results.parquet": (results_clean, results_stats),
        "stints.parquet": (stints_clean, stints_stats),
        "laps.parquet": (laps_clean, laps_stats),
        "pit_stops.parquet": (pit_stops_clean, pit_stops_stats),
        "weather.parquet": (weather_clean, weather_stats),
        "track_status.parquet": (track_status_clean, track_status_stats),
        "race_control.parquet": (race_control_clean, race_control_stats),
    }

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "constructors": {
            "file": "constructors.json",
            "count": len(constructors_map),
            "unmapped_names_slugified": unmapped_constructors,
        },
        "tables": {},
    }

    constructors_path = out_dir / "constructors.json"
    constructors_path.write_text(json.dumps(constructors_map, indent=2) + "\n", encoding="utf-8")

    for filename, (df_clean, stats) in tables.items():
        df_clean.to_parquet(out_dir / filename, index=False, compression="snappy")
        report["tables"][filename] = stats

    if write_report:
        report_path = out_dir / "cleaning_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def ensure_cleaned_data(
    cleaned_dir: Path = DEFAULT_OUT_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Path:
    """Run the cleaning pipeline if cleaned_dir does not exist or is missing required files."""
    if cleaned_dir.exists() and all((cleaned_dir / fname).exists() for fname in REQUIRED_CLEANED_FILES):
        return cleaned_dir
    print(f"Cleaned data not found in '{cleaned_dir}'. Running cleaning pipeline from '{raw_dir}'...")
    run_pipeline(raw_dir, cleaned_dir)
    print(f"Cleaned data ready in '{cleaned_dir}'.")
    return cleaned_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean F1Archive raw parquet datasets into cleaned-training-data."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Input directory with raw parquet files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for cleaned parquet files.")
    parser.add_argument("--no-report", action="store_true", help="Do not write cleaning_report.json.")
    args = parser.parse_args()

    report = run_pipeline(args.raw_dir, args.out_dir, write_report=not args.no_report)

    print(f"Cleaned data written to: {args.out_dir}")
    print(f"  constructors.json     : {report['constructors']['count']:>7,d} constructors")
    for fname, stats in report["tables"].items():
        print(f"  {fname:22s}: {stats['rows_in']:>7,d} -> {stats['rows_out']:>7,d} rows")


if __name__ == "__main__":
    main()
