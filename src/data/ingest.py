"""F1Archive API -> raw export schema adapter.

The 2018-2024 data comes from a static parquet export (``data/raw-training-data``) whose
``stints`` table is an *event stream* (``ts_ns``, ``stint_age``, ...). The live API returns one
row per stint (``from_ns``, ``to_ns``, ``max_age``) and a differently shaped results table.
Feeding both into the feature code directly made the tyre features drift between training and
evaluation seasons.

This module converts every API season into the **same raw schema** as the static export, so the
single cleaning pipeline (``src.data.clean_training_data``) and the single feature code treat all
seasons identically:

    python -m src.data.ingest --years 2025 2026            # use cache, download if missing
    python -m src.data.ingest --years 2026 --refresh       # re-download
    python -m src.data.clean_training_data                 # raw export + converted API seasons

Output: ``<raw_api_dir>/<year>/{sessions,drivers,results,stints,laps,pit_stops,weather,
track_status,race_control}.parquet``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.data.f1archive import F1ArchiveClient
from src.data.vocab import driver_slug

RAW_TABLES = (
    "sessions",
    "drivers",
    "results",
    "stints",
    "laps",
    "pit_stops",
    "weather",
    "track_status",
    "race_control",
)

API_CACHE_TABLES = (
    "sessions",
    "results",
    "qualifying_results",
    "laps",
    "stints",
    "pit_stops",
    "weather",
    "race_control",
)

# Raw-schema columns per table (order follows the F1Archive export schema.json).
RAW_COLUMNS: dict[str, tuple[str, ...]] = {
    "sessions": (
        "session_key", "year", "round", "event", "event_slug", "official_event_name", "circuit",
        "circuit_key", "location", "country", "event_format", "session", "session_slug",
        "session_kind", "scheduled_start_utc", "start_local", "status", "stream_start_utc",
        "total_laps", "archive_path",
    ),
    "drivers": (
        "session_key", "driver_number", "abbreviation", "full_name", "team_name", "team_colour",
        "driver_id", "reference", "country_code",
    ),
    "results": (
        "session_key", "driver_number", "driver_id", "abbreviation", "team_name", "position",
        "position_text", "grid_position", "q1_ns", "q2_ns", "q3_ns", "laps", "status", "points",
        "time_ns", "fastest_lap_rank", "fastest_lap_number", "fastest_lap_time_ns",
        "fastest_lap_avg_speed",
    ),
    "stints": (
        "session_key", "driver_number", "ts_ns", "stint", "compound", "new", "tyres_changed",
        "stint_age", "start_lap", "lap_flags",
    ),
    "laps": (
        "session_key", "driver_number", "abbreviation", "lap", "lap_time_ns", "s1_ns", "s2_ns",
        "s3_ns", "lap_start_ns", "lap_end_ns", "pit_in_ns", "pit_out_ns", "position", "speed_i1",
        "speed_i2", "speed_fl", "speed_st", "is_personal_best", "track_status", "deleted",
        "deleted_reason", "is_accurate", "fastf1_generated", "compound",
    ),
    "pit_stops": ("session_key", "driver_id", "stop_number", "lap", "duration_ns", "time_of_day_ns"),
    "weather": (
        "session_key", "ts_ns", "air_temp_c", "track_temp_c", "humidity_pct", "pressure_mbar",
        "rainfall", "wind_direction_deg", "wind_speed_ms",
    ),
    "track_status": ("session_key", "ts_ns", "status", "message"),
    "race_control": (
        "session_key", "ts_ns", "category", "flag", "scope", "sector", "driver_number", "lap",
        "status", "message",
    ),
}

# Stint rows are stamped just after the lap starts, so the backward as-of join used by the
# features (lap_end_ns) always picks the state valid *during* that lap (laps already done on the
# set before this lap, 0 on an out-lap with new tyres) - the semantics of the static export.
_STINT_TS_OFFSET_NS = 1


# --------------------------------------------------------------------------- download

def _synthesize_unclassified_results(
    race_laps: pd.DataFrame,
    q_res: pd.DataFrame | None,
    session_key: str,
    year: int,
    rnd: int,
    circuit: str,
    circuit_key: str,
) -> pd.DataFrame:
    """Build minimal placeholder results rows when laps exist on F1Archive before official results are posted."""
    laps = race_laps.copy()
    laps["_drv_num"] = _driver_number_str(_first_col(laps, ("driver_number", "number", "driver")))
    laps = laps.loc[laps["_drv_num"].notna()].copy()
    if laps.empty:
        return pd.DataFrame()

    abbr_col = next((c for c in ("abbreviation", "name_acronym", "code") if c in laps.columns), None)
    lap_col = next((c for c in ("lap", "lap_number") if c in laps.columns), None)

    summary = (
        laps.groupby("_drv_num", as_index=False, sort=False)
        .agg(
            abbreviation=(abbr_col, "first") if abbr_col else ("_drv_num", "first"),
            laps=(lap_col, "max") if lap_col else ("_drv_num", "size"),
        )
        .rename(columns={"_drv_num": "driver_number"})
    )

    if q_res is not None and not q_res.empty:
        q = q_res.copy()
        q["driver_number"] = _driver_number_str(_first_col(q, ("driver_number", "number", "driver")))
        q["grid_position"] = pd.to_numeric(_first_col(q, ("position", "grid_position", "grid")), errors="coerce")
        q["full_name"] = _first_col(q, ("full_name", "driver_name", "name"))
        q["team_name"] = _first_col(q, ("team_name", "constructor_name", "team"))
        q["driver_id"] = _first_col(q, ("driver_id",))
        q = q.drop_duplicates("driver_number")
        summary = summary.merge(
            q[["driver_number", "grid_position", "full_name", "team_name", "driver_id"]],
            on="driver_number",
            how="left",
        )
    else:
        summary["grid_position"] = pd.NA
        summary["full_name"] = pd.NA
        summary["team_name"] = "UNKNOWN"
        summary["driver_id"] = pd.NA

    summary["full_name"] = summary["full_name"].fillna(summary["abbreviation"])
    summary["team_name"] = summary["team_name"].fillna("UNKNOWN")
    summary["session_key"] = session_key
    summary["year"] = year
    summary["round"] = rnd
    summary["circuit"] = circuit
    summary["circuit_key"] = circuit_key
    summary["position"] = pd.NA
    summary["position_text"] = pd.NA
    summary["status"] = "UNCLASSIFIED"
    summary["points"] = 0.0
    return summary


def _cached_complete_session_keys(existing: dict[str, pd.DataFrame]) -> set[str]:
    """Return session_keys already cached with finalized (non-UNCLASSIFIED) race results."""
    sessions = existing.get("sessions")
    results = existing.get("results")
    if sessions is None or sessions.empty or "session_key" not in sessions.columns:
        return set()
    all_keys = set(sessions["session_key"].dropna().astype(str))
    if results is None or results.empty or "session_key" not in results.columns:
        return set()
    res = results.copy()
    status_str = res["status"].fillna("").astype(str).str.upper() if "status" in res.columns else pd.Series("", index=res.index)
    pos_num = pd.to_numeric(res["position"], errors="coerce") if "position" in res.columns else pd.Series(np.nan, index=res.index)
    incomplete = set(
        res.loc[(status_str == "UNCLASSIFIED") | pos_num.isna(), "session_key"].dropna().astype(str)
    )
    # A race where *every* driver has NaN position (or status == UNCLASSIFIED) should be re-fetched when syncing
    has_any_ranked = set(res.loc[pos_num.notna() & (status_str != "UNCLASSIFIED"), "session_key"].dropna().astype(str))
    return all_keys & (has_any_ranked - (incomplete - has_any_ranked))


def fetch_api_season_tables(
    year: int,
    api_cache_dir: Path = config.API_CACHE_DIR,
    refresh: bool = False,
    incremental: bool = False,
    allow_unclassified: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch (or load cached) lap-by-lap race tables for one season from the F1Archive API.

    When ``incremental=True`` and a local cache exists, only rounds that are missing or previously
    unclassified are fetched from the API and merged into the cached tables.
    """
    year_dir = Path(api_cache_dir) / str(year)
    cache_exists = all((year_dir / f"{t}.parquet").exists() for t in API_CACHE_TABLES)
    if cache_exists and not refresh and not incremental:
        return {t: pd.read_parquet(year_dir / f"{t}.parquet") for t in API_CACHE_TABLES}

    existing: dict[str, pd.DataFrame] = {}
    skip_keys: set[str] = set()
    if cache_exists and incremental and not refresh:
        existing = {t: pd.read_parquet(year_dir / f"{t}.parquet") for t in API_CACHE_TABLES}
        skip_keys = _cached_complete_session_keys(existing)

    client = F1ArchiveClient()
    season = client.get_season(year)
    gp_events = [e for e in season.get("events", []) if not e.get("is_testing")]

    sessions_rows: list[dict[str, object]] = []
    frames: dict[str, list[pd.DataFrame]] = {
        k: [] for k in ("results", "qualifying_results", "laps", "stints", "pit_stops", "weather", "race_control")
    }
    fetched_keys: set[str] = set()

    mode_label = "incremental sync" if skip_keys else "full fetch"
    print(f"Fetching {year} season telemetry from F1Archive API ({len(gp_events)} events, {mode_label})...")
    for event in gp_events:
        slug = event["slug"]
        rnd = int(event.get("round", 0))
        session_key = f"{year}-{slug}-race"
        if session_key in skip_keys:
            continue

        sessions_list = event.get("sessions", [])
        session_slugs = {(s.get("slug") or s.get("session_slug") or s.get("name", "")).lower() for s in sessions_list}
        if "race" not in session_slugs:
            continue

        try:
            race_laps = client.get_session_laps(year, slug, "race", convert_durations=False)
        except Exception:
            continue
        if race_laps.empty:
            continue

        q_res: pd.DataFrame | None = None
        if "qualifying" in session_slugs:
            try:
                q_tmp = client.get_session_results(year, slug, "qualifying")
                if not q_tmp.empty:
                    q_res = q_tmp.copy()
            except Exception:
                q_res = None

        try:
            race_res = client.get_session_results(year, slug, "race")
        except Exception:
            race_res = pd.DataFrame()

        circuit = str(event.get("circuit", "UNKNOWN")).strip()
        circuit_key = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()

        if race_res.empty:
            if not allow_unclassified:
                continue
            race_res = _synthesize_unclassified_results(
                race_laps=race_laps,
                q_res=q_res,
                session_key=session_key,
                year=year,
                rnd=rnd,
                circuit=circuit,
                circuit_key=circuit_key,
            )
            if race_res.empty:
                continue
        else:
            race_res = race_res.copy()
            race_res["session_key"] = session_key
            race_res["year"] = year
            race_res["round"] = rnd
            race_res["circuit"] = circuit
            race_res["circuit_key"] = circuit_key

        frames["results"].append(race_res)
        fetched_keys.add(session_key)

        total_laps = pd.to_numeric(race_res.get("laps"), errors="coerce").max()
        if pd.isna(total_laps):
            total_laps = pd.to_numeric(race_laps.get("lap"), errors="coerce").max()
        sessions_rows.append(
            {
                "session_key": session_key,
                "year": year,
                "round": rnd,
                "slug": slug,
                "circuit": circuit,
                "circuit_key": circuit_key,
                "total_laps": int(total_laps) if pd.notna(total_laps) else 0,
            }
        )

        if q_res is not None and not q_res.empty:
            q_res = q_res.copy()
            q_res["session_key"] = session_key
            q_res["year"] = year
            q_res["round"] = rnd
            frames["qualifying_results"].append(q_res)

        race_laps = race_laps.copy()
        race_laps["session_key"] = session_key
        frames["laps"].append(race_laps)

        for name, fn in (
            ("stints", lambda s=slug: client.get_stints(year, s, "race")),
            ("pit_stops", lambda s=slug: client.get_pit_stops(year, s, "race")),
            ("weather", lambda s=slug: client.get_weather(year, s, "race")),
            ("race_control", lambda s=slug: client.get_race_control(year, s, "race")),
        ):
            try:
                tbl = fn()
                if not tbl.empty:
                    tbl = tbl.copy()
                    tbl["session_key"] = session_key
                    frames[name].append(tbl)
            except Exception:
                pass

        print(f"  [R{rnd:02d}] {session_key}: {len(race_laps)} laps")

    if not sessions_rows:
        if existing:
            print(f"  {year} cache already up to date ({len(skip_keys)} races).")
            return existing
        raise ValueError(f"No completed races with lap data found for {year}.")

    def _cat(name: str, empty_cols: list[str]) -> pd.DataFrame:
        return pd.concat(frames[name], ignore_index=True) if frames[name] else pd.DataFrame(columns=empty_cols)

    new_tables = {
        "sessions": pd.DataFrame(sessions_rows),
        "results": pd.concat(frames["results"], ignore_index=True),
        "qualifying_results": _cat("qualifying_results", ["session_key", "driver_number"]),
        "laps": pd.concat(frames["laps"], ignore_index=True),
        "stints": _cat("stints", ["session_key"]),
        "pit_stops": _cat("pit_stops", ["session_key"]),
        "weather": _cat("weather", ["session_key"]),
        "race_control": _cat("race_control", ["session_key"]),
    }

    if existing:
        tables: dict[str, pd.DataFrame] = {}
        for name in API_CACHE_TABLES:
            prev = existing[name]
            curr = new_tables[name]
            if not prev.empty and "session_key" in prev.columns:
                prev = prev.loc[~prev["session_key"].astype(str).isin(fetched_keys)]
            if prev.empty:
                tables[name] = curr
            elif curr.empty:
                tables[name] = prev.reset_index(drop=True)
            else:
                tables[name] = pd.concat([prev, curr], ignore_index=True)
    else:
        tables = new_tables

    year_dir.mkdir(parents=True, exist_ok=True)
    for name, df_tbl in tables.items():
        out_tbl = df_tbl.copy()
        for col in out_tbl.columns:
            if out_tbl[col].dtype == object:
                out_tbl[col] = out_tbl[col].astype("string")
        out_tbl.to_parquet(year_dir / f"{name}.parquet", index=False)

    print(f"Cached {year} API tables ({len(tables['sessions'])} races, +{len(sessions_rows)} new) to: {year_dir}")
    return tables


# --------------------------------------------------------------------------- helpers

def _first_col(df: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    """First existing column among ``names`` (NA series if none)."""
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def _driver_number_str(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    as_int = num.round().astype("Int64").astype("string")
    return as_int.where(num.notna(), series.astype("string").str.strip())


def _select(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Reindex to the raw column list (missing columns become NA)."""
    return df.reindex(columns=list(RAW_COLUMNS[table])).reset_index(drop=True)


def _numeric_circuit_key(series: pd.Series) -> pd.Series:
    """API circuit keys can be strings/names; the raw schema has an integer (0 = unknown)."""
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")


# --------------------------------------------------------------------------- converters

def _convert_results(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Race + qualifying results -> raw ``results`` and race ``drivers``."""
    race = tables["results"].copy()
    race["driver_number"] = _driver_number_str(_first_col(race, ("driver_number", "number", "driver")))
    full_name = _first_col(race, ("full_name", "driver_name", "name"))
    abbreviation = _first_col(race, ("abbreviation", "name_acronym", "code", "driver_code"))
    full_name = full_name.where(full_name.notna(), abbreviation)
    driver_id = _first_col(race, ("driver_id",))
    driver_id = driver_id.where(driver_id.notna(), full_name.map(lambda v: driver_slug(v) if pd.notna(v) else pd.NA))

    race_out = pd.DataFrame(
        {
            "session_key": race["session_key"].astype("string"),
            "driver_number": race["driver_number"],
            "driver_id": driver_id.astype("string"),
            "abbreviation": abbreviation.astype("string"),
            "team_name": _first_col(race, ("team_name", "constructor_name", "team")).astype("string"),
            "position": pd.to_numeric(_first_col(race, ("position",)), errors="coerce"),
            "position_text": _first_col(race, ("position_text",)).astype("string"),
            "grid_position": pd.to_numeric(_first_col(race, ("grid_position", "grid")), errors="coerce"),
            "laps": pd.to_numeric(_first_col(race, ("laps",)), errors="coerce"),
            "status": _first_col(race, ("status",)).astype("string"),
            "points": pd.to_numeric(_first_col(race, ("points",)), errors="coerce"),
            "time_ns": pd.to_numeric(_first_col(race, ("time_ns",)), errors="coerce"),
        }
    )
    for col in ("q1_ns", "q2_ns", "q3_ns"):  # race rows normally carry no qualifying times
        race_out[col] = pd.to_numeric(_first_col(race, (col,)), errors="coerce")

    drivers = pd.DataFrame(
        {
            "session_key": race_out["session_key"],
            "driver_number": race_out["driver_number"],
            "abbreviation": race_out["abbreviation"],
            "full_name": full_name.astype("string"),
            "team_name": race_out["team_name"],
            "team_colour": _first_col(race, ("team_colour", "team_color")).astype("string"),
            "driver_id": race_out["driver_id"],
            "reference": _first_col(race, ("reference",)).astype("string"),
            "country_code": _first_col(race, ("country_code",)).astype("string"),
        }
    )

    qual = tables.get("qualifying_results")
    frames = [race_out]
    if qual is not None and not qual.empty:
        q = qual.copy()
        q_out = pd.DataFrame(
            {
                "session_key": q["session_key"].astype("string").str.replace(r"-race$", "-qualifying", regex=True),
                "driver_number": _driver_number_str(_first_col(q, ("driver_number", "number", "driver"))),
                "abbreviation": _first_col(q, ("abbreviation", "name_acronym", "code")).astype("string"),
                "team_name": _first_col(q, ("team_name", "constructor_name", "team")).astype("string"),
                "position": pd.to_numeric(_first_col(q, ("position",)), errors="coerce"),
                "grid_position": pd.to_numeric(_first_col(q, ("grid_position", "grid")), errors="coerce"),
            }
        )
        for col in ("q1_ns", "q2_ns", "q3_ns"):
            q_out[col] = pd.to_numeric(_first_col(q, (col,)), errors="coerce")
        frames.append(q_out)

    results = pd.concat(frames, ignore_index=True)
    return _select(results, "results"), _select(drivers, "drivers")


def _convert_sessions(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    s = tables["sessions"].copy()
    rows: list[pd.DataFrame] = []
    has_quali = set(tables["qualifying_results"]["session_key"].astype(str)) if "qualifying_results" in tables else set()
    for kind, suffix, label in (("race", "race", "Race"), ("qualifying", "qualifying", "Qualifying")):
        sub = s if kind == "race" else s.loc[s["session_key"].astype(str).isin(has_quali)]
        if sub.empty:
            continue
        slug = sub["slug"] if "slug" in sub.columns else sub["session_key"].str.extract(r"^\d{4}-(.*)-race$")[0]
        out = pd.DataFrame(
            {
                "session_key": [f"{y}-{sl}-{suffix}" for y, sl in zip(sub["year"], slug)],
                "year": sub["year"].astype("int64").to_numpy(),
                "round": sub["round"].astype("int64").to_numpy(),
                "event": slug.astype("string").to_numpy(),
                "event_slug": slug.astype("string").to_numpy(),
                "circuit": sub["circuit"].astype("string").to_numpy(),
                "circuit_key": _numeric_circuit_key(sub["circuit_key"]).to_numpy(),
                "session": label,
                "session_slug": suffix,
                "session_kind": kind,
                "status": "archived",
                "total_laps": (sub["total_laps"].to_numpy() if kind == "race" else pd.NA),
            }
        )
        rows.append(out)
    sessions = pd.concat(rows, ignore_index=True)
    for col in ("scheduled_start_utc", "stream_start_utc"):
        sessions[col] = pd.Series(pd.NaT, index=sessions.index, dtype="datetime64[ns, UTC]")
    return _select(sessions, "sessions")


def _convert_laps(laps: pd.DataFrame) -> pd.DataFrame:
    df = laps.copy()
    df["driver_number"] = _driver_number_str(_first_col(df, ("driver_number", "number", "driver")))
    df["lap"] = pd.to_numeric(_first_col(df, ("lap", "lap_number")), errors="coerce")
    df = df.loc[df["lap"].notna()].copy()
    df["lap"] = df["lap"].astype("int64")
    if "lap_start_ns" not in df.columns and "start_ns" in df.columns:
        df["lap_start_ns"] = df["start_ns"]
    if "lap_end_ns" not in df.columns and "end_ns" in df.columns:
        df["lap_end_ns"] = df["end_ns"]
    if "abbreviation" not in df.columns:
        df["abbreviation"] = _first_col(df, ("name_acronym", "code"))
    for num_col in (
        "lap_time_ns",
        "s1_ns",
        "s2_ns",
        "s3_ns",
        "lap_start_ns",
        "lap_end_ns",
        "pit_in_ns",
        "pit_out_ns",
        "position",
        "speed_i1",
        "speed_i2",
        "speed_fl",
        "speed_st",
    ):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    # API-only helper columns (tyre_age, is_pit_*, number, lap_number ...) are dropped on purpose:
    # tyre state is rebuilt from the stints event stream exactly like the training seasons.
    return _select(df, "laps")


def _lap_bounds(laps: pd.DataFrame) -> pd.DataFrame:
    """Per-lap [start, end] used to stamp stint events (robust to missing/corrupt starts)."""
    df = laps[["session_key", "driver_number", "lap", "lap_start_ns", "lap_end_ns", "lap_time_ns"]].copy()
    for col in ("lap_start_ns", "lap_end_ns", "lap_time_ns"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.loc[df["lap_end_ns"].notna()].sort_values(["session_key", "driver_number", "lap"], kind="mergesort")
    grp = df.groupby(["session_key", "driver_number"], sort=False)
    prev_end = grp["lap_end_ns"].shift(1)
    start = df["lap_start_ns"]
    bad = start.isna() | (start < 0) | (start > df["lap_end_ns"])
    start = start.mask(bad, df["lap_end_ns"] - df["lap_time_ns"])
    start = start.mask(start.isna() | (start < 0), prev_end).fillna(df["lap_end_ns"])
    df["_start"] = np.maximum(start, prev_end.fillna(-1)).clip(lower=0)
    return df


def stints_to_event_stream(api_stints: pd.DataFrame, laps_raw: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-stint API table -> raw event-stream ``stints`` (``ts_ns``/``stint_age``).

    Every lap gets the tyre state valid during that lap:

    * ``stint``   : last stint with ``from_ns <= lap_end_ns`` (first stint if none yet), the same
      backward as-of rule the feature code applies to the static export;
    * ``stint_age``: laps already run on the set before this lap = ``age0 + (lap - first_lap)``;
    * ``age0``    : ``start_lap`` if the API provides it (laps on a used set, incl. qualifying),
      else ``0`` for ``new`` tyres, else ``max_age - laps_in_stint`` (clipped at 0), else 0.

    Tables that already are event streams (``ts_ns`` + ``stint_age``) are passed through.
    """
    if api_stints is None or api_stints.empty:
        return pd.DataFrame(columns=list(RAW_COLUMNS["stints"]))

    st = api_stints.copy()
    st["driver_number"] = _driver_number_str(_first_col(st, ("driver_number", "number", "driver")))
    if "ts_ns" in st.columns and "stint_age" in st.columns:
        return _select(st, "stints")

    st["from_ns"] = pd.to_numeric(_first_col(st, ("from_ns", "start_ns")), errors="coerce")
    st["stint"] = pd.to_numeric(_first_col(st, ("stint", "stint_number")), errors="coerce")
    st = st.loc[st["stint"].notna()].copy()
    st["stint"] = st["stint"].astype("int64")
    st["from_ns"] = st["from_ns"].fillna(-1)
    st = st.sort_values(["session_key", "driver_number", "stint"], kind="mergesort")

    bounds = _lap_bounds(laps_raw)
    out_frames: list[pd.DataFrame] = []

    for (sk, drv), laps_d in bounds.groupby(["session_key", "driver_number"], sort=False):
        st_d = st.loc[(st["session_key"] == sk) & (st["driver_number"] == drv)]
        if st_d.empty:
            continue
        st_d = st_d.reset_index(drop=True)
        from_ns = st_d["from_ns"].to_numpy(dtype=float)
        # last stint whose from_ns <= lap_end (as-of); laps before the first stint use stint 0 (bfill rule)
        idx = np.searchsorted(from_ns, laps_d["lap_end_ns"].to_numpy(dtype=float), side="right") - 1
        idx = np.clip(idx, 0, len(st_d) - 1)

        lap_no = laps_d["lap"].to_numpy(dtype=np.int64)
        ld = pd.DataFrame({"idx": idx, "lap": lap_no, "start": laps_d["_start"].to_numpy(dtype=float)})
        first_lap = ld.groupby("idx")["lap"].transform("min")

        has_start = "start_lap" in st_d.columns
        has_new = "new" in st_d.columns
        has_max = "max_age" in st_d.columns
        age0 = np.zeros(len(st_d))
        for i, row in st_d.iterrows():
            nl = int((ld["idx"] == i).sum())
            if has_start and pd.notna(row["start_lap"]):
                age0[i] = float(row["start_lap"])
            elif has_new and pd.notna(row["new"]):
                age0[i] = 0.0 if bool(row["new"]) else (
                    max(float(row["max_age"]) - nl, 0.0) if has_max and pd.notna(row["max_age"]) else 0.0
                )
            elif has_max and pd.notna(row["max_age"]):
                age0[i] = max(float(row["max_age"]) - nl, 0.0)

        stint_rows = st_d.iloc[idx]
        new_flag = (
            stint_rows["new"].fillna(False).astype(bool).to_numpy() if has_new else (age0[idx] == 0)
        )
        out_frames.append(
            pd.DataFrame(
                {
                    "session_key": sk,
                    "driver_number": drv,
                    "ts_ns": (ld["start"].to_numpy() + _STINT_TS_OFFSET_NS).astype("int64"),
                    "stint": stint_rows["stint"].to_numpy(),
                    "compound": stint_rows["compound"].astype("string").str.strip().str.upper().to_numpy()
                    if "compound" in stint_rows.columns
                    else pd.NA,
                    "new": new_flag,
                    "tyres_changed": True,
                    "stint_age": (age0[idx] + (ld["lap"] - first_lap).to_numpy()).astype("int64"),
                    "start_lap": age0[idx].astype("int64"),
                    "lap_flags": 0,
                }
            )
        )

    if not out_frames:
        return pd.DataFrame(columns=list(RAW_COLUMNS["stints"]))
    return _select(pd.concat(out_frames, ignore_index=True), "stints")


def _convert_pit_stops(pit: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    if pit is None or pit.empty:
        return pd.DataFrame(columns=list(RAW_COLUMNS["pit_stops"]))
    df = pit.copy()
    if "driver_id" not in df.columns or df["driver_id"].isna().all():
        num = _driver_number_str(_first_col(df, ("driver_number", "number", "driver")))
        lookup = drivers.drop_duplicates(["session_key", "driver_number"]).set_index(["session_key", "driver_number"])["driver_id"]
        keys = pd.MultiIndex.from_arrays([df["session_key"].astype(str), num.astype(str)])
        df["driver_id"] = lookup.reindex(keys).to_numpy()
    df["lap"] = pd.to_numeric(_first_col(df, ("lap", "lap_number")), errors="coerce")
    if "duration_ns" not in df.columns and "duration_s" in df.columns:
        df["duration_ns"] = pd.to_numeric(df["duration_s"], errors="coerce") * 1e9
    if "stop_number" not in df.columns or df["stop_number"].isna().all():
        df = df.sort_values(["session_key", "driver_id", "lap"], kind="mergesort")
        df["stop_number"] = df.groupby(["session_key", "driver_id"], sort=False).cumcount() + 1
    return _select(df, "pit_stops")


def api_tables_to_raw(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convert the cached API tables of one season to the raw export schema."""
    sessions = _convert_sessions(tables)
    results, drivers = _convert_results(tables)
    laps = _convert_laps(tables["laps"])
    stints = stints_to_event_stream(tables.get("stints"), laps)
    pit_stops = _convert_pit_stops(tables.get("pit_stops"), drivers)

    def _passthrough(name: str) -> pd.DataFrame:
        tbl = tables.get(name)
        if tbl is None or tbl.empty:
            return pd.DataFrame(columns=list(RAW_COLUMNS[name]))
        return _select(tbl, name)

    weather = _passthrough("weather")
    race_control = _passthrough("race_control")
    if not race_control.empty and race_control["driver_number"].notna().any():
        race_control["driver_number"] = _driver_number_str(race_control["driver_number"])

    return {
        "sessions": sessions,
        "drivers": drivers,
        "results": results,
        "stints": stints,
        "laps": laps,
        "pit_stops": pit_stops,
        "weather": weather,
        "track_status": pd.DataFrame(columns=list(RAW_COLUMNS["track_status"])),
        "race_control": race_control,
    }


# --------------------------------------------------------------------------- dtype conformance

_SCHEMA_KIND = {"text": "string", "integer": "Int64", "real": "float64", "boolean": "boolean"}


def reference_dtypes(ref_dir: Path, table: str) -> dict[str, Any]:
    """Column dtypes of the static export (reads only the parquet schema)."""
    import pyarrow.parquet as pq

    path = Path(ref_dir) / f"{table}.parquet"
    if not path.is_file():
        return {}
    return pq.ParquetFile(path).schema_arrow.empty_table().to_pandas().dtypes.to_dict()


def conform_to_reference(df: pd.DataFrame, ref_dir: Path, table: str) -> pd.DataFrame:
    """Cast converted columns to the exact dtypes of the static export (nullable where needed)."""
    out = df.copy()
    for col, dtype in reference_dtypes(ref_dir, table).items():
        if col not in out.columns:
            continue
        try:
            out[col] = out[col].astype(dtype)
        except (TypeError, ValueError):
            fallback = "Int64" if str(dtype).lower().startswith("int") else None
            if fallback:
                out[col] = pd.to_numeric(out[col], errors="coerce").round().astype(fallback)
    return out


def validate_raw_tables(tables: dict[str, pd.DataFrame], ref_dir: Path = config.RAW_DIR) -> list[str]:
    """Schema-parity check against the static export; returns a list of human-readable issues."""
    issues: list[str] = []
    for name in RAW_TABLES:
        if name not in tables:
            issues.append(f"{name}: table missing")
            continue
        df = tables[name]
        if list(df.columns) != list(RAW_COLUMNS[name]):
            issues.append(f"{name}: columns differ from the raw schema")
        ref = reference_dtypes(ref_dir, name)
        for col, dtype in ref.items():
            if col in df.columns and pd.api.types.is_numeric_dtype(dtype) != pd.api.types.is_numeric_dtype(df[col].dtype):
                issues.append(f"{name}.{col}: dtype {df[col].dtype} vs reference {dtype}")
    return issues


# --------------------------------------------------------------------------- driver

def ingest_year(
    year: int,
    api_cache_dir: Path = config.API_CACHE_DIR,
    raw_api_dir: Path = config.RAW_API_DIR,
    ref_dir: Path = config.RAW_DIR,
    refresh: bool = False,
    incremental: bool = False,
    allow_unclassified: bool = False,
) -> Path:
    """Download/load one API season, convert it to the raw schema and write it to ``raw_api_dir/year``."""
    tables = fetch_api_season_tables(
        year,
        api_cache_dir=api_cache_dir,
        refresh=refresh,
        incremental=incremental,
        allow_unclassified=allow_unclassified,
    )
    raw = api_tables_to_raw(tables)
    raw = {name: conform_to_reference(df, ref_dir, name) for name, df in raw.items()}
    for issue in validate_raw_tables(raw, ref_dir):
        print(f"  [schema warning] {year}: {issue}")

    out_dir = Path(raw_api_dir) / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in raw.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False, compression="snappy")
    print(
        f"Ingested {year}: {raw['sessions']['session_key'].nunique()} sessions, "
        f"{len(raw['laps']):,} laps, {len(raw['stints']):,} stint events -> {out_dir}"
    )
    return out_dir


def sync_up_to(
    target_year: int,
    api_cache_dir: Path = config.API_CACHE_DIR,
    raw_api_dir: Path = config.RAW_API_DIR,
    ref_dir: Path = config.RAW_DIR,
    cleaned_dir: Path = config.CLEANED_DIR,
    refresh: bool = False,
    allow_unclassified: bool = True,
) -> list[int]:
    """Ensure all F1Archive seasons through ``target_year`` are ingested and cleaned.

    Any season after the static export (``> config.TRAIN_LAST_YEAR``) is synced incrementally
    so already-archived rounds are reused while newly available rounds are fetched and merged.
    Returns the list of API years that were ingested/updated.
    """
    from src.data import clean_training_data as ctd

    target_year = int(target_year)
    updated_years: list[int] = []
    if target_year > config.TRAIN_LAST_YEAR:
        for yr in range(config.TRAIN_LAST_YEAR + 1, target_year + 1):
            year_raw_dir = Path(raw_api_dir) / str(yr)
            # Past API seasons already converted on disk only need re-syncing if refresh=True;
            # the requested target_year is always checked incrementally for newly completed rounds.
            already_ingested = (year_raw_dir / "sessions.parquet").is_file()
            if yr < target_year and already_ingested and not refresh:
                continue
            ingest_year(
                yr,
                api_cache_dir=api_cache_dir,
                raw_api_dir=raw_api_dir,
                ref_dir=ref_dir,
                refresh=refresh,
                incremental=not refresh,
                allow_unclassified=allow_unclassified,
            )
            updated_years.append(yr)

    ctd.ensure_cleaned_data(cleaned_dir, raw_dir=ref_dir)
    present_years = ctd.cleaned_years(cleaned_dir)
    if updated_years or target_year not in present_years:
        extra = config.api_raw_year_dirs()
        ctd.run_pipeline(ref_dir, cleaned_dir, extra_raw_dirs=extra)
    return updated_years


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert F1Archive API seasons to the raw export schema.")
    parser.add_argument("--years", type=int, nargs="*", default=list(config.API_YEARS))
    parser.add_argument("--api-cache-dir", type=Path, default=config.API_CACHE_DIR)
    parser.add_argument("--raw-api-dir", type=Path, default=config.RAW_API_DIR)
    parser.add_argument("--ref-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--refresh", action="store_true", help="Re-download the season from the API.")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only download newly available or previously unclassified rounds for each season.",
    )
    parser.add_argument(
        "--allow-unclassified",
        action="store_true",
        help="Include races that have lap timing on F1Archive even if final results are not yet posted.",
    )
    args = parser.parse_args()
    for year in args.years:
        ingest_year(
            year,
            args.api_cache_dir,
            args.raw_api_dir,
            args.ref_dir,
            refresh=args.refresh,
            incremental=args.incremental,
            allow_unclassified=args.allow_unclassified,
        )
    print("Next: python -m src.data.clean_training_data")


if __name__ == "__main__":
    main()
