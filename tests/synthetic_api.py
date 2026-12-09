"""Build API-shaped season tables from the cleaned export, to test the API -> raw adapter offline.

The shapes mimic what ``F1ArchiveClient`` returns (one row per stint with ``from_ns`` / ``to_ns`` /
``max_age``, results with ``grid`` and integer driver numbers, qualifying results keyed by the race
session, ...). The real 2025/2026 cache is not needed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def make_api_tables(cleaned_dir: Path, race_keys: list[str], stint_variant: str = "full") -> dict[str, pd.DataFrame]:
    """``stint_variant``: ``full`` keeps new/start_lap, ``max_age_only`` keeps only max_age."""
    rd = lambda t: pd.read_parquet(Path(cleaned_dir) / f"{t}.parquet")  # noqa: E731
    sessions, results, drivers = rd("sessions"), rd("results"), rd("drivers")
    race_s = sessions.loc[sessions["session_key"].isin(race_keys)]

    api_sessions = pd.DataFrame(
        {
            "session_key": race_s["session_key"],
            "year": race_s["year"],
            "round": race_s["round"],
            "slug": race_s["event_slug"],
            "circuit": race_s["circuit"],
            "circuit_key": race_s["circuit_key"].astype(str).str.upper(),
            "total_laps": race_s["total_laps"].astype(int),
        }
    ).reset_index(drop=True)

    drv_cols = drivers[["session_key", "driver_number", "full_name", "team_colour", "reference", "country_code"]]
    res = results.loc[results["session_key"].isin(race_keys)].merge(drv_cols, on=["session_key", "driver_number"], how="left")
    res = res.merge(race_s[["session_key", "year", "round", "circuit"]], on="session_key")
    res["driver_number"] = res["driver_number"].astype(int)
    res["number"] = res["driver_number"]
    res = res.rename(columns={"grid_position": "grid"}).drop(columns=["driver_id"])
    res["circuit_key"] = res["session_key"].map(api_sessions.set_index("session_key")["circuit_key"])

    quals = sessions.loc[sessions["session_kind"].astype(str).str.lower() == "qualifying", ["session_key", "year", "round"]]
    q_map = race_s[["session_key", "year", "round"]].merge(quals, on=["year", "round"], suffixes=("", "_q"))
    q_res = results.merge(q_map[["session_key_q", "session_key"]], left_on="session_key", right_on="session_key_q", suffixes=("_orig", ""))
    q_res = q_res.drop(columns=["session_key_orig", "session_key_q"])
    q_res["driver_number"] = q_res["driver_number"].astype(int)

    laps = rd("laps")
    laps = laps.loc[laps["session_key"].isin(race_keys)].copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap"]
    laps["tyre_age"] = pd.NA  # API-only column that used to leak into the features

    st = rd("stints")
    st = st.loc[st["session_key"].isin(race_keys)].sort_values(["session_key", "driver_number", "ts_ns"])
    grp = st.groupby(["session_key", "driver_number", "stint"], sort=False)
    api_stints = grp.agg(
        compound=("compound", "first"),
        from_ns=("ts_ns", "min"),
        to_ns=("ts_ns", "max"),
        max_age=("stint_age", "max"),
        new=("new", "first"),
        start_lap=("start_lap", "first"),
    ).reset_index()
    api_stints["driver"] = api_stints["driver_number"].astype(int)
    api_stints = api_stints.drop(columns=["driver_number"])
    if stint_variant == "max_age_only":
        api_stints = api_stints.drop(columns=["new", "start_lap"])

    pit = rd("pit_stops")
    pit = pit.loc[pit["session_key"].isin(race_keys)].copy()
    pit = pit.merge(drivers[["session_key", "driver_id", "driver_number"]], on=["session_key", "driver_id"], how="left")
    pit["driver_number"] = pit["driver_number"].astype(int)
    pit = pit.drop(columns=["driver_id"])  # the live API identifies drivers by number

    return {
        "sessions": api_sessions,
        "results": res,
        "qualifying_results": q_res,
        "laps": laps.reset_index(drop=True),
        "stints": api_stints,
        "pit_stops": pit.reset_index(drop=True),
        "weather": rd("weather").loc[lambda d: d["session_key"].isin(race_keys)].reset_index(drop=True),
        "race_control": rd("race_control").loc[lambda d: d["session_key"].isin(race_keys)].reset_index(drop=True),
    }


def write_static_without(raw_dir: Path, out_dir: Path, race_keys: list[str]) -> None:
    """Copy the static raw export, dropping the given races (and their qualifying) entirely."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = pd.read_parquet(Path(raw_dir) / "sessions.parquet")
    race_s = sessions.loc[sessions["session_key"].isin(race_keys), ["year", "round"]]
    drop_keys = set(
        sessions.merge(race_s.drop_duplicates(), on=["year", "round"])["session_key"]
    )
    for path in Path(raw_dir).glob("*.parquet"):
        df = pd.read_parquet(path)
        if "session_key" in df.columns:
            df = df.loc[~df["session_key"].isin(drop_keys)]
        df.to_parquet(out_dir / path.name, index=False)
