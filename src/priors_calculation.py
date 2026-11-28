from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_F1ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw-training-data"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed_priors"

TRACK_SHRINKAGE_K = 3
PRIOR_SMOOTH_K = 10.0

TEAM_LINEAGE_MAP = {
    "TORO ROSSO": "ALPHATAURI",
    "SCUDERIA TORO ROSSO": "ALPHATAURI",
    "RB": "ALPHATAURI",
    "RENAULT": "ALPINE",
    "FORCE INDIA": "ASTON MARTIN",
    "RACING POINT": "ASTON MARTIN",
    "SAUBER": "ALFA ROMEO",
    "ALFA ROMEO RACING": "ALFA ROMEO",
    "KICK SAUBER": "ALFA ROMEO",
}


def smooth(raw_mean: pd.Series, n: pd.Series, global_mean: float, k: float) -> pd.Series:
    """Apply Empirical Bayes shrinkage toward a global baseline."""
    return (n * raw_mean + k * global_mean) / (n + k)


def build_track_parameters(
    sessions: pd.DataFrame,
    results: pd.DataFrame,
    laps: pd.DataFrame,
    track_status: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute leakage-free expanding circuit priors and all-years track summary."""
    race_sessions = (
        sessions[sessions["session_kind"] == "race"].copy()
        if "session_kind" in sessions.columns
        else sessions.copy()
    )
    date_col = (
        "scheduled_start_utc"
        if "scheduled_start_utc" in race_sessions.columns
        else "date_start"
    )
    race_sessions["date_start"] = pd.to_datetime(race_sessions[date_col])
    race_sessions = race_sessions.sort_values("date_start").reset_index(drop=True)

    circuit_col = (
        "circuit"
        if "circuit" in race_sessions.columns
        else ("circuit_key" if "circuit_key" in race_sessions.columns else "circuit_short_name")
    )

    # 1. Per-Race Overtake Rate & Grid Correlation
    res = results.merge(
        race_sessions[["session_key", circuit_col, "date_start"]],
        on="session_key",
    )
    grid_col = "grid_position" if "grid_position" in res.columns else "grid"
    res["grid"] = pd.to_numeric(res[grid_col], errors="coerce")
    res["position"] = pd.to_numeric(res["position"], errors="coerce")
    classified = res.dropna(subset=["grid", "position"]).copy()
    classified["abs_pos_change"] = (classified["grid"] - classified["position"]).abs()

    race_overtake_stats = (
        classified.groupby(["session_key", circuit_col, "date_start"], as_index=False)
        .apply(
            lambda g: pd.Series({
                "race_overtake_rate": g["abs_pos_change"].mean(),
                "race_grid_rho": (
                    spearmanr(g["grid"], g["position"]).statistic
                    if len(g) >= 10
                    else np.nan
                ),
            }),
            include_groups=False,
        )
        .reset_index(drop=True)
    )

    # 2. Per-Race Safety Car / VSC Occurrence
    sc_sessions = set(
        track_status[
            track_status["status"]
            .astype(str)
            .str.upper()
            .isin(["4", "6", "7", "SC", "VSC"])
        ]["session_key"].unique()
    )
    race_overtake_stats["had_sc_or_vsc"] = (
        race_overtake_stats["session_key"].isin(sc_sessions).astype(float)
    )

    # 3. Per-Race Pit-Lane Time Loss & Expected Pit Stops (excluding red-flag laps)
    laps_m = laps.copy()
    if "lap_number" not in laps_m.columns and "lap" in laps_m.columns:
        laps_m["lap_number"] = laps_m["lap"]
    if "lap_duration" not in laps_m.columns and "lap_time_ns" in laps_m.columns:
        laps_m["lap_duration"] = pd.to_numeric(laps_m["lap_time_ns"], errors="coerce") / 1e9

    is_red_flag_lap = (
        laps_m["track_status"].astype(str).str.contains("5|RED", case=False, na=False)
        if "track_status" in laps_m.columns
        else False
    )
    if "is_pit_out_lap" not in laps_m.columns:
        if "pit_out_ns" in laps_m.columns:
            laps_m["is_pit_out_lap"] = (
                laps_m["pit_out_ns"].notna()
                & (laps_m["lap_number"] > 1)
                & (~is_red_flag_lap)
            )
        else:
            laps_m["is_pit_out_lap"] = False
    else:
        laps_m["is_pit_out_lap"] = laps_m["is_pit_out_lap"].fillna(False) & (~is_red_flag_lap)

    laps_m = laps_m.sort_values(["session_key", "driver_number", "lap_number"]).copy()

    is_out = laps_m["is_pit_out_lap"].fillna(False)
    if "pit_in_ns" in laps_m.columns:
        is_in = laps_m["pit_in_ns"].notna() & (laps_m["lap_number"] > 0) & (~is_red_flag_lap)
    else:
        is_in = is_out.shift(-1, fill_value=False) & (
            laps_m["driver_number"] == laps_m["driver_number"].shift(-1)
        )
    laps_m["is_pit_lap"] = is_in | is_out

    clean_mask = (
        (~laps_m["is_pit_lap"])
        & (laps_m["lap_number"] > 1)
        & (laps_m["lap_duration"].notna())
    )
    driver_clean_median = (
        laps_m[clean_mask]
        .groupby(["session_key", "driver_number"])["lap_duration"]
        .median()
        .rename("clean_pace")
    )
    laps_m = laps_m.merge(
        driver_clean_median, on=["session_key", "driver_number"], how="left"
    )

    pit_laps = laps_m[laps_m["is_pit_lap"] & laps_m["lap_duration"].notna()].copy()
    pit_laps["excess_sec"] = pit_laps["lap_duration"] - pit_laps["clean_pace"]
    valid_pit = pit_laps[(pit_laps["excess_sec"] > 5) & (pit_laps["excess_sec"] < 45)]

    race_pit_loss = (
        valid_pit.groupby("session_key")["excess_sec"]
        .apply(lambda s: s.median() * 2.0)
        .rename("race_pit_loss_sec")
        .reset_index()
    )

    stops_per_driver = (
        laps_m.groupby(["session_key", "driver_number"])["is_pit_out_lap"]
        .sum()
        .reset_index()
    )
    race_expected_stops = (
        stops_per_driver.groupby("session_key")["is_pit_out_lap"]
        .median()
        .rename("race_expected_stops")
        .reset_index()
    )

    race_metrics = (
        race_overtake_stats.merge(race_pit_loss, on="session_key", how="left")
        .merge(race_expected_stops, on="session_key", how="left")
        .sort_values("date_start")
        .reset_index(drop=True)
    )

    # 4. Leakage-Free Expanding Circuit Priors with Empirical Bayes Shrinkage
    metrics_cols = [
        ("race_overtake_rate", "circuit_overtake_rate"),
        ("race_grid_rho", "circuit_grid_spearman"),
        ("had_sc_or_vsc", "circuit_sc_rate"),
        ("race_pit_loss_sec", "circuit_pit_loss_sec"),
        ("race_expected_stops", "circuit_expected_stops"),
    ]

    for raw_col, out_col in metrics_cols:
        n_visits = (
            race_metrics.groupby(circuit_col)[raw_col]
            .transform(lambda s: s.expanding().count().shift(1))
            .fillna(0.0)
        )
        circuit_prior = (
            race_metrics.groupby(circuit_col)[raw_col]
            .transform(lambda s: s.expanding().mean().shift(1))
            .fillna(0.0)
        )
        global_prior = (
            race_metrics[raw_col]
            .expanding()
            .mean()
            .shift(1)
            .fillna(race_metrics[raw_col].median())
        )
        race_metrics[out_col] = smooth(
            circuit_prior, n_visits, global_prior, k=TRACK_SHRINKAGE_K
        )

    track_features_df = race_metrics[[
        "session_key",
        circuit_col,
        "circuit_overtake_rate",
        "circuit_grid_spearman",
        "circuit_sc_rate",
        "circuit_pit_loss_sec",
        "circuit_expected_stops",
    ]]

    # 5. Track-Level Summary Across All Years
    track_summary_df = race_metrics.groupby(circuit_col, as_index=False).agg(
        n_races=("session_key", "count"),
        overtake_rate_median=("race_overtake_rate", "median"),
        grid_spearman_median=("race_grid_rho", "median"),
        sc_rate=("had_sc_or_vsc", "mean"),
        pit_loss_sec_median=("race_pit_loss_sec", "median"),
        expected_stops_median=("race_expected_stops", "median"),
    )
    shrink_targets = [
        ("overtake_rate_median", "race_overtake_rate"),
        ("grid_spearman_median", "race_grid_rho"),
        ("sc_rate", "had_sc_or_vsc"),
        ("pit_loss_sec_median", "race_pit_loss_sec"),
        ("expected_stops_median", "race_expected_stops"),
    ]
    for summary_col, raw_col in shrink_targets:
        global_mean = race_metrics[raw_col].mean()
        track_summary_df[summary_col] = smooth(
            track_summary_df[summary_col],
            track_summary_df["n_races"],
            global_mean,
            k=TRACK_SHRINKAGE_K,
        )

    track_summary_df = track_summary_df.sort_values("n_races", ascending=False).reset_index(drop=True)
    return track_features_df, track_summary_df


def build_driver_and_constructor_priors(
    sessions: pd.DataFrame,
    results: pd.DataFrame,
    drivers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute smoothed static driver and constructor priors from race results."""
    race_sessions = (
        sessions[sessions["session_kind"] == "race"]
        if "session_kind" in sessions.columns
        else sessions
    )
    df = results.merge(race_sessions[["session_key", "year"]], on="session_key", how="inner")

    driver_meta_cols = [
        c
        for c in ["session_key", "driver_number", "driver_id", "full_name", "abbreviation", "team_name"]
        if c in drivers.columns
    ]
    df = df.merge(
        drivers[driver_meta_cols].drop_duplicates(["session_key", "driver_number"]),
        on=["session_key", "driver_number"],
        how="left",
        suffixes=("", "_drv"),
    )

    drv_id_series = (
        df["driver_id_drv"]
        if "driver_id_drv" in df.columns
        else df.get("driver_id", pd.Series(index=df.index, dtype=object))
    )
    df["driver_id"] = (
        drv_id_series.replace("", np.nan)
        .fillna(df["full_name"] if "full_name" in df.columns else np.nan)
        .fillna(df["abbreviation"] if "abbreviation" in df.columns else df["driver_number"].astype(str))
        .astype(str)
        .str.strip()
        .str.upper()
    )

    team_col = "team_name" if "team_name" in df.columns else "constructor_id"
    df["constructor_id"] = (
        df[team_col].fillna("UNKNOWN").str.strip().str.upper().replace(TEAM_LINEAGE_MAP)
    )

    grid_col = "grid_position" if "grid_position" in df.columns else "grid"
    df["grid_pos"] = pd.to_numeric(df[grid_col], errors="coerce").fillna(20)
    df["finish_pos"] = pd.to_numeric(df["position"], errors="coerce")
    df["finish_pos_filled"] = df["finish_pos"].fillna(20)
    df["points_num"] = pd.to_numeric(df.get("points", 0), errors="coerce").fillna(0.0)

    status_str = df["status"].fillna("").astype(str).str.lower().str.strip()
    is_classified = status_str.str.startswith("finished") | status_str.str.contains(r"^\+\d+\s*lap")
    is_any_dnf = (
        (~is_classified)
        & (status_str != "")
        & (~status_str.str.contains("did not start|withdrew|not classified"))
    )
    is_driver_incident = status_str.str.contains(
        r"accident|collision|spun off|crash|off track", regex=True
    )
    df["is_driver_dnf"] = (is_any_dnf & is_driver_incident).astype(int)
    df["is_car_dnf"] = (is_any_dnf & (~is_driver_incident)).astype(int)

    team_race_means = (
        df.groupby(["session_key", "constructor_id"])
        .agg(
            team_avg_grid=("grid_pos", "mean"),
            team_avg_finish=("finish_pos_filled", "mean"),
        )
        .reset_index()
    )
    df = df.merge(team_race_means, on=["session_key", "constructor_id"], how="left")
    df["vs_teammate_grid"] = df["grid_pos"] - df["team_avg_grid"]
    df["vs_teammate_finish"] = df["finish_pos_filled"] - df["team_avg_finish"]

    global_finish = df["finish_pos_filled"].mean()
    global_grid = df["grid_pos"].mean()
    global_points = df["points_num"].mean()
    global_driver_dnf = df["is_driver_dnf"].mean()
    global_car_dnf = df["is_car_dnf"].mean()

    driver_priors = (
        df.groupby("driver_id")
        .agg(
            driver_races=("session_key", "nunique"),
            raw_driver_finish=("finish_pos_filled", "mean"),
            raw_driver_grid=("grid_pos", "mean"),
            raw_vs_tm_grid=("vs_teammate_grid", "mean"),
            raw_vs_tm_finish=("vs_teammate_finish", "mean"),
            raw_driver_dnf_rate=("is_driver_dnf", "mean"),
        )
        .reset_index()
    )
    driver_priors["driver_avg_finish"] = smooth(
        driver_priors["raw_driver_finish"], driver_priors["driver_races"], global_finish, PRIOR_SMOOTH_K
    )
    driver_priors["driver_avg_grid"] = smooth(
        driver_priors["raw_driver_grid"], driver_priors["driver_races"], global_grid, PRIOR_SMOOTH_K
    )
    driver_priors["driver_vs_teammate_grid"] = smooth(
        driver_priors["raw_vs_tm_grid"], driver_priors["driver_races"], 0.0, PRIOR_SMOOTH_K
    )
    driver_priors["driver_vs_teammate_finish"] = smooth(
        driver_priors["raw_vs_tm_finish"], driver_priors["driver_races"], 0.0, PRIOR_SMOOTH_K
    )
    driver_priors["driver_crash_dnf_rate"] = smooth(
        driver_priors["raw_driver_dnf_rate"], driver_priors["driver_races"], global_driver_dnf, PRIOR_SMOOTH_K
    )
    driver_priors = driver_priors[[
        "driver_id",
        "driver_races",
        "driver_avg_finish",
        "driver_avg_grid",
        "driver_vs_teammate_grid",
        "driver_vs_teammate_finish",
        "driver_crash_dnf_rate",
    ]]

    constructor_priors = (
        df.groupby("constructor_id")
        .agg(
            team_entries=("session_key", "count"),
            raw_team_finish=("finish_pos_filled", "mean"),
            raw_team_grid=("grid_pos", "mean"),
            raw_team_points=("points_num", "mean"),
            raw_team_car_dnf_rate=("is_car_dnf", "mean"),
        )
        .reset_index()
    )
    constructor_priors["team_avg_finish"] = smooth(
        constructor_priors["raw_team_finish"], constructor_priors["team_entries"], global_finish, PRIOR_SMOOTH_K
    )
    constructor_priors["team_avg_grid"] = smooth(
        constructor_priors["raw_team_grid"], constructor_priors["team_entries"], global_grid, PRIOR_SMOOTH_K
    )
    constructor_priors["team_avg_points"] = smooth(
        constructor_priors["raw_team_points"], constructor_priors["team_entries"], global_points, PRIOR_SMOOTH_K
    )
    constructor_priors["team_car_dnf_rate"] = smooth(
        constructor_priors["raw_team_car_dnf_rate"], constructor_priors["team_entries"], global_car_dnf, PRIOR_SMOOTH_K
    )
    constructor_priors = constructor_priors[[
        "constructor_id",
        "team_entries",
        "team_avg_finish",
        "team_avg_grid",
        "team_avg_points",
        "team_car_dnf_rate",
    ]]

    return driver_priors, constructor_priors


def main() -> None:
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_parquet(RAW_F1ARCHIVE_PATH / "sessions.parquet")
    results = pd.read_parquet(RAW_F1ARCHIVE_PATH / "results.parquet")
    laps = pd.read_parquet(RAW_F1ARCHIVE_PATH / "laps.parquet")
    track_status = pd.read_parquet(RAW_F1ARCHIVE_PATH / "track_status.parquet")
    drivers = pd.read_parquet(RAW_F1ARCHIVE_PATH / "drivers.parquet")

    track_features_df, track_summary_df = build_track_parameters(
        sessions, results, laps, track_status
    )
    driver_priors, constructor_priors = build_driver_and_constructor_priors(
        sessions, results, drivers
    )

    track_features_df.to_parquet(OUTPUT_PATH / "track_features.parquet", index=False)
    track_summary_df.to_parquet(OUTPUT_PATH / "track_summary.parquet", index=False)
    driver_priors.to_parquet(OUTPUT_PATH / "driver_priors.parquet", index=False)
    constructor_priors.to_parquet(OUTPUT_PATH / "constructor_priors.parquet", index=False)


if __name__ == "__main__":
    main()
