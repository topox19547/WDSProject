"""Interactive CLI to inspect Model A / Model A+ / Model B / Model C predictions vs actual race results."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.data.clean_training_data import DEFAULT_OUT_DIR, cleaned_years, ensure_cleaned_data
from src.data.f1archive import F1ArchiveClient
from src.data.ingest import sync_up_to
from src.models.common import (
    align_categories,
    enforce_podium_win_coherence,
    fill_unranked_positions,
    normalize_race_probabilities,
    rank_scores_to_positions,
    standardize_constructor_id,
)
from src.models.model_a.evaluate import DEFAULT_TEST_2025_PATH
from src.models.model_a.train import DEFAULT_BUNDLE_PATH, DEFAULT_DATASET_PATH
from src.models.model_a_plus.features import DEFAULT_TRAIN_CACHE_PATH, build_eval_year_dataset
from src.models.model_a_plus.model import DEFAULT_BUNDLE_PATH as DEFAULT_PLUS_BUNDLE_PATH, predict_plus
from src.models.model_b.features import (
    DEFAULT_TRAIN_CACHE_PATH as DEFAULT_B_TRAIN_PATH,
    build_or_load_eval_year_dataset as build_or_load_model_b_eval_dataset,
    build_or_load_train_dataset as build_or_load_model_b_dataset,
)
from src.models.model_b.model import DEFAULT_BUNDLE_PATH as DEFAULT_B_BUNDLE_PATH, predict_model_b
from src.models.model_c.features import (
    DEFAULT_MASTER_CACHE_PATH as DEFAULT_C_MASTER_PATH,
    build_or_load_master_dataset as build_or_load_model_c_dataset,
)
from src.models.model_c.model import (
    DEFAULT_CACHE_DIR as DEFAULT_C_CACHE_DIR,
    fit_or_load_model_c,
    predict_model_c,
    slice_training_before,
)

DEFAULT_RAW_DIR = DEFAULT_OUT_DIR
DEFAULT_TRAIN_PATH = DEFAULT_DATASET_PATH
DEFAULT_PLUS_TRAIN_PATH = DEFAULT_TRAIN_CACHE_PATH


def load_year_races(year: int, train_path: Path, test_2025_path: Path) -> pd.DataFrame:
    """Load race rows for the requested year from local datasets or F1Archive API."""
    frames: list[pd.DataFrame] = []
    for path in (train_path, test_2025_path):
        if path.exists():
            df = pd.read_parquet(path)
            if "year" in df.columns:
                sub = df.loc[df["year"] == year].copy()
                if not sub.empty:
                    frames.append(sub)

    if frames:
        return pd.concat(frames, ignore_index=True)

    # Fallback: fetch directly from F1Archive API for any other archived year
    client = F1ArchiveClient()
    season = client.get_season(year)
    gp_events = [e for e in season.get("events", []) if not e.get("is_testing")]
    rows: list[pd.DataFrame] = []
    for event in gp_events:
        slug = event["slug"]
        has_race = any(
            (s.get("slug") or s.get("session_slug") or s.get("name", "")).lower() == "race"
            for s in event.get("sessions", [])
        )
        if not has_race:
            continue
        res = client.get_session_results(year, slug, "race")
        if res.empty:
            continue
        res = res.copy()
        res["session_key"] = f"{year}-{slug}-race"
        res["year"] = year
        res["round"] = int(event.get("round", 0))
        res["circuit_key"] = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()
        rows.append(res)

    if not rows:
        raise ValueError(f"No race data found for year {year}.")

    raw = pd.concat(rows, ignore_index=True)
    driver_name = raw["full_name"] if "full_name" in raw.columns else pd.Series(pd.NA, index=raw.index)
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
            "grid_position": grid_position,
            "driver_id": driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "constructor_id": standardize_constructor_id(raw["team_name"]),
            "circuit_key": raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "final_position": final_position,
            "status": raw["status"].astype("string") if "status" in raw.columns else "",
        }
    )


def select_race(df_year: pd.DataFrame, race_arg: str | None) -> str:
    """List races for the year and resolve the user's race selection."""
    races = list(df_year["session_key"].drop_duplicates())
    if not races:
        raise ValueError("No races found for the selected year.")

    if race_arg is None:
        print(f"\nAvailable races ({len(races)}):")
        for idx, sk in enumerate(races, start=1):
            print(f"  {idx:>2}. {sk}")
        race_arg = input("\nEnter race number or name (e.g. 1 or silverstone): ").strip()

    if race_arg.isdigit():
        idx = int(race_arg) - 1
        if 0 <= idx < len(races):
            return races[idx]
        raise ValueError(f"Race number {race_arg} out of range (1..{len(races)}).")

    query = race_arg.strip().lower()
    exact = [r for r in races if r.lower() == query]
    if exact:
        return exact[0]

    matches = [r for r in races if query in r.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous race '{race_arg}'. Matches: {matches}")
    raise ValueError(f"No race matching '{race_arg}' found.")


def predict_and_display(race_df: pd.DataFrame, bundle: dict, model_version: str) -> None:
    """Run Model A or Model A+ predictions on a single race and print side-by-side results."""
    session_key = str(race_df["session_key"].iloc[0])
    aligned = align_categories(race_df, bundle["categorical_dtypes"])

    if model_version == "a+":
        models = (
            bundle["ranker"],
            bundle["win_classifier"],
            bundle["podium_classifier"],
            bundle["win_logreg_anchor"],
            bundle["pod_logreg_anchor"],
        )
        pred_pos, win_probs, pod_probs = predict_plus(aligned, models)
    else:
        X = aligned[bundle["features"]]
        groups = aligned["session_key"]
        scores = bundle["ranker"].predict(X)
        pred_pos = rank_scores_to_positions(groups, scores)
        win_probs = normalize_race_probabilities(
            groups, bundle["win_classifier"].predict_proba(X)[:, 1], target_sum=1.0
        )
        pod_probs = enforce_podium_win_coherence(
            groups,
            win_probs,
            normalize_race_probabilities(
                groups, bundle["podium_classifier"].predict_proba(X)[:, 1], target_sum=3.0
            ),
            target_sum=3.0,
        )

    view = pd.DataFrame(
        {
            "driver_id": race_df["driver_id"].astype(str).to_numpy(),
            "constructor_id": race_df["constructor_id"].astype(str).to_numpy(),
            "grid_position": race_df["grid_position"].astype(int).to_numpy(),
            "pred_pos": pred_pos,
            "win_prob": win_probs,
            "pod_prob": pod_probs,
            "actual_pos": race_df["final_position"].astype(int).to_numpy(),
            "status": race_df["status"].astype(str).to_numpy() if "status" in race_df.columns else "",
        }
    )

    pred_order = view.sort_values("pred_pos").reset_index(drop=True)
    act_order = view.sort_values("actual_pos").reset_index(drop=True)

    # Top Win & Podium summary
    top_win = view.sort_values("win_prob", ascending=False).reset_index(drop=True)
    top_pod = view.sort_values("pod_prob", ascending=False).reset_index(drop=True)
    actual_winner = act_order.iloc[0]

    print(f"\n==================== {session_key} ====================")
    print("\n--- Expected vs Actual Winner ---")
    print(
        f"Expected Winner (Ranker #1) : {pred_order.iloc[0]['driver_id']} "
        f"({pred_order.iloc[0]['constructor_id']}, Grid P{pred_order.iloc[0]['grid_position']})"
    )
    print(
        f"Highest P(Win)              : {top_win.iloc[0]['driver_id']} "
        f"({top_win.iloc[0]['win_prob']:.1%})"
    )
    print(
        f"Actual Winner               : {actual_winner['driver_id']} "
        f"({actual_winner['constructor_id']}, Grid P{actual_winner['grid_position']})"
    )

    print("\n--- Expected Podium (Top 3 by Ranker & P(Podium)) vs Actual Podium ---")
    print(f"{'Pos':<4} {'Ranker Podium':<24} {'Top P(Podium)':<30} {'Actual Podium':<24}")
    print("-" * 86)
    for i in range(min(3, len(view))):
        r_str = f"{pred_order.iloc[i]['driver_id'][:18]} (G{pred_order.iloc[i]['grid_position']})"
        p_str = f"{top_pod.iloc[i]['driver_id'][:18]} ({top_pod.iloc[i]['pod_prob']:.1%})"
        a_str = f"P{act_order.iloc[i]['actual_pos']} {act_order.iloc[i]['driver_id'][:18]}"
        print(f"P{i + 1:<3} {r_str:<24} {p_str:<30} {a_str:<24}")

    print("\n--- Full Finishing Order: Predicted vs Actual ---")
    print(
        f"{'Pred':<4} {'Driver':<20} {'Team':<14} {'Grid':>4} {'P(Win)':>7} {'P(Pod)':>7}  |  "
        f"{'Act':<4} {'Driver':<20} {'Team':<14} {'Grid':>4} {'Status'}"
    )
    print("-" * 116)
    for i in range(len(view)):
        pr = pred_order.iloc[i]
        ar = act_order.iloc[i]
        print(
            f"P{pr['pred_pos']:<3} {pr['driver_id'][:19]:<20} {pr['constructor_id'][:13]:<14} "
            f"{pr['grid_position']:>4} {pr['win_prob']:>6.1%} {pr['pod_prob']:>6.1%}  |  "
            f"P{ar['actual_pos']:<3} {ar['driver_id'][:19]:<20} {ar['constructor_id'][:13]:<14} "
            f"{ar['grid_position']:>4} {ar['status']}"
        )

    rho, _ = spearmanr(view["pred_pos"], view["actual_pos"])
    mae = mean_absolute_error(view["actual_pos"], view["pred_pos"])
    podium_overlap = len(set(pred_order.head(3)["driver_id"]) & set(act_order.head(3)["driver_id"]))
    print(
        f"\nRace Metrics -> Spearman rho: {rho:.4f} | Position MAE: {mae:.2f} | "
        f"Podium Overlap: {podium_overlap}/3"
    )


def predict_and_display_model_b(race_laps_df: pd.DataFrame, bundle: dict, lap_arg: int | None) -> None:
    """Run Model B live lap-by-lap predictions at any chosen lap of the race."""
    session_key = str(race_laps_df["session_key"].iloc[0])
    max_lap = int(race_laps_df["lap_number"].max())
    total_laps = int(race_laps_df["total_race_laps"].iloc[0])

    lap_num = lap_arg
    if lap_num is None:
        lap_num = int(input(f"Enter lap number (1..{max_lap}): ").strip())
    if not (1 <= lap_num <= max_lap):
        raise ValueError(f"Lap {lap_num} out of range (1..{max_lap}) for {session_key}.")

    lap_df = race_laps_df.loc[race_laps_df["lap_number"] == lap_num].sort_values("lap_position").reset_index(drop=True)
    if lap_df.empty:
        raise ValueError(f"No active drivers found at lap {lap_num} for {session_key}.")

    preds = predict_model_b(lap_df, bundle)

    active_view = pd.DataFrame(
        {
            "driver_id": lap_df["driver_id"].astype(str).to_numpy(),
            "constructor_id": lap_df["constructor_id"].astype(str).to_numpy(),
            "grid_position": lap_df["grid_position"].astype(int).to_numpy(),
            "live_pos": lap_df["lap_position"].astype(int).to_numpy(),
            "compound": lap_df["compound"].astype(str).to_numpy(),
            "tyre_age": lap_df["tyre_age"].astype(int).to_numpy(),
            "stops": lap_df["stops_completed"].astype(int).to_numpy(),
            "pred_pos": preds["pred_pos"],
            "win_prob": preds["p_win"],
            "pod_prob": preds["p_pod"],
            "p_more_pit": preds["pred_will_pit_again"],
            "p_pit3": preds["pred_pit_within_3_laps"],
            "est_pit_in": preds["pred_laps_until_next_pit"],
            "actual_pos": lap_df["final_position"].astype(int).to_numpy(),
            "status": lap_df["status"].astype(str).to_numpy(),
            "is_active": True,
        }
    )

    # Identify drivers already retired before lap_num so the full field is visible
    active_drivers = set(active_view["driver_id"])
    last_seen = (
        race_laps_df.sort_values("lap_number")
        .groupby("driver_id", as_index=False, observed=True)
        .last()
    )
    retired_df = last_seen.loc[~last_seen["driver_id"].astype(str).isin(active_drivers)].copy()
    if not retired_df.empty:
        retired_df = retired_df.sort_values("lap_number", ascending=False).reset_index(drop=True)
        n_act = len(active_view)
        ret_view = pd.DataFrame(
            {
                "driver_id": retired_df["driver_id"].astype(str).to_numpy(),
                "constructor_id": retired_df["constructor_id"].astype(str).to_numpy(),
                "grid_position": retired_df["grid_position"].astype(int).to_numpy(),
                "live_pos": np.arange(n_act + 1, n_act + 1 + len(retired_df), dtype=int),
                "compound": retired_df["compound"].astype(str).to_numpy(),
                "tyre_age": retired_df["tyre_age"].astype(int).to_numpy(),
                "stops": retired_df["stops_completed"].astype(int).to_numpy(),
                "pred_pos": np.arange(n_act + 1, n_act + 1 + len(retired_df), dtype=int),
                "win_prob": np.zeros(len(retired_df), dtype=float),
                "pod_prob": np.zeros(len(retired_df), dtype=float),
                "p_more_pit": np.zeros(len(retired_df), dtype=float),
                "p_pit3": np.zeros(len(retired_df), dtype=float),
                "est_pit_in": np.full(len(retired_df), np.nan, dtype=float),
                "actual_pos": retired_df["final_position"].astype(int).to_numpy(),
                "status": [f"OUT (L{int(l)})" for l in retired_df["lap_number"]],
                "is_active": False,
            }
        )
        full_view = pd.concat([active_view, ret_view], ignore_index=True)
    else:
        full_view = active_view

    pred_order = full_view.sort_values("pred_pos").reset_index(drop=True)
    act_order = full_view.sort_values("actual_pos").reset_index(drop=True)
    top_win = active_view.sort_values("win_prob", ascending=False).reset_index(drop=True)
    top_pod = active_view.sort_values("pod_prob", ascending=False).reset_index(drop=True)
    actual_winner = act_order.iloc[0]

    progress_pct = (lap_num / max(total_laps, 1)) * 100.0
    print(f"\n==================== {session_key} — Lap {lap_num}/{total_laps} ({progress_pct:.1f}%) ====================")
    print("\n--- Expected vs Actual Winner ---")
    print(
        f"Expected Winner (Ranker #1) : {pred_order.iloc[0]['driver_id']} "
        f"(Live P{pred_order.iloc[0]['live_pos']}, {pred_order.iloc[0]['compound']} age {pred_order.iloc[0]['tyre_age']})"
    )
    print(f"Highest P(Win)              : {top_win.iloc[0]['driver_id']} ({top_win.iloc[0]['win_prob']:.1%})")
    print(
        f"Actual Winner               : {actual_winner['driver_id']} "
        f"({actual_winner['constructor_id']}, Grid P{actual_winner['grid_position']})"
    )

    print("\n--- Expected Podium (Top 3 by Ranker & P(Podium)) vs Actual Podium ---")
    print(f"{'Pos':<4} {'Ranker Podium':<24} {'Top P(Podium)':<30} {'Actual Podium':<24}")
    print("-" * 86)
    for i in range(min(3, len(top_pod))):
        r_str = f"{pred_order.iloc[i]['driver_id'][:18]} (P{pred_order.iloc[i]['live_pos']})"
        p_str = f"{top_pod.iloc[i]['driver_id'][:18]} ({top_pod.iloc[i]['pod_prob']:.1%})"
        a_str = f"P{act_order.iloc[i]['actual_pos']} {act_order.iloc[i]['driver_id'][:18]}"
        print(f"P{i + 1:<3} {r_str:<24} {p_str:<30} {a_str:<24}")

    print("\n--- Live State, Head 1 Pit Forecasts & Head 2 Finishing Order ---")
    print(
        f"{'Pred':<4} {'Driver':<19} {'Live':>4} {'Tyre(Age)':<10} {'P(Pit3)':>7} {'MorePit':>7} {'PitIn':>5} "
        f"{'P(Win)':>7} {'P(Pod)':>7}  |  {'Act':<4} {'Driver':<19} {'Status'}"
    )
    print("-" * 124)
    for i in range(len(full_view)):
        pr = pred_order.iloc[i]
        ar = act_order.iloc[i]
        tyre_str = f"{pr['compound'][:1]}({pr['tyre_age']})" if pr["is_active"] else "OUT"
        pit_in_str = f"{pr['est_pit_in']:4.1f}" if (pr["is_active"] and pr["p_more_pit"] >= 0.25) else "   -"
        print(
            f"P{pr['pred_pos']:<3} {pr['driver_id'][:18]:<19} {pr['live_pos']:>4} {tyre_str:<10} "
            f"{pr['p_pit3']:>6.1%} {pr['p_more_pit']:>6.1%} {pit_in_str:>5} "
            f"{pr['win_prob']:>6.1%} {pr['pod_prob']:>6.1%}  |  "
            f"P{ar['actual_pos']:<3} {ar['driver_id'][:18]:<19} {ar['status']}"
        )

    rho_b, _ = spearmanr(active_view["pred_pos"], active_view["actual_pos"])
    mae_b = mean_absolute_error(active_view["actual_pos"], active_view["pred_pos"])
    rho_live, _ = spearmanr(active_view["live_pos"], active_view["actual_pos"])
    mae_live = mean_absolute_error(active_view["actual_pos"], active_view["live_pos"])
    pod_overlap = len(set(pred_order.head(3)["driver_id"]) & set(act_order.head(3)["driver_id"]))
    print(
        f"\nLap {lap_num} Active Metrics ({len(active_view)} cars) -> "
        f"Model B: rho={rho_b:.4f}, MAE={mae_b:.2f} | "
        f"Live Pos: rho={rho_live:.4f}, MAE={mae_live:.2f} | Podium Overlap: {pod_overlap}/3"
    )


def predict_and_display_model_c(
    race_laps_df: pd.DataFrame,
    bundle: dict,
    lap_arg: int | None,
    cache_hit: bool = False,
    cache_path: Path | None = None,
) -> None:
    """Run Model C expanding-window live lap-by-lap predictions at any chosen lap."""
    session_key = str(race_laps_df["session_key"].iloc[0])
    max_lap = int(race_laps_df["lap_number"].max())
    total_laps = int(race_laps_df["total_race_laps"].iloc[0])
    is_classified = (
        bool(race_laps_df["is_classified_race"].iloc[0])
        if "is_classified_race" in race_laps_df.columns
        else bool(race_laps_df["final_position"].notna().any())
    )

    lap_num = lap_arg
    if lap_num is None:
        lap_num = int(input(f"Enter lap number (1..{max_lap}): ").strip())
    if not (1 <= lap_num <= max_lap):
        raise ValueError(f"Lap {lap_num} out of range (1..{max_lap}) for {session_key}.")

    lap_df = race_laps_df.loc[race_laps_df["lap_number"] == lap_num].sort_values("lap_position").reset_index(drop=True)
    if lap_df.empty:
        raise ValueError(f"No active drivers found at lap {lap_num} for {session_key}.")

    preds = predict_model_c(lap_df, bundle)

    actual_pos_col = (
        lap_df["final_position"].to_numpy(dtype=float) if is_classified else np.full(len(lap_df), np.nan, dtype=float)
    )
    active_view = pd.DataFrame(
        {
            "driver_id": lap_df["driver_id"].astype(str).to_numpy(),
            "constructor_id": lap_df["constructor_id"].astype(str).to_numpy(),
            "grid_position": lap_df["grid_position"].astype(int).to_numpy(),
            "live_pos": lap_df["lap_position"].astype(int).to_numpy(),
            "compound": lap_df["compound"].astype(str).to_numpy(),
            "tyre_age": lap_df["tyre_age"].astype(int).to_numpy(),
            "stops": lap_df["stops_completed"].astype(int).to_numpy(),
            "pred_pos": preds["pred_pos"],
            "win_prob": preds["p_win"],
            "pod_prob": preds["p_pod"],
            "p_more_pit": preds["pred_will_pit_again"],
            "p_pit3": preds["pred_pit_within_3_laps"],
            "est_pit_in": preds["pred_laps_until_next_pit"],
            "actual_pos": actual_pos_col,
            "status": lap_df["status"].astype(str).to_numpy(),
            "is_active": True,
        }
    )

    active_drivers = set(active_view["driver_id"])
    last_seen = (
        race_laps_df.sort_values("lap_number")
        .groupby("driver_id", as_index=False, observed=True)
        .last()
    )
    retired_df = last_seen.loc[~last_seen["driver_id"].astype(str).isin(active_drivers)].copy()
    if not retired_df.empty:
        retired_df = retired_df.sort_values("lap_number", ascending=False).reset_index(drop=True)
        n_act = len(active_view)
        ret_actual = (
            retired_df["final_position"].to_numpy(dtype=float)
            if is_classified
            else np.full(len(retired_df), np.nan, dtype=float)
        )
        ret_view = pd.DataFrame(
            {
                "driver_id": retired_df["driver_id"].astype(str).to_numpy(),
                "constructor_id": retired_df["constructor_id"].astype(str).to_numpy(),
                "grid_position": retired_df["grid_position"].astype(int).to_numpy(),
                "live_pos": np.arange(n_act + 1, n_act + 1 + len(retired_df), dtype=int),
                "compound": retired_df["compound"].astype(str).to_numpy(),
                "tyre_age": retired_df["tyre_age"].astype(int).to_numpy(),
                "stops": retired_df["stops_completed"].astype(int).to_numpy(),
                "pred_pos": np.arange(n_act + 1, n_act + 1 + len(retired_df), dtype=int),
                "win_prob": np.zeros(len(retired_df), dtype=float),
                "pod_prob": np.zeros(len(retired_df), dtype=float),
                "p_more_pit": np.zeros(len(retired_df), dtype=float),
                "p_pit3": np.zeros(len(retired_df), dtype=float),
                "est_pit_in": np.full(len(retired_df), np.nan, dtype=float),
                "actual_pos": ret_actual,
                "status": [f"OUT (L{int(l)})" for l in retired_df["lap_number"]],
                "is_active": False,
            }
        )
        full_view = pd.concat([active_view, ret_view], ignore_index=True)
    else:
        full_view = active_view

    pred_order = full_view.sort_values("pred_pos").reset_index(drop=True)
    top_win = active_view.sort_values("win_prob", ascending=False).reset_index(drop=True)
    top_pod = active_view.sort_values("pod_prob", ascending=False).reset_index(drop=True)

    meta = bundle.get("metadata", {})
    cache_tag = "cache hit" if cache_hit else "freshly fitted"
    if meta:
        print(
            f"\nModel C Cutoff: trained on {meta['n_train_races']} prior races "
            f"({meta['first_train_session']} -> {meta['last_train_session']}) [{cache_tag}]"
        )
        if cache_path is not None:
            print(f"Bundle cache  : {cache_path}")

    progress_pct = (lap_num / max(total_laps, 1)) * 100.0
    print(f"\n==================== {session_key} — Lap {lap_num}/{total_laps} ({progress_pct:.1f}%) ====================")

    if is_classified:
        act_order = full_view.sort_values("actual_pos").reset_index(drop=True)
        actual_winner = act_order.iloc[0]
        print("\n--- Expected vs Actual Winner ---")
        print(
            f"Expected Winner (Ranker #1) : {pred_order.iloc[0]['driver_id']} "
            f"(Live P{pred_order.iloc[0]['live_pos']}, {pred_order.iloc[0]['compound']} age {pred_order.iloc[0]['tyre_age']})"
        )
        print(f"Highest P(Win)              : {top_win.iloc[0]['driver_id']} ({top_win.iloc[0]['win_prob']:.1%})")
        print(
            f"Actual Winner               : {actual_winner['driver_id']} "
            f"({actual_winner['constructor_id']}, Grid P{actual_winner['grid_position']})"
        )

        print("\n--- Expected Podium (Top 3 by Ranker & P(Podium)) vs Actual Podium ---")
        print(f"{'Pos':<4} {'Ranker Podium':<24} {'Top P(Podium)':<30} {'Actual Podium':<24}")
        print("-" * 86)
        for i in range(min(3, len(top_pod))):
            r_str = f"{pred_order.iloc[i]['driver_id'][:18]} (P{pred_order.iloc[i]['live_pos']})"
            p_str = f"{top_pod.iloc[i]['driver_id'][:18]} ({top_pod.iloc[i]['pod_prob']:.1%})"
            a_str = f"P{int(act_order.iloc[i]['actual_pos'])} {act_order.iloc[i]['driver_id'][:18]}"
            print(f"P{i + 1:<3} {r_str:<24} {p_str:<30} {a_str:<24}")

        print("\n--- Live State, Head 1 Pit Forecasts & Head 2 Finishing Order ---")
        print(
            f"{'Pred':<4} {'Driver':<19} {'Live':>4} {'Tyre(Age)':<10} {'P(Pit3)':>7} {'MorePit':>7} {'PitIn':>5} "
            f"{'P(Win)':>7} {'P(Pod)':>7}  |  {'Act':<4} {'Driver':<19} {'Status'}"
        )
        print("-" * 124)
        for i in range(len(full_view)):
            pr = pred_order.iloc[i]
            ar = act_order.iloc[i]
            tyre_str = f"{pr['compound'][:1]}({pr['tyre_age']})" if pr["is_active"] else "OUT"
            pit_in_str = f"{pr['est_pit_in']:4.1f}" if (pr["is_active"] and pr["p_more_pit"] >= 0.25) else "   -"
            print(
                f"P{pr['pred_pos']:<3} {pr['driver_id'][:18]:<19} {pr['live_pos']:>4} {tyre_str:<10} "
                f"{pr['p_pit3']:>6.1%} {pr['p_more_pit']:>6.1%} {pit_in_str:>5} "
                f"{pr['win_prob']:>6.1%} {pr['pod_prob']:>6.1%}  |  "
                f"P{int(ar['actual_pos']):<3} {ar['driver_id'][:18]:<19} {ar['status']}"
            )

        rho_c, _ = spearmanr(active_view["pred_pos"], active_view["actual_pos"])
        mae_c = mean_absolute_error(active_view["actual_pos"], active_view["pred_pos"])
        rho_live, _ = spearmanr(active_view["live_pos"], active_view["actual_pos"])
        mae_live = mean_absolute_error(active_view["actual_pos"], active_view["live_pos"])
        pod_overlap = len(set(pred_order.head(3)["driver_id"]) & set(act_order.head(3)["driver_id"]))
        print(
            f"\nLap {lap_num} Active Metrics ({len(active_view)} cars) -> "
            f"Model C: rho={rho_c:.4f}, MAE={mae_c:.2f} | "
            f"Live Pos: rho={rho_live:.4f}, MAE={mae_live:.2f} | Podium Overlap: {pod_overlap}/3"
        )
    else:
        print("\n--- Live Forecast (Race Not Yet Classified) ---")
        print(
            f"Expected Winner (Ranker #1) : {pred_order.iloc[0]['driver_id']} "
            f"(Live P{pred_order.iloc[0]['live_pos']}, {pred_order.iloc[0]['compound']} age {pred_order.iloc[0]['tyre_age']})"
        )
        print(f"Highest P(Win)              : {top_win.iloc[0]['driver_id']} ({top_win.iloc[0]['win_prob']:.1%})")
        print(
            f"\n{'Pred':<4} {'Driver':<19} {'Live':>4} {'Tyre(Age)':<10} {'P(Pit3)':>7} {'MorePit':>7} {'PitIn':>5} "
            f"{'P(Win)':>7} {'P(Pod)':>7}"
        )
        print("-" * 78)
        for i in range(len(full_view)):
            pr = pred_order.iloc[i]
            tyre_str = f"{pr['compound'][:1]}({pr['tyre_age']})" if pr["is_active"] else "OUT"
            pit_in_str = f"{pr['est_pit_in']:4.1f}" if (pr["is_active"] and pr["p_more_pit"] >= 0.25) else "   -"
            print(
                f"P{pr['pred_pos']:<3} {pr['driver_id'][:18]:<19} {pr['live_pos']:>4} {tyre_str:<10} "
                f"{pr['p_pit3']:>6.1%} {pr['p_more_pit']:>6.1%} {pit_in_str:>5} "
                f"{pr['win_prob']:>6.1%} {pr['pod_prob']:>6.1%}"
            )


def select_model_version(model_arg: str | None) -> str:
    """Prompt for or normalize the model version ('a', 'a+', 'b', or 'c')."""
    if model_arg is None:
        model_arg = input("Select model version [A / A+ / B / C] (default A+): ").strip() or "a+"

    normalized = model_arg.strip().lower()
    if normalized in ("a", "model_a", "model-a"):
        return "a"
    if normalized in ("a+", "plus", "model_a+", "model_a_plus", "model-a+"):
        return "a+"
    if normalized in ("b", "model_b", "model-b"):
        return "b"
    if normalized in ("c", "model_c", "model-c"):
        return "c"
    raise ValueError(f"Unknown model version '{model_arg}'. Choose 'A', 'A+', 'B', or 'C'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Model A, A+, B, or C predictions vs actuals for a race.")
    parser.add_argument("--model", type=str, default=None, help="Model version: 'A', 'A+', 'B', or 'C'.")
    parser.add_argument("--year", type=int, default=None, help="Season year (e.g. 2018-2026+).")
    parser.add_argument("--race", type=str, default=None, help="Race number or name/slug substring.")
    parser.add_argument("--lap", type=int, default=None, help="Lap number (used by Model B and Model C).")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional explicit bundle path.")
    parser.add_argument("--train-dataset", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--plus-train-dataset", type=Path, default=DEFAULT_PLUS_TRAIN_PATH)
    parser.add_argument("--b-train-dataset", type=Path, default=DEFAULT_B_TRAIN_PATH)
    parser.add_argument("--c-master-dataset", type=Path, default=DEFAULT_C_MASTER_PATH)
    parser.add_argument("--c-cache-dir", type=Path, default=DEFAULT_C_CACHE_DIR)
    parser.add_argument("--test-dataset", type=Path, default=DEFAULT_TEST_2025_PATH)
    parser.add_argument("--sync", action="store_true", help="Incrementally sync F1Archive API up to --year before running Model C.")
    parser.add_argument("--no-sync", action="store_true", help="Never contact F1Archive API automatically in Model C.")
    parser.add_argument("--refresh-data", action="store_true", help="Rebuild cached Model C master dataset.")
    parser.add_argument("--retrain", action="store_true", help="Force refitting Model C for the selected race cutoff.")
    parser.add_argument("--no-cache", action="store_true", help="Disable Model C cutoff bundle caching.")
    args = parser.parse_args()

    model_version = select_model_version(args.model)
    ensure_cleaned_data(DEFAULT_RAW_DIR)

    year = args.year
    if year is None:
        year = int(input("Enter season year (e.g. 2018-2026+): ").strip())

    if model_version == "c":
        if not args.no_sync and (args.sync or year not in cleaned_years(DEFAULT_RAW_DIR)):
            sync_up_to(year, cleaned_dir=DEFAULT_RAW_DIR)

        df_master = build_or_load_model_c_dataset(
            data_dir=DEFAULT_RAW_DIR,
            cache_path=args.c_master_dataset,
            refresh=args.refresh_data,
        )
        df_year = df_master.loc[df_master["year"] == year].reset_index(drop=True)
        if df_year.empty:
            raise ValueError(f"No Model C lap-by-lap data found for year {year}.")

        session_key = select_race(df_year, args.race)
        df_train, race_laps_df = slice_training_before(df_master, session_key)
        bundle, cache_hit, cache_path = fit_or_load_model_c(
            df_train=df_train,
            cache_dir=args.c_cache_dir,
            use_cache=not args.no_cache,
            retrain=args.retrain,
        )
        predict_and_display_model_c(
            race_laps_df,
            bundle,
            args.lap,
            cache_hit=cache_hit,
            cache_path=cache_path if not args.no_cache else None,
        )
        return

    default_bundles = {"a": DEFAULT_BUNDLE_PATH, "a+": DEFAULT_PLUS_BUNDLE_PATH, "b": DEFAULT_B_BUNDLE_PATH}
    bundle_path = args.bundle or default_bundles[model_version]
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}.")

    bundle = joblib.load(bundle_path)
    if model_version == "b":
        if year <= config.TRAIN_LAST_YEAR:
            df_b_all = build_or_load_model_b_dataset(data_dir=DEFAULT_RAW_DIR, cache_path=args.b_train_dataset)
            df_year = df_b_all.loc[df_b_all["year"] == year].reset_index(drop=True)
        else:
            df_year = build_or_load_model_b_eval_dataset(target_year=year, data_dir=DEFAULT_RAW_DIR)
        if df_year.empty:
            raise ValueError(f"No Model B lap-by-lap data found for year {year}.")
        session_key = select_race(df_year, args.race)
        race_laps_df = df_year.loc[df_year["session_key"] == session_key].reset_index(drop=True)
        print(f"\nUsing Model B ({bundle_path})")
        predict_and_display_model_b(race_laps_df, bundle, args.lap)
        return

    if model_version == "a+":
        if year <= config.TRAIN_LAST_YEAR and args.plus_train_dataset.exists():
            df_all = pd.read_parquet(args.plus_train_dataset)
            df_year = df_all.loc[df_all["year"] == year].reset_index(drop=True)
        else:
            df_year = build_eval_year_dataset(DEFAULT_RAW_DIR, year)
    else:
        df_year = load_year_races(year, args.train_dataset, args.test_dataset)

    session_key = select_race(df_year, args.race)
    race_df = df_year.loc[df_year["session_key"] == session_key].reset_index(drop=True)

    print(f"\nUsing Model {model_version.upper()} ({bundle_path})")
    predict_and_display(race_df, bundle, model_version)


if __name__ == "__main__":
    main()
