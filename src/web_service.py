"""Framework-agnostic data & inference service for the F1 Race Predictor web app.

Designed so both Streamlit (``app.py``) and a future FastAPI backend can reuse
the exact same race loading, caching discovery, and full-race prediction logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from src import config
from src.data.clean_training_data import DEFAULT_OUT_DIR, ensure_cleaned_data
from src.models.common import (
    align_categories,
    enforce_podium_win_coherence,
    normalize_race_probabilities,
    rank_scores_to_positions,
)
from src.models.model_a.build_dataset import build_model_a_dataset
from src.models.model_a.evaluate import DEFAULT_TEST_2025_PATH, fetch_season_dataset
from src.models.model_a.train import (
    DEFAULT_BUNDLE_PATH as MODEL_A_BUNDLE_PATH,
    DEFAULT_DATASET_PATH as MODEL_A_TRAIN_PATH,
    fit_and_save_bundle as fit_and_save_model_a_bundle,
    load_dataset as load_model_a_dataset,
)
from src.models.model_a_plus.features import (
    DEFAULT_TRAIN_CACHE_PATH as MODEL_A_PLUS_TRAIN_PATH,
    build_eval_year_dataset as build_model_a_plus_eval_year,
    build_or_load_train_dataset as build_or_load_model_a_plus_train,
)
from src.models.model_a_plus.model import (
    DEFAULT_BUNDLE_PATH as MODEL_A_PLUS_BUNDLE_PATH,
    fit_plus_models,
    predict_plus,
    save_plus_bundle,
)
from src.models.model_b.features import (
    DEFAULT_TRAIN_CACHE_PATH as MODEL_B_TRAIN_PATH,
    build_or_load_eval_year_dataset as build_or_load_model_b_eval_year,
    build_or_load_train_dataset as build_or_load_model_b_train,
)
from src.models.model_b.model import (
    DEFAULT_BUNDLE_PATH as MODEL_B_BUNDLE_PATH,
    fit_model_b,
    predict_model_b,
    save_model_b_bundle,
)
from src.models.model_c.features import (
    DEFAULT_MASTER_CACHE_PATH as MODEL_C_MASTER_PATH,
    build_or_load_master_dataset as build_or_load_model_c_master,
)
from src.models.model_c.model import (
    DEFAULT_CACHE_DIR as MODEL_C_CACHE_DIR,
    DEFAULT_DECAY_PER_SEASON,
    MODEL_C_SCHEMA_VERSION,
    _cutoff_cache_path,
    fit_or_load_model_c,
    predict_model_c,
    slice_training_before,
)

# --- Visual Metadata (F1 teams, tyres, track flags) -------------------------

CONSTRUCTOR_COLORS: dict[str, str] = {
    "RED BULL RACING": "#3671C6",
    "FERRARI": "#E8002D",
    "MERCEDES": "#27F4D2",
    "MCLAREN": "#FF8000",
    "ASTON MARTIN": "#229971",
    "ALPINE": "#0093CC",
    "WILLIAMS": "#64C4FF",
    "ALPHATAURI": "#6692FF",
    "ALFA ROMEO": "#52E252",
    "HAAS F1 TEAM": "#B6BABD",
    "CADILLAC": "#D4AF37",
}

COMPOUND_STYLES: dict[str, tuple[str, str, str]] = {
    # compound -> (short_code, bg_hex, fg_hex)
    "SOFT": ("S", "#E10600", "#FFFFFF"),
    "MEDIUM": ("M", "#FFD100", "#111111"),
    "HARD": ("H", "#F0F2F6", "#111111"),
    "INTERMEDIATE": ("I", "#39B54A", "#FFFFFF"),
    "WET": ("W", "#0067FF", "#FFFFFF"),
    "ULTRASOFT": ("US", "#B14BF4", "#FFFFFF"),
    "SUPERSOFT": ("SS", "#FF3B30", "#FFFFFF"),
    "HYPERSOFT": ("HS", "#FF85C0", "#111111"),
}

TRACK_STATUS_STYLES: dict[str, tuple[str, str, str]] = {
    # status -> (label, bg_hex, fg_hex)
    "GREEN": ("GREEN FLAG", "#198754", "#FFFFFF"),
    "YELLOW": ("YELLOW FLAG", "#D9A404", "#111111"),
    "VSC": ("VIRTUAL SAFETY CAR", "#F59E0B", "#111111"),
    "SC": ("SAFETY CAR", "#F97316", "#111111"),
    "RED": ("RED FLAG", "#DC2626", "#FFFFFF"),
}


def constructor_color(constructor_id: str) -> str:
    return CONSTRUCTOR_COLORS.get(str(constructor_id).upper().strip(), "#8B949E")


def compound_badge(compound: str) -> tuple[str, str, str]:
    key = str(compound).upper().strip()
    return COMPOUND_STYLES.get(key, (key[:1] or "?", "#4B5563", "#FFFFFF"))


def format_race_name(session_key: str) -> str:
    """Convert '2026-united-states-race' -> 'United States GP'."""
    parts = str(session_key).split("-")
    if len(parts) >= 3 and parts[0].isdigit() and parts[-1] == "race":
        slug = " ".join(parts[1:-1]).title()
        return f"{slug} GP"
    return str(session_key)


def format_driver_short(driver_id: str) -> str:
    """Shorten 'MAX VERSTAPPEN' -> 'M. Verstappen' while keeping full fallback."""
    parts = str(driver_id).strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0].upper()}. {' '.join(p.title() for p in parts[1:])}"
    return str(driver_id).title()


# --- Dataset & Model Loaders ------------------------------------------------

def load_model_c_master() -> pd.DataFrame:
    ensure_cleaned_data(DEFAULT_OUT_DIR)
    return build_or_load_model_c_master(
        data_dir=DEFAULT_OUT_DIR,
        cache_path=MODEL_C_MASTER_PATH,
        refresh=False,
    )


def load_model_b_year(year: int) -> pd.DataFrame:
    ensure_cleaned_data(DEFAULT_OUT_DIR)
    if year <= config.TRAIN_LAST_YEAR:
        df_all = build_or_load_model_b_train(
            data_dir=DEFAULT_OUT_DIR,
            cache_path=MODEL_B_TRAIN_PATH,
        )
        return df_all.loc[df_all["year"] == year].reset_index(drop=True)
    return build_or_load_model_b_eval_year(target_year=year, data_dir=DEFAULT_OUT_DIR)


def load_model_a_year(year: int, version: str) -> pd.DataFrame:
    """Load pre-race race table for Model A or Model A+."""
    ensure_cleaned_data(DEFAULT_OUT_DIR)
    if version == "a+":
        if year <= config.TRAIN_LAST_YEAR and MODEL_A_PLUS_TRAIN_PATH.exists():
            df_all = pd.read_parquet(MODEL_A_PLUS_TRAIN_PATH)
            return df_all.loc[df_all["year"] == year].reset_index(drop=True)
        return build_model_a_plus_eval_year(DEFAULT_OUT_DIR, year)

    if year <= config.TRAIN_LAST_YEAR and MODEL_A_TRAIN_PATH.exists():
        df_all = pd.read_parquet(MODEL_A_TRAIN_PATH)
        sub = df_all.loc[df_all["year"] == year].reset_index(drop=True)
        if not sub.empty:
            return sub

    cache_path = DEFAULT_TEST_2025_PATH if year == 2025 else config.DATASETS_DIR / f"model_a_test_{year}.parquet"
    return fetch_season_dataset(year, cache_path)


def load_static_bundle(model_version: str, auto_train: bool = True) -> dict[str, Any]:
    """Load a static model bundle (A, A+, or B), training and caching it automatically if missing."""
    path_map = {
        "a": MODEL_A_BUNDLE_PATH,
        "a+": MODEL_A_PLUS_BUNDLE_PATH,
        "b": MODEL_B_BUNDLE_PATH,
    }
    path = path_map[model_version]
    if path.is_file():
        return joblib.load(path)
    if not auto_train:
        raise FileNotFoundError(f"Model bundle not found: {path}")

    ensure_cleaned_data(DEFAULT_OUT_DIR)
    if model_version == "b":
        df_train = build_or_load_model_b_train(
            data_dir=DEFAULT_OUT_DIR,
            cache_path=MODEL_B_TRAIN_PATH,
        )
        bundle = fit_model_b(df_train)
        save_model_b_bundle(bundle, path)
        return bundle
    if model_version == "a+":
        df_train = build_or_load_model_a_plus_train(
            DEFAULT_OUT_DIR,
            MODEL_A_PLUS_TRAIN_PATH,
        )
        models = fit_plus_models(df_train)
        save_plus_bundle(df_train, models, path)
        return joblib.load(path)
    if model_version == "a":
        if not MODEL_A_TRAIN_PATH.is_file():
            build_model_a_dataset(DEFAULT_OUT_DIR, MODEL_A_TRAIN_PATH)
        df_train = load_model_a_dataset(MODEL_A_TRAIN_PATH)
        fit_and_save_model_a_bundle(df_train, path, metrics={})
        return joblib.load(path)
    raise ValueError(f"Unsupported model version: {model_version}")


def list_races_in_df(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return ordered race metadata dicts from a race or lap DataFrame."""
    cols = ["session_key", "year", "round"]
    if "circuit_key" in df.columns:
        cols.append("circuit_key")
    if "race_idx" in df.columns:
        cols.append("race_idx")
    meta = df[cols].drop_duplicates(subset=["session_key"]).copy()
    sort_cols = ["year", "round", "session_key"]
    meta = meta.sort_values(sort_cols).reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for _, row in meta.iterrows():
        sk = str(row["session_key"])
        rnd = int(row["round"]) if pd.notna(row["round"]) else 0
        records.append(
            {
                "session_key": sk,
                "year": int(row["year"]),
                "round": rnd,
                "circuit_key": str(row.get("circuit_key", "")),
                "display_name": f"R{rnd:02d} · {format_race_name(sk)}",
            }
        )
    return records


def find_cached_model_c_sessions(
    df_master: pd.DataFrame,
    cache_dir: Path = MODEL_C_CACHE_DIR,
) -> set[str]:
    """Fast (<5ms) lookup of target session_keys that already have a cached Model C bundle."""
    if not cache_dir.is_dir():
        return set()
    cache_files = [p.name for p in cache_dir.glob("model_c_*.joblib")]
    if not cache_files:
        return set()

    # Map each classified race to its preceding classified race (which defines the cache prefix)
    classified = df_master["is_classified_race"].astype(bool) & df_master["final_position"].notna()
    ordered_all = (
        df_master[["race_idx", "session_key"]]
        .drop_duplicates()
        .sort_values("race_idx")
        .reset_index(drop=True)
    )
    classified_idx = set(df_master.loc[classified, "race_idx"].unique().tolist())

    cached_targets: set[str] = set()
    last_classified_sk: str | None = None
    for _, row in ordered_all.iterrows():
        sk = str(row["session_key"])
        ridx = int(row["race_idx"])
        if last_classified_sk is not None:
            prefix = f"model_c_{last_classified_sk.replace('/', '_')}_"
            if any(fname.startswith(prefix) for fname in cache_files):
                cached_targets.add(sk)
        if ridx in classified_idx:
            last_classified_sk = sk
    return cached_targets


def check_model_c_cache_exact(
    df_master: pd.DataFrame,
    session_key: str,
    cache_dir: Path = MODEL_C_CACHE_DIR,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
) -> tuple[bool, Path]:
    """Exact signature check for whether a Model C bundle is cached on disk."""
    df_train, _ = slice_training_before(df_master, session_key)
    path = _cutoff_cache_path(df_train, cache_dir=cache_dir, decay_per_season=decay_per_season)
    if path.is_file():
        return True, path
    return False, path


def get_model_c_bundle(
    df_master: pd.DataFrame,
    session_key: str,
    cache_dir: Path = MODEL_C_CACHE_DIR,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
    save_to_disk: bool = True,
) -> tuple[dict[str, Any], bool, Path, pd.DataFrame]:
    """Load cached Model C bundle or fit strictly before ``session_key``."""
    df_train, race_laps_df = slice_training_before(df_master, session_key)
    bundle, cache_hit, cache_path = fit_or_load_model_c(
        df_train=df_train,
        cache_dir=cache_dir,
        decay_per_season=decay_per_season,
        use_cache=save_to_disk,
        retrain=False,
    )
    if bundle.get("metadata", {}).get("schema_version") != MODEL_C_SCHEMA_VERSION:
        bundle, cache_hit, cache_path = fit_or_load_model_c(
            df_train=df_train,
            cache_dir=cache_dir,
            decay_per_season=decay_per_season,
            use_cache=save_to_disk,
            retrain=True,
        )
    return bundle, cache_hit, cache_path, race_laps_df


# --- Full-Race Prediction & Timeline Assembly -------------------------------

@dataclass
class LiveRaceBundle:
    """All lap-by-lap predictions and timeline summaries for one race."""

    session_key: str
    model_version: str
    laps_df: pd.DataFrame          # Active driver-laps with live telemetry + predictions
    timeline_df: pd.DataFrame      # Per-lap race status, weather, and accuracy metrics
    driver_last_lap: pd.DataFrame  # Last seen row per driver (used to render retired cars)
    max_lap: int
    total_laps: int
    is_classified: bool
    metadata: dict[str, Any]


def predict_full_live_race(
    race_laps_df: pd.DataFrame,
    bundle: dict[str, Any],
    model_version: str,
) -> LiveRaceBundle:
    """Vectorized prediction across EVERY lap of a single race (~100-200ms)."""
    df = race_laps_df.sort_values(["lap_number", "lap_position"]).reset_index(drop=True).copy()
    session_key = str(df["session_key"].iloc[0])
    max_lap = int(df["lap_number"].max())
    total_laps = int(df["total_race_laps"].iloc[0]) if "total_race_laps" in df.columns else max_lap
    is_classified = (
        bool(df["is_classified_race"].iloc[0])
        if "is_classified_race" in df.columns
        else bool(df["final_position"].notna().any())
    )

    if model_version == "c":
        preds = predict_model_c(df, bundle)
    else:
        preds = predict_model_b(df, bundle)

    df["pred_pos"] = preds["pred_pos"].astype(int)
    df["pred_pos_cont"] = preds["pred_pos_continuous"].astype(float)
    df["win_prob"] = preds["p_win"].astype(float)
    df["pod_prob"] = preds["p_pod"].astype(float)
    df["p_more_pit"] = preds["pred_will_pit_again"].astype(float)
    df["p_pit3"] = preds["pred_pit_within_3_laps"].astype(float)
    df["est_pit_in"] = preds["pred_laps_until_next_pit"].astype(float)
    df["driver_id"] = df["driver_id"].astype(str)
    df["constructor_id"] = df["constructor_id"].astype(str)
    df["compound"] = df["compound"].astype(str)
    df["status"] = df["status"].astype(str) if "status" in df.columns else ""

    # Last seen lap per driver (for retired cars display at any lap t)
    driver_last_lap = (
        df.sort_values("lap_number")
        .groupby("driver_id", as_index=False, observed=True)
        .last()
    )

    # Build per-lap race timeline (track status, weather, accuracy vs live baseline)
    timeline_rows: list[dict[str, Any]] = []
    status_priority = {"RED": 5, "SC": 4, "VSC": 3, "YELLOW": 2, "GREEN": 1}
    for lap_num, grp in df.groupby("lap_number", sort=True):
        statuses = grp["track_status_clean"].astype(str).tolist() if "track_status_clean" in grp.columns else ["GREEN"]
        top_status = max(statuses, key=lambda s: status_priority.get(s, 0))
        rain = int(grp["rainfall"].max()) if "rainfall" in grp.columns and grp["rainfall"].notna().any() else 0
        track_temp = float(grp["track_temperature"].median()) if "track_temperature" in grp.columns and grp["track_temperature"].notna().any() else np.nan
        air_temp = float(grp["air_temperature"].median()) if "air_temperature" in grp.columns and grp["air_temperature"].notna().any() else np.nan
        pit_loss = (
            float(grp["effective_pit_loss_sec"].median())
            if "effective_pit_loss_sec" in grp.columns and grp["effective_pit_loss_sec"].notna().any()
            else np.nan
        )
        n_pits = int(grp["is_pit_in_lap"].sum()) if "is_pit_in_lap" in grp.columns else 0
        n_pit_out = int(grp["is_pit_out_lap"].sum()) if "is_pit_out_lap" in grp.columns else 0

        leader_row = grp.loc[grp["lap_position"].idxmin()]
        top_win_row = grp.loc[grp["win_prob"].idxmax()]

        rho_model = np.nan
        mae_model = np.nan
        rho_live = np.nan
        mae_live = np.nan
        pod_overlap = np.nan
        if is_classified and grp["final_position"].notna().all() and len(grp) >= 3:
            actual = grp["final_position"].to_numpy(dtype=float)
            pred = grp["pred_pos"].to_numpy(dtype=float)
            live = grp["lap_position"].to_numpy(dtype=float)
            rho_model = float(spearmanr(pred, actual).statistic)
            mae_model = float(mean_absolute_error(actual, pred))
            rho_live = float(spearmanr(live, actual).statistic)
            mae_live = float(mean_absolute_error(actual, live))
            pred_top3 = set(grp.nsmallest(3, "pred_pos")["driver_id"])
            act_top3 = set(grp.nsmallest(3, "final_position")["driver_id"])
            pod_overlap = len(pred_top3 & act_top3)

        timeline_rows.append(
            {
                "lap_number": int(lap_num),
                "track_status": top_status,
                "rainfall": rain,
                "track_temp": track_temp,
                "air_temp": air_temp,
                "pit_loss_sec": pit_loss,
                "n_active": int(len(grp)),
                "n_pits": n_pits,
                "n_pit_out": n_pit_out,
                "live_leader": str(leader_row["driver_id"]),
                "pred_winner": str(top_win_row["driver_id"]),
                "pred_winner_prob": float(top_win_row["win_prob"]),
                "rho_model": rho_model,
                "mae_model": mae_model,
                "rho_live": rho_live,
                "mae_live": mae_live,
                "pod_overlap": pod_overlap,
            }
        )

    timeline_df = pd.DataFrame(timeline_rows)

    return LiveRaceBundle(
        session_key=session_key,
        model_version=model_version,
        laps_df=df,
        timeline_df=timeline_df,
        driver_last_lap=driver_last_lap,
        max_lap=max_lap,
        total_laps=total_laps,
        is_classified=is_classified,
        metadata=dict(bundle.get("metadata", {})),
    )


def get_lap_snapshot(race_bundle: LiveRaceBundle, lap_num: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (active_df, retired_df) for a specific lap number."""
    lap_df = (
        race_bundle.laps_df.loc[race_bundle.laps_df["lap_number"] == lap_num]
        .sort_values("lap_position")
        .reset_index(drop=True)
    )
    active_drivers = set(lap_df["driver_id"])
    retired_df = (
        race_bundle.driver_last_lap.loc[~race_bundle.driver_last_lap["driver_id"].isin(active_drivers)]
        .sort_values("lap_number", ascending=False)
        .reset_index(drop=True)
    )
    return lap_df, retired_df


def build_driver_stints(race_bundle: LiveRaceBundle) -> pd.DataFrame:
    """Extract contiguous tyre stints for every driver in the race."""
    df = race_bundle.laps_df.sort_values(["driver_id", "lap_number"])
    rows: list[dict[str, Any]] = []
    for drv, grp in df.groupby("driver_id", sort=False, observed=True):
        stint_key = (
            (grp["stint_number"].ne(grp["stint_number"].shift()))
            | (grp["compound"].ne(grp["compound"].shift()))
        ).cumsum()
        team = str(grp["constructor_id"].iloc[0])
        final_pos = float(grp["final_position"].iloc[0]) if pd.notna(grp["final_position"].iloc[0]) else np.nan
        for idx, (_, sgrp) in enumerate(grp.groupby(stint_key, sort=True), start=1):
            start_lap = int(sgrp["lap_number"].min())
            end_lap = int(sgrp["lap_number"].max())
            rows.append(
                {
                    "driver_id": str(drv),
                    "constructor_id": team,
                    "final_position": final_pos,
                    "stint_idx": idx,
                    "compound": str(sgrp["compound"].iloc[0]),
                    "start_lap": start_lap,
                    "end_lap": end_lap,
                    "stint_laps": int(end_lap - start_lap + 1),
                    "ended_with_pit": bool((sgrp["is_pit_in_lap"] == 1).any()),
                }
            )
    return pd.DataFrame(rows)


def predict_pre_race(
    race_df: pd.DataFrame,
    bundle: dict[str, Any],
    model_version: str,
) -> pd.DataFrame:
    """Run Model A or Model A+ pre-race predictions for a single race."""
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

    out = pd.DataFrame(
        {
            "driver_id": race_df["driver_id"].astype(str).to_numpy(),
            "constructor_id": race_df["constructor_id"].astype(str).to_numpy(),
            "grid_position": race_df["grid_position"].astype(int).to_numpy(),
            "pred_pos": np.asarray(pred_pos, dtype=int),
            "win_prob": np.asarray(win_probs, dtype=float),
            "pod_prob": np.asarray(pod_probs, dtype=float),
            "final_position": race_df["final_position"].to_numpy(dtype=float)
            if "final_position" in race_df.columns
            else np.full(len(race_df), np.nan),
            "status": race_df["status"].astype(str).to_numpy() if "status" in race_df.columns else "",
        }
    )
    return out
