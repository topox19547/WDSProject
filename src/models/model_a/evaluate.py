"""Evaluate the trained Model A bundle on out-of-sample Grand Prix races."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.data.clean_training_data import DEFAULT_OUT_DIR, ensure_cleaned_data
from src.data.f1archive import F1ArchiveClient
from src.data.vocab import normalize_driver_name
from src.models.common import (
    align_categories,
    enforce_podium_win_coherence,
    fill_unranked_positions,
    filter_sunday_races,
    load_parquet_table,
    mean_per_race_spearman,
    merge_p1_with_ranker,
    normalize_race_probabilities,
    rank_scores_to_positions,
    standardize_constructor_id,
)

DEFAULT_TRAIN_PATH = config.DATASETS_DIR / f"model_a_train_{config.TRAIN_TAG}.parquet"
DEFAULT_TEST_2025_PATH = config.DATASETS_DIR / "model_a_test_2025.parquet"
DEFAULT_BUNDLE_PATH = config.MODELS_DIR / "model_a_bundle.joblib"


def _cleaned_tables_mtime(cleaned_dir: Path) -> float:
    """Return latest mtime among cleaned race tables, or 0.0 if missing."""
    mtimes = [
        (cleaned_dir / f"{tbl}.parquet").stat().st_mtime
        for tbl in ("sessions", "results", "drivers")
        if (cleaned_dir / f"{tbl}.parquet").is_file()
    ]
    return max(mtimes) if mtimes else 0.0


def _build_season_from_cleaned(year: int, cleaned_dir: Path = DEFAULT_OUT_DIR) -> pd.DataFrame | None:
    """Build Model A season dataset from cleaned-training-data when ``year`` is available."""
    ensure_cleaned_data(cleaned_dir)
    if not (cleaned_dir / "sessions.parquet").is_file():
        return None

    sessions = load_parquet_table(cleaned_dir, "sessions")
    races = filter_sunday_races(sessions, [year])
    if races.empty:
        return None

    results = load_parquet_table(cleaned_dir, "results")
    drivers = load_parquet_table(cleaned_dir, "drivers")
    race_keys = set(races["session_key"])

    race_res = results.loc[results["session_key"].isin(race_keys)].copy()
    if race_res.empty:
        return None
    race_drv = drivers.loc[drivers["session_key"].isin(race_keys)].copy()

    race_res["driver_number_key"] = race_res["driver_number"].astype("string").str.strip()
    race_drv["driver_number_key"] = race_drv["driver_number"].astype("string").str.strip()
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    drv_cols = ["session_key", "driver_number_key"] + [
        c for c in ("full_name", "name_acronym", "abbreviation", "team_name", "constructor_id") if c in race_drv.columns
    ]
    merged = race_res.merge(
        race_drv[drv_cols],
        on=["session_key", "driver_number_key"],
        how="left",
        suffixes=("", "_drv"),
    )
    meta_cols = [c for c in ("session_key", "year", "round", "circuit_key") if c in races.columns]
    merged = merged.merge(races[meta_cols].drop_duplicates("session_key"), on="session_key", how="left")

    driver_name = merged["full_name"] if "full_name" in merged.columns else pd.Series(pd.NA, index=merged.index)
    for col in ("abbreviation", "name_acronym", "driver_id"):
        if col in merged.columns:
            driver_name = driver_name.fillna(merged[col])
    driver_id = normalize_driver_name(driver_name)

    if "constructor_id" in merged.columns:
        con_src = merged["constructor_id"].fillna(merged.get("constructor_id_drv", pd.Series(pd.NA, index=merged.index)))
        if "team_name" in merged.columns:
            con_src = con_src.fillna(merged["team_name"])
    else:
        con_src = merged["team_name"]
    constructor_id = standardize_constructor_id(con_src)

    circuit_key = merged["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN")
    grid_col = "grid_position" if "grid_position" in merged.columns else "grid"
    grid_num = pd.to_numeric(merged[grid_col], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = fill_unranked_positions(merged)

    df_year = pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int),
            "round": merged["round"].astype(int) if "round" in merged.columns else 0,
            "driver_number": merged["driver_number_key"],
            "grid_position": grid_position,
            "driver_id": driver_id,
            "constructor_id": constructor_id,
            "circuit_key": circuit_key,
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": merged["status"].astype("string") if "status" in merged.columns else "",
        }
    )
    return df_year.sort_values(["round", "session_key", "final_position"]).reset_index(drop=True)


def fetch_season_dataset(year: int, cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Load Sunday GP race results for ``year`` from synced cleaned data (or F1Archive fallback).

    Automatically refreshes ``cache_path`` whenever ``cleaned-training-data`` is newer than the cache.
    """
    ensure_cleaned_data(DEFAULT_OUT_DIR)
    cleaned_mtime = _cleaned_tables_mtime(DEFAULT_OUT_DIR)

    if cache_path.exists() and not refresh:
        if cleaned_mtime == 0.0 or cache_path.stat().st_mtime >= cleaned_mtime:
            return pd.read_parquet(cache_path)

    df_cleaned = _build_season_from_cleaned(year, DEFAULT_OUT_DIR)
    if df_cleaned is not None and not df_cleaned.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df_cleaned.to_parquet(cache_path, index=False)
        return df_cleaned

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

        try:
            res = client.get_session_results(year, slug, "race")
        except Exception:
            continue
        if res.empty:
            continue

        res = res.copy()
        res["session_key"] = f"{year}-{slug}-race"
        res["year"] = year
        res["round"] = int(event.get("round", 0))
        res["circuit_key"] = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()
        rows.append(res)

    if not rows:
        raise ValueError(f"No completed race results found for {year}.")

    raw = pd.concat(rows, ignore_index=True)

    driver_name = raw["full_name"] if "full_name" in raw.columns else pd.Series(pd.NA, index=raw.index)
    if "name_acronym" in raw.columns:
        driver_name = driver_name.fillna(raw["name_acronym"])
    if "driver_id" in raw.columns:
        driver_name = driver_name.fillna(raw["driver_id"])
    driver_id = driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN")

    constructor_id = standardize_constructor_id(raw["team_name"])
    circuit_key = raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN")

    grid_col = "grid" if "grid" in raw.columns else "grid_position"
    grid_num = pd.to_numeric(raw[grid_col], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)

    final_position = fill_unranked_positions(raw)

    df_year = pd.DataFrame(
        {
            "session_key": raw["session_key"].astype("string"),
            "year": raw["year"].astype(int),
            "round": raw["round"].astype(int),
            "driver_number": raw["driver_number"].astype("string").str.strip(),
            "grid_position": grid_position,
            "driver_id": driver_id,
            "constructor_id": constructor_id,
            "circuit_key": circuit_key,
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": raw["status"].astype("string") if "status" in raw.columns else "",
        }
    )

    df_year = df_year.sort_values(["round", "session_key", "final_position"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_year.to_parquet(cache_path, index=False)
    return df_year


def evaluate_on_year(
    year: int,
    train_path: Path,
    test_path: Path,
    bundle_path: Path,
    refresh: bool = False,
) -> None:
    """Evaluate Model A bundle and baselines on all Grand Prix races for a given year."""
    bundle = joblib.load(bundle_path)
    df_test_raw = fetch_season_dataset(year, test_path, refresh=refresh)
    df_test = align_categories(df_test_raw, bundle["categorical_dtypes"])

    features = bundle["features"]
    X_test = df_test[features]
    groups_test = df_test["session_key"]
    y_pos = df_test["final_position"].to_numpy()
    y_win = df_test["is_winner"].to_numpy()
    y_pod = df_test["is_podium"].to_numpy()

    # Check unseen categories
    unseen_summary = {
        col: int(df_test[col].isna().sum())
        for col in bundle["categorical_dtypes"]
    }

    # Model A predictions (P1 from calibrated P(Win), P2..N from ranker)
    ranker_scores = bundle["ranker"].predict(X_test)
    pred_pos_grid = df_test["grid_position"].to_numpy()

    win_prob_lgbm = normalize_race_probabilities(
        groups_test,
        bundle["win_classifier"].predict_proba(X_test)[:, 1],
        target_sum=1.0,
    )
    pred_pos_lgbm = merge_p1_with_ranker(
        groups_test,
        rank_scores_to_positions(groups_test, ranker_scores),
        win_prob_lgbm,
    )
    pod_prob_lgbm = enforce_podium_win_coherence(
        groups_test,
        win_prob_lgbm,
        normalize_race_probabilities(
            groups_test,
            bundle["podium_classifier"].predict_proba(X_test)[:, 1],
            target_sum=3.0,
        ),
        target_sum=3.0,
    )

    # Grid-only LogisticRegression baseline trained on 2018-2024
    df_train = pd.read_parquet(train_path)
    win_lr = LogisticRegression(random_state=42).fit(df_train[["grid_position"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=42).fit(df_train[["grid_position"]], df_train["is_podium"])

    win_prob_lr = normalize_race_probabilities(
        groups_test, win_lr.predict_proba(X_test[["grid_position"]])[:, 1], target_sum=1.0
    )
    pod_prob_lr = enforce_podium_win_coherence(
        groups_test,
        win_prob_lr,
        normalize_race_probabilities(
            groups_test, pod_lr.predict_proba(X_test[["grid_position"]])[:, 1], target_sum=3.0
        ),
        target_sum=3.0,
    )

    # Top-1 winner & Top-3 podium hit rates
    eval_df = pd.DataFrame(
        {
            "session_key": groups_test.to_numpy(),
            "pred_pos_lgbm": pred_pos_lgbm,
            "pred_pos_grid": pred_pos_grid,
            "final_position": y_pos,
        }
    )
    lgbm_top1 = (eval_df["pred_pos_lgbm"] == 1) & (eval_df["final_position"] == 1)
    grid_top1 = (eval_df["pred_pos_grid"] == 1) & (eval_df["final_position"] == 1)
    n_races = int(groups_test.nunique())

    lgbm_podium_hits = ((eval_df["pred_pos_lgbm"] <= 3) & (eval_df["final_position"] <= 3)).sum()
    grid_podium_hits = ((eval_df["pred_pos_grid"] <= 3) & (eval_df["final_position"] <= 3)).sum()

    print(f"Loaded {year} test set: {len(df_test)} rows across {n_races} Grand Prix races")
    print(f"Unseen {year} category rows (mapped to NaN): {unseen_summary}")

    print(f"\n=== Model A Out-of-Sample Evaluation on {year} Season ===")
    print("\n1) Finishing Order Ranking")
    print(f"{'Model':<32} {'Spearman rho':>14} {'Position MAE':>14}")
    print("-" * 62)
    print(
        f"{'Baseline 0 (grid_position)':<32} "
        f"{mean_per_race_spearman(groups_test, y_pos, pred_pos_grid):>14.4f} "
        f"{mean_absolute_error(y_pos, pred_pos_grid):>14.4f}"
    )
    print(
        f"{'Model A (LGBMRanker)':<32} "
        f"{mean_per_race_spearman(groups_test, y_pos, pred_pos_lgbm):>14.4f} "
        f"{mean_absolute_error(y_pos, pred_pos_lgbm):>14.4f}"
    )

    print("\n2) Win Probability (normalized sum=1.0 per race)")
    print(f"{'Model':<32} {'Brier Score':>14} {'Log-Loss':>14}")
    print("-" * 62)
    print(
        f"{'Baseline (Grid LogReg)':<32} "
        f"{brier_score_loss(y_win, win_prob_lr):>14.4f} "
        f"{log_loss(y_win, win_prob_lr):>14.4f}"
    )
    print(
        f"{'Model A (Calibrated LGBM)':<32} "
        f"{brier_score_loss(y_win, win_prob_lgbm):>14.4f} "
        f"{log_loss(y_win, win_prob_lgbm):>14.4f}"
    )

    print("\n3) Podium Probability (normalized sum=3.0 per race)")
    print(f"{'Model':<32} {'Brier Score':>14} {'Log-Loss':>14}")
    print("-" * 62)
    print(
        f"{'Baseline (Grid LogReg)':<32} "
        f"{brier_score_loss(y_pod, pod_prob_lr):>14.4f} "
        f"{log_loss(y_pod, pod_prob_lr):>14.4f}"
    )
    print(
        f"{'Model A (Calibrated LGBM)':<32} "
        f"{brier_score_loss(y_pod, pod_prob_lgbm):>14.4f} "
        f"{log_loss(y_pod, pod_prob_lgbm):>14.4f}"
    )

    print("\n4) Top-1 Winner & Top-3 Podium Hit Rates")
    print(
        f"Winner Pick Accuracy : Model A = {int(lgbm_top1.sum())}/{n_races} ({lgbm_top1.sum()/n_races:.1%}) "
        f"| Grid = {int(grid_top1.sum())}/{n_races} ({grid_top1.sum()/n_races:.1%})"
    )
    print(
        f"Podium Overlap (3/race): Model A = {int(lgbm_podium_hits)}/{n_races * 3} "
        f"({lgbm_podium_hits/(n_races * 3):.1%}) | Grid = {int(grid_podium_hits)}/{n_races * 3} "
        f"({grid_podium_hits/(n_races * 3):.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Model A on an out-of-sample F1 season.")
    parser.add_argument("--year", type=int, default=config.EVAL_YEARS[0], help="Season year to evaluate (e.g. 2025 or 2026).")
    parser.add_argument("--train-dataset", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-dataset", type=Path, default=None, help="Cache path for fetched season parquet.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--refresh", action="store_true", help="Re-fetch season data from F1Archive API.")
    args = parser.parse_args()

    test_path = args.test_dataset or config.DATASETS_DIR / f"model_a_test_{args.year}.parquet"
    evaluate_on_year(args.year, args.train_dataset, test_path, args.bundle, refresh=args.refresh)


if __name__ == "__main__":
    main()
