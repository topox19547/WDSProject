"""Evaluate the trained Model A bundle on out-of-sample 2025 Grand Prix races."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error

from f1archive import F1ArchiveClient

DEFAULT_TRAIN_PATH = Path("data/datasets/model_a_train_2018_2024.parquet")
DEFAULT_TEST_2025_PATH = Path("data/datasets/model_a_test_2025.parquet")
DEFAULT_BUNDLE_PATH = Path("models/model_a_bundle.joblib")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_build_mod = _load_module("build_model_a", Path(__file__).parent / "01_build_model_a_dataset.py")
_train_mod = _load_module("train_model_a", Path(__file__).parent / "02_train_and_eval_model_a.py")


def fetch_season_dataset(year: int, cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Fetch Sunday GP race results for a given year from F1Archive (or load cached parquet)."""
    if cache_path.exists() and not refresh:
        return pd.read_parquet(cache_path)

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

    constructor_id = _build_mod.standardize_constructor_id(raw["team_name"])
    circuit_key = raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN")

    grid_col = "grid" if "grid" in raw.columns else "grid_position"
    grid_num = pd.to_numeric(raw[grid_col], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)

    final_position = _build_mod.fill_unranked_positions(raw)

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


def align_categories(df: pd.DataFrame, categorical_dtypes: dict[str, pd.CategoricalDtype]) -> pd.DataFrame:
    """Cast categorical columns to the exact CategoricalDtype schema from training."""
    out = df.copy()
    for col, dtype in categorical_dtypes.items():
        out[col] = pd.Categorical(out[col].astype("string"), dtype=dtype)
    return out


def safe_mean_per_race_spearman(session_keys: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean per-race Spearman correlation, skipping races with constant inputs."""
    df_eval = pd.DataFrame(
        {"session_key": session_keys.to_numpy(), "y_true": y_true, "y_pred": y_pred}
    )
    corrs: list[float] = []
    for _, grp in df_eval.groupby("session_key", sort=False):
        if grp["y_pred"].nunique() <= 1 or grp["y_true"].nunique() <= 1:
            continue
        rho, _ = spearmanr(grp["y_pred"], grp["y_true"])
        if pd.notna(rho):
            corrs.append(float(rho))
    return float(np.mean(corrs))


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

    # Model A predictions
    ranker_scores = bundle["ranker"].predict(X_test)
    pred_pos_lgbm = _train_mod.rank_scores_to_positions(groups_test, ranker_scores)
    pred_pos_grid = df_test["grid_position"].to_numpy()

    win_prob_lgbm = _train_mod.normalize_race_probabilities(
        groups_test,
        bundle["win_classifier"].predict_proba(X_test)[:, 1],
        target_sum=1.0,
    )
    pod_prob_lgbm = _train_mod.normalize_race_probabilities(
        groups_test,
        bundle["podium_classifier"].predict_proba(X_test)[:, 1],
        target_sum=3.0,
    )

    # Grid-only LogisticRegression baseline trained on 2018-2024
    df_train = pd.read_parquet(train_path)
    win_lr = LogisticRegression(random_state=42).fit(df_train[["grid_position"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=42).fit(df_train[["grid_position"]], df_train["is_podium"])

    win_prob_lr = _train_mod.normalize_race_probabilities(
        groups_test, win_lr.predict_proba(X_test[["grid_position"]])[:, 1], target_sum=1.0
    )
    pod_prob_lr = _train_mod.normalize_race_probabilities(
        groups_test, pod_lr.predict_proba(X_test[["grid_position"]])[:, 1], target_sum=3.0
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
        f"{safe_mean_per_race_spearman(groups_test, y_pos, pred_pos_grid):>14.4f} "
        f"{mean_absolute_error(y_pos, pred_pos_grid):>14.4f}"
    )
    print(
        f"{'Model A (LGBMRanker)':<32} "
        f"{safe_mean_per_race_spearman(groups_test, y_pos, pred_pos_lgbm):>14.4f} "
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
    print(f"Winner Pick Accuracy : Model A = {int(lgbm_top1.sum())}/{n_races} ({lgbm_top1.sum()/n_races:.1%}) | Grid = {int(grid_top1.sum())}/{n_races} ({grid_top1.sum()/n_races:.1%})")
    print(f"Podium Overlap (3/race): Model A = {int(lgbm_podium_hits)}/{n_races * 3} ({lgbm_podium_hits/(n_races * 3):.1%}) | Grid = {int(grid_podium_hits)}/{n_races * 3} ({grid_podium_hits/(n_races * 3):.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Model A on an out-of-sample F1 season.")
    parser.add_argument("--year", type=int, default=2025, help="Season year to evaluate (e.g. 2025 or 2026).")
    parser.add_argument("--train-dataset", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-dataset", type=Path, default=None, help="Cache path for fetched season parquet.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--refresh", action="store_true", help="Re-fetch season data from F1Archive API.")
    args = parser.parse_args()

    test_path = args.test_dataset or Path(f"data/datasets/model_a_test_{args.year}.parquet")
    evaluate_on_year(args.year, args.train_dataset, test_path, args.bundle, refresh=args.refresh)


if __name__ == "__main__":
    main()
