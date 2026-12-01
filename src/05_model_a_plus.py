"""Model A+ (Enhanced Pre-Race Predictor): Qualifying Pace, Rolling Form, Time-Decay, Regularization & Walk-Forward."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold

from f1archive import F1ArchiveClient

DEFAULT_RAW_DIR = Path("data/raw-training-data")
DEFAULT_TRAIN_CACHE_PATH = Path("data/datasets/model_a_plus_train_2018_2024.parquet")
DEFAULT_BUNDLE_PATH = Path("models/model_a_plus_bundle.joblib")
RANDOM_STATE = 42


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_build_mod = _load_module("build_model_a", Path(__file__).parent / "01_build_model_a_dataset.py")
_train_mod = _load_module("train_model_a", Path(__file__).parent / "02_train_and_eval_model_a.py")

BASE_FEATURES = [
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
CATEGORICAL_COLUMNS = ["driver_id", "constructor_id", "circuit_key"]


def _extract_best_qual_ns(df: pd.DataFrame) -> pd.Series:
    """Compute best qualifying lap time in nanoseconds from q1_ns, q2_ns, q3_ns."""
    q_cols = [c for c in ("q1_ns", "q2_ns", "q3_ns") if c in df.columns]
    if not q_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    q_mat = df[q_cols].apply(pd.to_numeric, errors="coerce")
    q_mat = q_mat.where(q_mat > 0, np.nan)
    return q_mat.min(axis=1)


def _load_2018_2024_raw(raw_dir: Path) -> pd.DataFrame:
    """Load 2018-2024 race + qualifying results from local raw parquet files."""
    sessions = _build_mod.load_parquet_table(raw_dir, "sessions")
    results = _build_mod.load_parquet_table(raw_dir, "results")
    drivers = _build_mod.load_parquet_table(raw_dir, "drivers")

    races = _build_mod.filter_sunday_races(sessions)
    race_keys = set(races["session_key"])

    # Match qualifying sessions by (year, round)
    qual_mask = sessions["session_kind"].astype("string").str.strip().str.lower() == "qualifying"
    quals = sessions.loc[qual_mask & sessions["year"].between(2018, 2024)].copy()
    qual_results = results.loc[results["session_key"].isin(set(quals["session_key"]))].copy()
    qual_results = qual_results.merge(
        quals[["session_key", "year", "round"]].drop_duplicates("session_key"),
        on="session_key",
        how="left",
    )
    qual_results["driver_number_key"] = qual_results["driver_number"].astype("string").str.strip()
    qual_results["q_best_ns"] = _extract_best_qual_ns(qual_results)
    qual_lookup = qual_results[["year", "round", "driver_number_key", "q_best_ns"]].drop_duplicates(
        ["year", "round", "driver_number_key"]
    )

    race_res = results.loc[results["session_key"].isin(race_keys)].copy()
    race_drv = drivers.loc[drivers["session_key"].isin(race_keys)].copy()
    race_res["driver_number_key"] = race_res["driver_number"].astype("string").str.strip()
    race_drv["driver_number_key"] = race_drv["driver_number"].astype("string").str.strip()
    race_drv = race_drv.drop_duplicates(["session_key", "driver_number_key"])

    drv_cols = ["session_key", "driver_number_key"] + [
        c for c in ("full_name", "name_acronym", "abbreviation", "team_name") if c in race_drv.columns
    ]
    merged = race_res.merge(race_drv[drv_cols], on=["session_key", "driver_number_key"], how="left", suffixes=("", "_drv"))
    merged = merged.merge(
        races[["session_key", "year", "round", "circuit_key"]].drop_duplicates("session_key"),
        on="session_key",
        how="left",
    )
    merged = merged.merge(qual_lookup, on=["year", "round", "driver_number_key"], how="left")

    driver_name = merged["full_name"].fillna(merged.get("abbreviation", pd.Series(pd.NA, index=merged.index)))
    if "driver_id" in merged.columns:
        driver_name = driver_name.fillna(merged["driver_id"])
    team_col = merged["team_name"].fillna(merged["team_name_drv"]) if "team_name_drv" in merged.columns else merged["team_name"]

    grid_num = pd.to_numeric(merged["grid_position"], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = _build_mod.fill_unranked_positions(merged)

    return pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int),
            "round": merged["round"].astype(int),
            "driver_id": driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "constructor_id": _build_mod.standardize_constructor_id(team_col),
            "circuit_key": merged["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "grid_position": grid_position,
            "q_best_ns": merged["q_best_ns"].astype(float),
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": merged["status"].astype("string"),
        }
    )


def _fetch_api_year(client: F1ArchiveClient, year: int) -> pd.DataFrame:
    """Fetch race + qualifying results for a single year from F1Archive API."""
    season = client.get_season(year)
    gp_events = [e for e in season.get("events", []) if not e.get("is_testing")]

    rows: list[pd.DataFrame] = []
    for event in gp_events:
        slug = event["slug"]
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

        # Fetch qualifying times if available
        q_lookup = pd.DataFrame(columns=["driver_number_key", "q_best_ns"])
        if "qualifying" in session_slugs:
            try:
                qual_res = client.get_session_results(year, slug, "qualifying")
                if not qual_res.empty:
                    qual_res = qual_res.copy()
                    qual_res["driver_number_key"] = qual_res["driver_number"].astype("string").str.strip()
                    qual_res["q_best_ns"] = _extract_best_qual_ns(qual_res)
                    q_lookup = qual_res[["driver_number_key", "q_best_ns"]].drop_duplicates("driver_number_key")
            except Exception:
                pass

        race_res = race_res.copy()
        race_res["driver_number_key"] = race_res["driver_number"].astype("string").str.strip()
        race_res = race_res.merge(q_lookup, on="driver_number_key", how="left")

        race_res["session_key"] = f"{year}-{slug}-race"
        race_res["year"] = year
        race_res["round"] = int(event.get("round", 0))
        race_res["circuit_key"] = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()
        rows.append(race_res)

    if not rows:
        return pd.DataFrame()

    raw = pd.concat(rows, ignore_index=True)
    driver_name = raw["full_name"] if "full_name" in raw.columns else pd.Series(pd.NA, index=raw.index)
    if "name_acronym" in raw.columns:
        driver_name = driver_name.fillna(raw["name_acronym"])
    if "driver_id" in raw.columns:
        driver_name = driver_name.fillna(raw["driver_id"])

    grid_col = "grid" if "grid" in raw.columns else "grid_position"
    grid_num = pd.to_numeric(raw[grid_col], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = _build_mod.fill_unranked_positions(raw)

    return pd.DataFrame(
        {
            "session_key": raw["session_key"].astype("string"),
            "year": raw["year"].astype(int),
            "round": raw["round"].astype(int),
            "driver_id": driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "constructor_id": _build_mod.standardize_constructor_id(raw["team_name"]),
            "circuit_key": raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "grid_position": grid_position,
            "q_best_ns": raw["q_best_ns"].astype(float),
            "final_position": final_position,
            "is_winner": (final_position == 1).astype(int),
            "is_podium": (final_position <= 3).astype(int),
            "status": raw["status"].astype("string") if "status" in raw.columns else "",
        }
    )


def engineer_pre_race_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-race qualifying pace, rolling form, and circuit features."""
    df = df.sort_values(["year", "round", "session_key", "final_position"]).reset_index(drop=True)

    # 1. Qualifying pace gap (%) & grid penalty delta (same weekend, pre-race)
    pole_ns = df.groupby("session_key")["q_best_ns"].transform("min")
    df["qualifying_gap_pct"] = ((df["q_best_ns"] - pole_ns) / pole_ns) * 100.0
    df["qualifying_rank"] = df.groupby("session_key")["q_best_ns"].rank(method="min")
    df["grid_penalty_delta"] = df["grid_position"] - df["qualifying_rank"]

    # DNF flag for historical rolling rates
    is_drv_dnf, is_car_dnf = _build_mod.classify_dnf_status(df["status"])
    df["is_dnf"] = ((is_drv_dnf == 1) | (is_car_dnf == 1)).astype(float)
    df["grid_gain"] = (df["grid_position"] - df["final_position"]).astype(float)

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

    # 3. Strictly lagged Constructor Rolling Form (aggregate per race first to avoid teammate leakage)
    con_race = (
        df.groupby(["year", "round", "session_key", "constructor_id"], as_index=False, sort=False)
        .agg(
            con_pos=("final_position", "mean"),
            con_q_gap=("qualifying_gap_pct", "mean"),
            con_pod=("is_podium", "mean"),
        )
        .sort_values(["year", "round", "session_key", "constructor_id"])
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

    # 4. Strictly lagged Circuit Overtaking Profile (Spearman(grid, finish) & DNF rate from prior visits)
    race_meta = (
        df.groupby(["year", "round", "session_key", "circuit_key"], as_index=False, sort=False)
        .agg(dnf_rate=("is_dnf", "mean"))
        .sort_values(["year", "round", "session_key"])
        .reset_index(drop=True)
    )
    corrs = {}
    for sk, grp in df.groupby("session_key", sort=False):
        if grp["grid_position"].nunique() <= 1 or grp["final_position"].nunique() <= 1:
            corrs[sk] = np.nan
        else:
            rho, _ = spearmanr(grp["grid_position"], grp["final_position"])
            corrs[sk] = float(rho) if pd.notna(rho) else np.nan
    race_meta["race_grid_corr"] = race_meta["session_key"].map(corrs)

    circ_grp = race_meta.groupby("circuit_key", sort=False)
    race_meta["circuit_grid_corr"] = circ_grp["race_grid_corr"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    ).fillna(0.62)
    race_meta["circuit_dnf_rate"] = circ_grp["dnf_rate"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    ).fillna(0.15)

    df = df.merge(
        race_meta[["session_key", "circuit_grid_corr", "circuit_dnf_rate"]],
        on="session_key",
        how="left",
    )

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    return df.drop(columns=["q_best_ns", "is_dnf", "grid_gain"])


def build_or_load_train_dataset(raw_dir: Path, cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Build or load the strictly 2018-2024 Model A+ training feature dataset."""
    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        for col in CATEGORICAL_COLUMNS:
            df[col] = df[col].astype("category")
        return df

    df_18_24 = _load_2018_2024_raw(raw_dir)
    featured_18_24 = engineer_pre_race_features(df_18_24)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    featured_18_24.to_parquet(cache_path, index=False)
    return featured_18_24


def build_eval_year_dataset(raw_dir: Path, target_year: int) -> pd.DataFrame:
    """Fetch target_year in-memory and compute lagged pre-race features using 2018-2024 history."""
    df_18_24 = _load_2018_2024_raw(raw_dir)
    client = F1ArchiveClient()
    df_target = _fetch_api_year(client, target_year)
    if df_target.empty:
        raise ValueError(f"No completed race results found for {target_year}.")

    combined = pd.concat([df_18_24, df_target], ignore_index=True)
    featured = engineer_pre_race_features(combined)
    return featured.loc[featured["year"] == target_year].reset_index(drop=True)


def compute_time_weights(years: pd.Series, decay: float = 0.35) -> np.ndarray:
    """Compute exponential recency weights emphasizing recent seasons."""
    max_y = int(years.max())
    return np.exp(-decay * (max_y - years.to_numpy(dtype=float)))


def build_plus_ranker() -> LGBMRanker:
    return LGBMRanker(
        objective="lambdarank",
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def build_plus_classifier(cv_splits: list[tuple[np.ndarray, np.ndarray]]) -> CalibratedClassifierCV:
    base_clf = LGBMClassifier(
        objective="binary",
        n_estimators=180,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=cv_splits)


def fit_plus_models(
    df_train: pd.DataFrame,
    decay: float = 0.35,
) -> tuple[LGBMRanker, CalibratedClassifierCV, CalibratedClassifierCV, LogisticRegression, LogisticRegression]:
    """Fit Model A+ ranker, calibrated win/podium classifiers, and Grid LogReg anchors."""
    X = df_train[BASE_FEATURES]
    groups = df_train["session_key"]
    group_sizes = _train_mod.compute_group_sizes(groups)
    weights = compute_time_weights(df_train["year"], decay=decay)

    y_rel = np.maximum(0, 21 - df_train["final_position"].to_numpy())
    y_win = df_train["is_winner"].to_numpy()
    y_pod = df_train["is_podium"].to_numpy()

    ranker = build_plus_ranker()
    ranker.fit(X, y_rel, group=group_sizes, sample_weight=weights)

    inner_cv = list(GroupKFold(n_splits=3).split(X, y_win, groups=groups))
    win_clf = build_plus_classifier(inner_cv)
    win_clf.fit(X, y_win, sample_weight=weights)

    pod_clf = build_plus_classifier(inner_cv)
    pod_clf.fit(X, y_pod, sample_weight=weights)

    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_win)
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_pod)
    return ranker, win_clf, pod_clf, win_lr, pod_lr


def predict_plus(
    df_test: pd.DataFrame,
    models: tuple[LGBMRanker, CalibratedClassifierCV, CalibratedClassifierCV, LogisticRegression, LogisticRegression],
    blend_alpha: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict finishing positions and blended calibrated win/podium probabilities."""
    ranker, win_clf, pod_clf, win_lr, pod_lr = models
    X = df_test[BASE_FEATURES]
    groups = df_test["session_key"]

    pred_pos = _train_mod.rank_scores_to_positions(groups, ranker.predict(X))

    p_win_lgbm = win_clf.predict_proba(X)[:, 1]
    p_win_lr = win_lr.predict_proba(X[["grid_position"]])[:, 1]
    p_win = _train_mod.normalize_race_probabilities(
        groups, (1.0 - blend_alpha) * p_win_lgbm + blend_alpha * p_win_lr, target_sum=1.0
    )

    p_pod_lgbm = pod_clf.predict_proba(X)[:, 1]
    p_pod_lr = pod_lr.predict_proba(X[["grid_position"]])[:, 1]
    p_pod = _train_mod.normalize_race_probabilities(
        groups, (1.0 - blend_alpha) * p_pod_lgbm + blend_alpha * p_pod_lr, target_sum=3.0
    )
    return pred_pos, p_win, p_pod


def report_metrics(label: str, df_eval: pd.DataFrame, pred_pos: np.ndarray, p_win: np.ndarray, p_pod: np.ndarray) -> None:
    """Print evaluation metrics for a given test DataFrame and predictions."""
    groups = df_eval["session_key"]
    y_pos = df_eval["final_position"].to_numpy()
    y_win = df_eval["is_winner"].to_numpy()
    y_pod = df_eval["is_podium"].to_numpy()
    n_races = int(groups.nunique())

    corrs = []
    for _, grp in pd.DataFrame({"sk": groups.to_numpy(), "p": pred_pos, "y": y_pos}).groupby("sk", sort=False):
        if grp["p"].nunique() > 1 and grp["y"].nunique() > 1:
            rho, _ = spearmanr(grp["p"], grp["y"])
            if pd.notna(rho):
                corrs.append(float(rho))

    top1 = int(((pred_pos == 1) & (y_pos == 1)).sum())
    pod_hits = int(((pred_pos <= 3) & (y_pos <= 3)).sum())

    print(
        f"{label:<36} | rho={np.mean(corrs):.4f} | MAE={mean_absolute_error(y_pos, pred_pos):.4f} | "
        f"Win Brier={brier_score_loss(y_win, p_win):.4f} LL={log_loss(y_win, p_win):.4f} | "
        f"Pod Brier={brier_score_loss(y_pod, p_pod):.4f} LL={log_loss(y_pod, p_pod):.4f} | "
        f"W={top1}/{n_races} ({top1/n_races:.1%}) Pod={pod_hits}/{n_races*3} ({pod_hits/(n_races*3):.1%})"
    )


def evaluate_out_of_sample(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    models: tuple[LGBMRanker, CalibratedClassifierCV, CalibratedClassifierCV, LogisticRegression, LogisticRegression],
    target_year: int,
) -> None:
    """Evaluate Model A+ (trained strictly on 2018-2024) on an out-of-sample season."""
    df_test = df_test.copy()
    for col in CATEGORICAL_COLUMNS:
        df_test[col] = pd.Categorical(df_test[col].astype("string"), dtype=df_train[col].dtype)

    grid_pos = df_test["grid_position"].to_numpy()
    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_winner"])
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], df_train["is_podium"])
    p_win_grid = _train_mod.normalize_race_probabilities(
        df_test["session_key"], win_lr.predict_proba(df_test[["grid_position"]])[:, 1], 1.0
    )
    p_pod_grid = _train_mod.normalize_race_probabilities(
        df_test["session_key"], pod_lr.predict_proba(df_test[["grid_position"]])[:, 1], 3.0
    )

    pred_pos, p_win, p_pod = predict_plus(df_test, models)

    print(f"\n=== {target_year} Out-of-Sample Comparison ({df_test['session_key'].nunique()} races) ===")
    report_metrics(f"{target_year} Baseline (Grid / LogReg)", df_test, grid_pos, p_win_grid, p_pod_grid)
    report_metrics(f"{target_year} Model A+ (2018-2024)", df_test, pred_pos, p_win, p_pod)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate Model A+ (strictly 2018-2024 dataset).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRAIN_CACHE_PATH)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--eval-years", type=int, nargs="*", default=[], help="Optional out-of-sample years to evaluate in-memory (e.g. 2025 2026).")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    df_18_24 = build_or_load_train_dataset(args.raw_dir, args.cache, refresh=args.refresh)
    print(f"Loaded Model A+ 2018-2024 dataset: {len(df_18_24)} rows across {df_18_24['session_key'].nunique()} races")

    # 1. 2018-2024 5-fold GroupKFold CV
    gkf = GroupKFold(n_splits=5)
    oof_pos = np.zeros(len(df_18_24), dtype=int)
    oof_win = np.zeros(len(df_18_24), dtype=float)
    oof_pod = np.zeros(len(df_18_24), dtype=float)

    for tr_idx, val_idx in gkf.split(df_18_24, df_18_24["final_position"], groups=df_18_24["session_key"]):
        models = fit_plus_models(df_18_24.iloc[tr_idx].reset_index(drop=True))
        p_pos, p_win, p_pod = predict_plus(df_18_24.iloc[val_idx].reset_index(drop=True), models)
        oof_pos[val_idx] = p_pos
        oof_win[val_idx] = p_win
        oof_pod[val_idx] = p_pod

    print("\n=== 2018-2024 5-Fold Race-Grouped CV ===")
    report_metrics("2018-2024 Model A+ (5-fold CV)", df_18_24, oof_pos, oof_win, oof_pod)

    # 2. Fit & save final Model A+ bundle trained strictly on 2018-2024
    final_models = fit_plus_models(df_18_24)
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ranker": final_models[0],
            "win_classifier": final_models[1],
            "podium_classifier": final_models[2],
            "win_logreg_anchor": final_models[3],
            "pod_logreg_anchor": final_models[4],
            "features": BASE_FEATURES,
            "categorical_dtypes": {c: df_18_24[c].dtype for c in CATEGORICAL_COLUMNS},
        },
        args.bundle,
    )
    print(f"\nSaved Model A+ bundle (2018-2024) to: {args.bundle}")

    # 3. Optional in-memory out-of-sample evaluation (never saved to training dataset)
    for yr in args.eval_years:
        df_test = build_eval_year_dataset(args.raw_dir, yr)
        evaluate_out_of_sample(df_18_24, df_test, final_models, target_year=yr)


if __name__ == "__main__":
    main()
