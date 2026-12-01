"""Model A+ (Enhanced Pre-Race Predictor): Cleaned Data, Hybrid Ranking, Per-Race Calibration & Walk-Forward CV."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any
import unicodedata

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold

from f1archive import F1ArchiveClient

DEFAULT_RAW_DIR = Path("data/cleaned-training-data")
DEFAULT_TRAIN_CACHE_PATH = Path("data/datasets/model_a_plus_train_2018_2024.parquet")
DEFAULT_BUNDLE_PATH = Path("models/model_a_plus_bundle.joblib")
RANDOM_STATE = 42
DEFAULT_DECAY = 0.35
DEFAULT_BLEND_ALPHA = 0.10
DEFAULT_L1_WEIGHT = 0.65


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_build_mod = _load_module("build_model_a", Path(__file__).parent / "01_build_model_a_dataset.py")
_train_mod = _load_module("train_model_a", Path(__file__).parent / "02_train_and_eval_model_a.py")

# Canonical uppercase full-name normalization to prevent mid-season driver splits (e.g., Antonelli 2025)
DRIVER_NAME_ALIASES: dict[str, str] = {
    "ANDREA KIMI ANTONELLI": "KIMI ANTONELLI",
    "ALEX ALBON": "ALEXANDER ALBON",
    "CARLOS SAINZ JR": "CARLOS SAINZ",
    "CARLOS SAINZ JR.": "CARLOS SAINZ",
    "GUANYU ZHOU": "ZHOU GUANYU",
}

# Normalize cleaned constructor_id slugs and raw team names into one consistent lineage vocabulary
CONSTRUCTOR_SLUG_TO_CANONICAL: dict[str, str] = {
    "ALPINE": "ALPINE",
    "ASTON_MARTIN": "ASTON MARTIN",
    "FERRARI": "FERRARI",
    "HAAS": "HAAS F1 TEAM",
    "MCLAREN": "MCLAREN",
    "MERCEDES": "MERCEDES",
    "RB": "ALPHATAURI",
    "RED_BULL": "RED BULL RACING",
    "SAUBER": "ALFA ROMEO",
    "WILLIAMS": "WILLIAMS",
}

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


def _normalize_driver_name(series: pd.Series) -> pd.Series:
    """Strip diacritics, normalize whitespace/case, and unify known driver name aliases."""
    def _clean(val: Any) -> str:
        if pd.isna(val):
            return "UNKNOWN"
        text = str(val).strip()
        if not text:
            return "UNKNOWN"
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        text = " ".join(text.upper().split())
        return DRIVER_NAME_ALIASES.get(text, text)

    return series.map(_clean).astype("string")


def _normalize_constructor(series: pd.Series) -> pd.Series:
    """Unify cleaned constructor_id slugs and historical team names into canonical lineages."""
    cleaned = _build_mod.standardize_constructor_id(series)
    return cleaned.replace(CONSTRUCTOR_SLUG_TO_CANONICAL).astype("string")


def _extract_best_qual_ns(df: pd.DataFrame) -> pd.Series:
    """Compute best qualifying lap time in nanoseconds from q1_ns, q2_ns, q3_ns."""
    q_cols = [c for c in ("q1_ns", "q2_ns", "q3_ns") if c in df.columns]
    if not q_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    q_mat = df[q_cols].apply(pd.to_numeric, errors="coerce")
    q_mat = q_mat.where(q_mat > 0, np.nan)
    return q_mat.min(axis=1)


def _resolve_data_dir(raw_dir: Path) -> Path:
    """Prefer cleaned-training-data if available when caller passes raw-training-data."""
    cleaned_sibling = raw_dir.parent / "cleaned-training-data"
    if raw_dir.name in ("raw-training-data", "raw_training_data") and cleaned_sibling.exists():
        return cleaned_sibling
    return raw_dir


def _load_2018_2024_raw(raw_dir: Path) -> pd.DataFrame:
    """Load 2018-2024 race + qualifying results from local cleaned/raw parquet files."""
    data_dir = _resolve_data_dir(raw_dir)
    sessions = _build_mod.load_parquet_table(data_dir, "sessions")
    results = _build_mod.load_parquet_table(data_dir, "results")
    drivers = _build_mod.load_parquet_table(data_dir, "drivers")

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
        c for c in ("full_name", "name_acronym", "abbreviation", "team_name", "constructor_id") if c in race_drv.columns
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

    if "constructor_id" in merged.columns:
        con_src = merged["constructor_id"].fillna(merged.get("constructor_id_drv", pd.Series(pd.NA, index=merged.index)))
        con_src = con_src.fillna(merged["team_name"])
    else:
        con_src = merged["team_name"].fillna(merged["team_name_drv"]) if "team_name_drv" in merged.columns else merged["team_name"]

    grid_num = pd.to_numeric(merged["grid_position"], errors="coerce")
    grid_position = grid_num.where(grid_num > 0, np.nan).fillna(20).astype(int)
    final_position = _build_mod.fill_unranked_positions(merged)

    return pd.DataFrame(
        {
            "session_key": merged["session_key"].astype("string"),
            "year": merged["year"].astype(int),
            "round": merged["round"].astype(int),
            "driver_id": _normalize_driver_name(driver_name),
            "constructor_id": _normalize_constructor(con_src),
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
            "driver_id": _normalize_driver_name(driver_name),
            "constructor_id": _normalize_constructor(raw["team_name"]),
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

    # 1. Qualifying pace gap (%) & grid penalty delta with fallback when qualifying is missing
    pole_ns = df.groupby("session_key")["q_best_ns"].transform("min")
    df["qualifying_gap_pct"] = ((df["q_best_ns"] - pole_ns) / pole_ns) * 100.0
    raw_q_rank = df.groupby("session_key")["q_best_ns"].rank(method="min")
    df["qualifying_rank"] = raw_q_rank.fillna(df["grid_position"].astype(float))
    df["grid_penalty_delta"] = (df["grid_position"] - df["qualifying_rank"]).fillna(0.0)

    # DNF flag & grid gain for historical rolling rates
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

    # 4. Strictly lagged Circuit Overtaking Profile with Empirical Bayes shrinkage (k=2)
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
        lambda s: (s.shift(1).expanding(min_periods=1).sum() + 2.0 * 0.62)
        / (s.shift(1).expanding(min_periods=1).count() + 2.0)
    ).fillna(0.62)
    race_meta["circuit_dnf_rate"] = circ_grp["dnf_rate"].transform(
        lambda s: (s.shift(1).expanding(min_periods=1).sum() + 2.0 * 0.15)
        / (s.shift(1).expanding(min_periods=1).count() + 2.0)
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
        if all(col in df.columns for col in BASE_FEATURES):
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


def compute_time_weights(years: pd.Series, decay: float = DEFAULT_DECAY) -> np.ndarray:
    """Compute exponential recency weights emphasizing recent seasons."""
    max_y = int(years.max())
    return np.exp(-decay * (max_y - years.to_numpy(dtype=float)))


def _zscore_per_race(session_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Standardize scores within each race to zero mean and unit variance."""
    out = np.empty_like(scores, dtype=float)
    sk = session_keys.reset_index(drop=True)
    for _, idx in sk.groupby(sk, sort=False).groups.items():
        vals = scores[idx]
        sd = float(np.std(vals))
        out[idx] = (vals - float(np.mean(vals))) / sd if sd > 1e-9 else 0.0
    return out


def _softmax_per_race(session_keys: pd.Series, logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature-scaled softmax within each race so win probabilities sum strictly to 1.0."""
    out = np.empty_like(logits, dtype=float)
    sk = session_keys.reset_index(drop=True)
    for _, idx in sk.groupby(sk, sort=False).groups.items():
        z = logits[idx] / temperature
        z = z - np.max(z)
        exp_z = np.exp(z)
        out[idx] = exp_z / exp_z.sum()
    return out


def _platt_podium_per_race(session_keys: pd.Series, logits: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Apply Platt log-odds scaling and per-race capped normalization (sum=3.0) for podium probabilities."""
    raw = expit(slope * logits + intercept)
    return _train_mod.normalize_race_probabilities(session_keys, raw, target_sum=3.0)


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


def build_plus_position_regressor() -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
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


def build_plus_base_classifier() -> LGBMClassifier:
    return LGBMClassifier(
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


def fit_plus_models(
    df_train: pd.DataFrame,
    decay: float = DEFAULT_DECAY,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], LogisticRegression, LogisticRegression]:
    """Fit Model A+ hybrid ranker, bagged per-race calibrated win/podium classifiers, and Grid LogReg anchors."""
    X = df_train[BASE_FEATURES]
    groups = df_train["session_key"]
    group_sizes = _train_mod.compute_group_sizes(groups)
    weights = compute_time_weights(df_train["year"], decay=decay)

    y_pos = df_train["final_position"].to_numpy()
    y_rel = np.maximum(0, 21 - y_pos)
    y_win = df_train["is_winner"].to_numpy()
    y_pod = df_train["is_podium"].to_numpy()

    # 1. Hybrid ranker: L1 expected-position regressor (full-grid MAE/rho) + LambdaRank (top-end precision)
    l1_reg = build_plus_position_regressor()
    l1_reg.fit(X, y_pos, sample_weight=weights)

    lambdarank = build_plus_ranker()
    lambdarank.fit(X, y_rel, group=group_sizes, sample_weight=weights)

    ranker_bundle: dict[str, Any] = {
        "l1_regressor": l1_reg,
        "lambdarank": lambdarank,
        "l1_weight": DEFAULT_L1_WEIGHT,
    }

    # 2. Bagged 3-fold race-grouped classifiers + exact per-race OOF logit calibration
    inner_cv = list(GroupKFold(n_splits=3).split(X, y_win, groups=groups))
    oof_win_logits = np.zeros(len(df_train), dtype=float)
    oof_pod_logits = np.zeros(len(df_train), dtype=float)
    win_models: list[LGBMClassifier] = []
    pod_models: list[LGBMClassifier] = []

    for f_tr, f_va in inner_cv:
        mw = build_plus_base_classifier()
        mw.fit(X.iloc[f_tr], y_win[f_tr], sample_weight=weights[f_tr])
        oof_win_logits[f_va] = mw.predict(X.iloc[f_va], raw_score=True)
        win_models.append(mw)

        mp = build_plus_base_classifier()
        mp.fit(X.iloc[f_tr], y_pod[f_tr], sample_weight=weights[f_tr])
        oof_pod_logits[f_va] = mp.predict(X.iloc[f_va], raw_score=True)
        pod_models.append(mp)

    # Fit scalar softmax temperature T_win minimizing exact per-race win Log-Loss on OOF logits
    win_opt = minimize_scalar(
        lambda t: log_loss(y_win, np.clip(_softmax_per_race(groups, oof_win_logits, t), 1e-7, 1.0 - 1e-7)),
        bounds=(0.25, 3.0),
        method="bounded",
    )
    win_bundle: dict[str, Any] = {
        "models": win_models,
        "temperature": float(win_opt.x),
        "mode": "softmax",
    }

    # Fit (slope, intercept) minimizing exact per-race podium Log-Loss on OOF logits
    pod_opt = minimize(
        lambda ab: log_loss(
            y_pod,
            np.clip(_platt_podium_per_race(groups, oof_pod_logits, ab[0], ab[1]), 1e-7, 1.0 - 1e-7),
        ),
        x0=[1.0, 0.0],
        bounds=[(0.2, 3.0), (-3.0, 3.0)],
    )
    pod_bundle: dict[str, Any] = {
        "models": pod_models,
        "slope": float(pod_opt.x[0]),
        "intercept": float(pod_opt.x[1]),
        "mode": "platt_per_race",
    }

    win_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_win)
    pod_lr = LogisticRegression(random_state=RANDOM_STATE).fit(df_train[["grid_position"]], y_pod)
    return ranker_bundle, win_bundle, pod_bundle, win_lr, pod_lr


def predict_plus(
    df_test: pd.DataFrame,
    models: tuple[Any, Any, Any, LogisticRegression, LogisticRegression],
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict finishing positions and calibrated per-race win/podium probabilities."""
    ranker, win_clf, pod_clf, win_lr, pod_lr = models
    X = df_test[BASE_FEATURES]
    groups = df_test["session_key"]

    # 1. Ranking scores (supports both v2 hybrid dict and legacy single LGBMRanker)
    if isinstance(ranker, dict) and "l1_regressor" in ranker:
        w_l1 = float(ranker.get("l1_weight", DEFAULT_L1_WEIGHT))
        s_l1 = -ranker["l1_regressor"].predict(X)
        s_rk = ranker["lambdarank"].predict(X)
        rank_score = w_l1 * _zscore_per_race(groups, s_l1) + (1.0 - w_l1) * _zscore_per_race(groups, s_rk)
    else:
        rank_score = ranker.predict(X)
    pred_pos = _train_mod.rank_scores_to_positions(groups, rank_score)

    # 2. Win probabilities (per-race temperature-scaled softmax + light Grid LogReg anchor)
    if isinstance(win_clf, dict) and "models" in win_clf:
        win_logits = np.mean([m.predict(X, raw_score=True) for m in win_clf["models"]], axis=0)
        p_win_lgbm = _softmax_per_race(groups, win_logits, float(win_clf["temperature"]))
    else:
        p_win_lgbm = _train_mod.normalize_race_probabilities(groups, win_clf.predict_proba(X)[:, 1], target_sum=1.0)
    p_win_lr = _train_mod.normalize_race_probabilities(
        groups, win_lr.predict_proba(X[["grid_position"]])[:, 1], target_sum=1.0
    )
    p_win = _train_mod.normalize_race_probabilities(
        groups, (1.0 - blend_alpha) * p_win_lgbm + blend_alpha * p_win_lr, target_sum=1.0
    )

    # 3. Podium probabilities (per-race Platt log-odds scaling + light Grid LogReg anchor)
    if isinstance(pod_clf, dict) and "models" in pod_clf:
        pod_logits = np.mean([m.predict(X, raw_score=True) for m in pod_clf["models"]], axis=0)
        p_pod_lgbm = _platt_podium_per_race(groups, pod_logits, float(pod_clf["slope"]), float(pod_clf["intercept"]))
    else:
        p_pod_lgbm = _train_mod.normalize_race_probabilities(groups, pod_clf.predict_proba(X)[:, 1], target_sum=3.0)
    p_pod_lr = _train_mod.normalize_race_probabilities(
        groups, pod_lr.predict_proba(X[["grid_position"]])[:, 1], target_sum=3.0
    )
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


def run_walk_forward_cv(df_18_24: pd.DataFrame, start_val_year: int = 2021) -> None:
    """Run expanding-window temporal Walk-Forward CV across seasons (strictly past -> future)."""
    val_years = sorted(y for y in df_18_24["year"].unique() if y >= start_val_year)
    val_frames: list[pd.DataFrame] = []
    oof_pos_list, oof_win_list, oof_pod_list = [], [], []
    base_win_list, base_pod_list = [], []

    print(f"\n=== Temporal Walk-Forward CV ({val_years[0]}-{val_years[-1]}) ===")
    for val_year in val_years:
        df_tr = df_18_24.loc[df_18_24["year"] < val_year].reset_index(drop=True)
        df_va = df_18_24.loc[df_18_24["year"] == val_year].reset_index(drop=True)
        for col in CATEGORICAL_COLUMNS:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)

        models = fit_plus_models(df_tr)
        p_pos, p_win, p_pod = predict_plus(df_va, models)

        p_win_g = _train_mod.normalize_race_probabilities(
            df_va["session_key"], models[3].predict_proba(df_va[["grid_position"]])[:, 1], 1.0
        )
        p_pod_g = _train_mod.normalize_race_probabilities(
            df_va["session_key"], models[4].predict_proba(df_va[["grid_position"]])[:, 1], 3.0
        )

        report_metrics(f"  Walk-Forward {val_year} Model A+", df_va, p_pos, p_win, p_pod)
        val_frames.append(df_va)
        oof_pos_list.append(p_pos)
        oof_win_list.append(p_win)
        oof_pod_list.append(p_pod)
        base_win_list.append(p_win_g)
        base_pod_list.append(p_pod_g)

    df_all_val = pd.concat(val_frames, ignore_index=True)
    print("-" * 138)
    report_metrics(
        f"{val_years[0]}-{val_years[-1]} Baseline (Grid / LogReg)",
        df_all_val,
        df_all_val["grid_position"].to_numpy(),
        np.concatenate(base_win_list),
        np.concatenate(base_pod_list),
    )
    report_metrics(
        f"{val_years[0]}-{val_years[-1]} Model A+ (Walk-Forward)",
        df_all_val,
        np.concatenate(oof_pos_list),
        np.concatenate(oof_win_list),
        np.concatenate(oof_pod_list),
    )


def evaluate_out_of_sample(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    models: tuple[Any, Any, Any, LogisticRegression, LogisticRegression],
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
    parser.add_argument(
        "--eval-years",
        type=int,
        nargs="*",
        default=[],
        help="Optional out-of-sample years to evaluate in-memory (e.g. 2025 2026).",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    df_18_24 = build_or_load_train_dataset(args.raw_dir, args.cache, refresh=args.refresh)
    print(f"Loaded Model A+ 2018-2024 dataset: {len(df_18_24)} rows across {df_18_24['session_key'].nunique()} races")

    # 1. Expanding-window Temporal Walk-Forward CV (2021-2024)
    run_walk_forward_cv(df_18_24, start_val_year=2021)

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
            "blend_alpha": DEFAULT_BLEND_ALPHA,
        },
        args.bundle,
    )
    print(
        f"\nSaved Model A+ bundle (2018-2024) to: {args.bundle} "
        f"(T_win={final_models[1]['temperature']:.3f}, a_pod={final_models[2]['slope']:.3f}, b_pod={final_models[2]['intercept']:+.3f})"
    )

    # 3. Optional in-memory out-of-sample evaluation (never saved to training dataset)
    for yr in args.eval_years:
        df_test = build_eval_year_dataset(args.raw_dir, yr)
        evaluate_out_of_sample(df_18_24, df_test, final_models, target_year=yr)


if __name__ == "__main__":
    main()
