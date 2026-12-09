"""Shared data loading, normalization, ranking, probability, and metric utilities for F1 models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONSTRUCTOR_LINEAGE_MAP: dict[str, str] = {
    "TORO ROSSO": "ALPHATAURI",
    "SCUDERIA TORO ROSSO": "ALPHATAURI",
    "RB": "ALPHATAURI",
    "RACING BULLS": "ALPHATAURI",
    "RENAULT": "ALPINE",
    "FORCE INDIA": "ASTON MARTIN",
    "RACING POINT": "ASTON MARTIN",
    "SAUBER": "ALFA ROMEO",
    "ALFA ROMEO RACING": "ALFA ROMEO",
    "KICK SAUBER": "ALFA ROMEO",
    "AUDI": "ALFA ROMEO",
}

CAR_DNF_KEYWORDS = (
    "engine",
    "power unit",
    "power loss",
    "gearbox",
    "transmission",
    "brake",
    "hydraulic",
    "suspension",
    "puncture",
    "wheel",
    "overheating",
    "fuel",
    "oil",
    "water",
    "electrical",
    "electronics",
    "battery",
    "ers",
    "mgu",
    "turbo",
    "exhaust",
    "cooling",
    "radiator",
    "throttle",
    "steering",
    "driveshaft",
    "differential",
    "clutch",
    "mechanical",
    "technical",
    "vibrations",
    "undertray",
    "floor",
    "fire",
    "retired",
)

DRIVER_DNF_KEYWORDS = (
    "collision",
    "accident",
    "spun",
    "crash",
    "damage",
    "disqualified",
    "excluded",
    "withdrew",
    "did not start",
    "dns",
    "illness",
)


def load_parquet_table(raw_dir: Path, table_name: str) -> pd.DataFrame:
    """Load a consolidated `<table_name>.parquet` or recursively concatenate nested files."""
    direct_path = raw_dir / f"{table_name}.parquet"
    if direct_path.is_file():
        return pd.read_parquet(direct_path)

    nested_files = sorted(raw_dir.rglob(f"{table_name}.parquet"))
    if not nested_files:
        raise FileNotFoundError(f"No '{table_name}.parquet' found under {raw_dir}")

    frames = [pd.read_parquet(path) for path in nested_files]
    return pd.concat(frames, ignore_index=True)


def filter_sunday_races(sessions: pd.DataFrame) -> pd.DataFrame:
    """Keep only Sunday Grand Prix Race sessions from 2018-2024."""
    session_col = next(
        (c for c in ("session_type", "session_name", "session_kind", "session") if c in sessions.columns),
        None,
    )
    if session_col is None:
        raise KeyError("sessions table must contain one of: session_type, session_name, session_kind, session")

    is_race = sessions[session_col].astype("string").str.strip().str.lower() == "race"
    races = sessions.loc[is_race].copy()

    if "year" in races.columns:
        races["year"] = pd.to_numeric(races["year"], errors="coerce")
        races = races.loc[races["year"].between(2018, 2024)].copy()
        races["year"] = races["year"].astype(int)

    races = races.drop_duplicates(subset=["session_key"]).reset_index(drop=True)
    return races


def standardize_constructor_id(team_series: pd.Series) -> pd.Series:
    """Uppercase team names and apply 2018-2024 historical constructor lineage mapping."""
    cleaned = team_series.astype("string").str.strip().str.upper().fillna("UNKNOWN")
    return cleaned.replace(CONSTRUCTOR_LINEAGE_MAP)


def classify_dnf_status(status_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Derive diagnostic driver-DNF and car-DNF flags from results status strings."""
    s = status_series.astype("string").str.strip().str.lower().fillna("")
    is_finished = (s == "finished") | (s == "lapped") | s.str.match(r"^\+\d+\s+lap")

    is_driver_dnf = (~is_finished) & s.apply(lambda v: any(k in v for k in DRIVER_DNF_KEYWORDS))
    is_car_dnf = (~is_finished) & (~is_driver_dnf) & s.apply(lambda v: any(k in v for k in CAR_DNF_KEYWORDS))
    return is_driver_dnf.astype(int), is_car_dnf.astype(int)


def fill_unranked_positions(df: pd.DataFrame) -> pd.Series:
    """Assign back-of-pack integer positions to unranked entries without dropping DNFs."""
    pos = pd.to_numeric(df["position"], errors="coerce").copy()

    for _, idx in df.groupby("session_key", sort=False).groups.items():
        session_pos = pos.loc[idx]
        missing_mask = session_pos.isna()
        if not missing_mask.any():
            continue
        max_ranked = session_pos.dropna().max()
        next_pos = int(max_ranked) + 1 if pd.notna(max_ranked) else 1
        n_missing = int(missing_mask.sum())
        pos.loc[idx[missing_mask]] = np.arange(next_pos, next_pos + n_missing, dtype=float)

    return pos.astype(int)


def align_categories(df: pd.DataFrame, categorical_dtypes: dict[str, pd.CategoricalDtype]) -> pd.DataFrame:
    """Cast categorical columns to the exact CategoricalDtype schema from training."""
    out = df.copy()
    for col, dtype in categorical_dtypes.items():
        out[col] = pd.Categorical(out[col].astype("string"), dtype=dtype)
    return out


def compute_group_sizes(session_keys: pd.Series) -> np.ndarray:
    """Compute contiguous race group sizes in exact row order for LGBMRanker."""
    return session_keys.groupby(session_keys, sort=False).size().to_numpy()


def rank_scores_to_positions(session_keys: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Convert raw ranker scores into unique 1..N predicted positions within each race."""
    temp = pd.DataFrame({"session_key": session_keys.to_numpy(), "score": scores})
    positions = temp.groupby("session_key", sort=False)["score"].rank(ascending=False, method="first")
    return positions.astype(int).to_numpy()


def normalize_race_probabilities(
    session_keys: pd.Series,
    raw_probs: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Normalize probabilities per race to sum to target_sum while staying within [0, 1]."""
    probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-7, 1.0 - 1e-7)
    out = np.empty_like(probs)
    sk = session_keys.reset_index(drop=True)

    for _, idx in sk.groupby(sk, sort=False).groups.items():
        p = probs[idx].copy()
        goal = min(float(target_sum), float(len(p)))

        if goal <= 1.0 + 1e-9:
            total = p.sum()
            out[idx] = p / total if total > 0 else np.full(len(p), goal / len(p))
            continue

        # Iterative capped scaling so all probabilities remain <= 1.0 and sum to goal
        fixed = np.zeros(len(p), dtype=bool)
        for _ in range(len(p)):
            remaining_goal = goal - fixed.sum()
            free_sum = p[~fixed].sum()
            if free_sum <= 0:
                p[~fixed] = remaining_goal / (~fixed).sum()
                break
            p[~fixed] = p[~fixed] * (remaining_goal / free_sum)
            over = (~fixed) & (p > 1.0)
            if not over.any():
                break
            p[over] = 1.0
            fixed[over] = True

        out[idx] = np.clip(p, 0.0, 1.0)

    return out


def enforce_podium_win_coherence_contiguous(
    starts: np.ndarray,
    sizes: np.ndarray,
    p_win: np.ndarray,
    p_pod: np.ndarray,
    target_sum: float = 3.0,
) -> np.ndarray:
    """Fast vectorized P(Podium) >= P(Win) projection over already-contiguous groups.

    Guarantees for every row i in group g of size N:
      1) p_win[i] <= p_out[i] <= 1.0
      2) sum_{i in g} p_out[i] == min(target_sum, N)
    by scaling only the non-winning excess e_i = p_out[i] - p_win[i] in [0, 1 - p_win[i]].
    """
    low = np.clip(np.asarray(p_win, dtype=float), 0.0, 1.0)
    raw = np.clip(np.asarray(p_pod, dtype=float), 0.0, 1.0)
    cap = np.maximum(1.0 - low, 0.0)

    # Excess probability above p_win (strictly non-negative, bounded above by 1 - p_win)
    exc = np.maximum(raw - low, 1e-7 * cap)
    exc = np.minimum(exc, cap)

    goals = np.minimum(float(target_sum), sizes.astype(float))
    low_sums = np.add.reduceat(low, starts)
    exc_goals = np.maximum(goals - low_sums, 0.0)

    fixed = cap <= 1e-12
    exc = np.where(fixed, cap, exc)

    for _ in range(6):
        fixed_exc_sum = np.add.reduceat(np.where(fixed, exc, 0.0), starts)
        rem_goal = np.maximum(exc_goals - fixed_exc_sum, 0.0)
        free_exc = np.where(fixed, 0.0, exc)
        free_sum = np.add.reduceat(free_exc, starts)

        # Fallback to proportional headroom if all free excess collapsed to zero
        free_cap = np.where(fixed, 0.0, cap)
        free_cap_sum = np.add.reduceat(free_cap, starts)
        use_cap = free_sum <= 1e-12
        base_vals = np.where(np.repeat(use_cap, sizes), free_cap, free_exc)
        denom = np.where(use_cap, free_cap_sum, free_sum)
        scale = np.where(denom > 1e-12, rem_goal / np.maximum(denom, 1e-12), 0.0)
        scale_rep = np.repeat(scale, sizes)

        exc = np.where(fixed, exc, base_vals * scale_rep)
        over = (~fixed) & (exc > cap)
        if not over.any():
            break
        exc[over] = cap[over]
        fixed[over] = True

    return np.clip(low + np.minimum(exc, cap), low, 1.0)


def enforce_podium_win_coherence(
    group_keys: pd.Series,
    p_win: np.ndarray,
    p_pod: np.ndarray,
    target_sum: float = 3.0,
) -> np.ndarray:
    """Enforce P(Podium) >= P(Win) and per-group sum == min(target_sum, N) for arbitrary row order."""
    keys = group_keys.to_numpy()
    if len(keys) == 0:
        return np.asarray(p_pod, dtype=float)
    order = np.argsort(keys, kind="mergesort")
    k_ord = keys[order]
    changes = np.empty(len(k_ord), dtype=bool)
    changes[0] = True
    changes[1:] = k_ord[1:] != k_ord[:-1]
    starts = np.flatnonzero(changes)
    sizes = np.diff(np.append(starts, len(k_ord)))

    p_out_ord = enforce_podium_win_coherence_contiguous(
        starts,
        sizes,
        np.asarray(p_win, dtype=float)[order],
        np.asarray(p_pod, dtype=float)[order],
        target_sum=target_sum,
    )
    out = np.empty_like(p_out_ord)
    out[order] = p_out_ord
    return out


def mean_per_race_spearman(
    session_keys: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Compute mean per-race Spearman rank correlation, skipping races with constant inputs."""
    df_eval = pd.DataFrame(
        {
            "session_key": session_keys.to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    corrs: list[float] = []
    for _, grp in df_eval.groupby("session_key", sort=False):
        if grp["y_pred"].nunique() <= 1 or grp["y_true"].nunique() <= 1:
            continue
        rho, _ = spearmanr(grp["y_pred"], grp["y_true"])
        if pd.notna(rho):
            corrs.append(float(rho))
    return float(np.mean(corrs))
