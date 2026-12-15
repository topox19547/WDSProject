"""3-seed Walk-Forward CV (2021-2024) + Paired Race-Level Bootstrap for Model B candidate architectures."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR
from src import config
from src.models.common import enforce_podium_win_coherence
from src.models.model_b.features import (
    CATEGORICAL_COLUMNS,
    DEFAULT_DATA_DIR,
    DEFAULT_TRAIN_CACHE_PATH,
    DYNAMIC_FEATURES,
    HEAD1_FEATURES,
    HEAD1_META_COLUMNS,
    build_or_load_train_dataset,
)
from src.models.model_b.model import (
    DEFAULT_DECAY,
    DEFAULT_L1_WEIGHT,
    _contiguous_group_layout,
    _fit_platt_binary,
    _platt_podium_contiguous,
    _platt_podium_per_snapshot,
    _rank_scores_per_snapshot,
    _softmax_contiguous,
    _softmax_per_snapshot,
    _zscore_per_snapshot,
    compute_lap_sample_weights,
    make_snapshot_keys,
)

QUAL_GRID = ["grid_position", "qualifying_rank", "qualifying_gap_pct", "grid_penalty_delta"]
CON_PACE = ["con_roll3_pos", "con_roll8_q_gap_pct", "con_roll8_podium_rate", "circuit_dnf_rate"]

CANDIDATES: dict[str, list[str]] = {
    "Full (72)": list(HEAD1_FEATURES),
    "dynamic_only (50)": list(DYNAMIC_FEATURES),
    "dynamic+con_pace (54)": list(DYNAMIC_FEATURES) + CON_PACE,
    "dynamic+qual+con (58)": list(DYNAMIC_FEATURES) + QUAL_GRID + CON_PACE,
}

BUCKETS = [
    ("0-20%", 0.0, 0.20),
    ("20-40%", 0.20, 0.40),
    ("40-60%", 0.40, 0.60),
    ("60-80%", 0.60, 0.80),
    ("80-100%", 0.80, 1.01),
]


def _make_h1_clf(n_jobs: int, seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary", n_estimators=260, learning_rate=0.04, num_leaves=31, max_depth=6,
        min_child_samples=60, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5.0, reg_alpha=1.0, random_state=seed, n_jobs=n_jobs, verbose=-1,
    )


def _make_h1_reg(n_jobs: int, seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=31, max_depth=6,
        min_child_samples=60, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5.0, reg_alpha=1.0, random_state=seed, n_jobs=n_jobs, verbose=-1,
    )


def _make_h2_reg(n_jobs: int, seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1", n_estimators=320, learning_rate=0.035, num_leaves=31, max_depth=6,
        min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=8.0, reg_alpha=1.5, random_state=seed, n_jobs=n_jobs, verbose=-1,
    )


def _make_h2_ranker(n_jobs: int, seed: int) -> LGBMRanker:
    return LGBMRanker(
        objective="lambdarank", n_estimators=260, learning_rate=0.035, num_leaves=31, max_depth=6,
        min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=8.0, reg_alpha=1.5, random_state=seed, n_jobs=n_jobs, verbose=-1,
    )


def _make_h2_clf(n_jobs: int, seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary", n_estimators=240, learning_rate=0.035, num_leaves=31, max_depth=6,
        min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=8.0, reg_alpha=1.5, random_state=seed, n_jobs=n_jobs, verbose=-1,
    )


def _per_race_and_bucket_summary(df_all: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, dict[str, dict[str, float]]]:
    """Compute overall metrics, per-race metric table (for paired bootstrap), and race-progress bucket metrics."""
    snap_keys = make_snapshot_keys(df_all)
    y_pos = df_all["final_position"].to_numpy()
    p_pos = df_all["pred_pos"].to_numpy()
    y_win = df_all["is_winner"].to_numpy()
    p_win = np.clip(df_all["p_win"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_pod = df_all["is_podium"].to_numpy()
    p_pod = np.clip(df_all["p_pod"].to_numpy(), 1e-7, 1.0 - 1e-7)

    # Per-snapshot Spearman rho
    df_s = pd.DataFrame({
        "session_key": df_all["session_key"].astype(str).to_numpy(),
        "sk": snap_keys.to_numpy(),
        "prog": df_all["race_progress"].to_numpy(),
        "y": y_pos,
        "p": p_pos,
    })
    snap_rhos = []
    for (sess, sk), grp in df_s.groupby(["session_key", "sk"], sort=False):
        if grp["y"].nunique() > 1 and grp["p"].nunique() > 1:
            rho, _ = spearmanr(grp["p"], grp["y"])
            if pd.notna(rho):
                snap_rhos.append((sess, float(grp["prog"].iloc[0]), float(rho)))
    df_rho = pd.DataFrame(snap_rhos, columns=["session_key", "prog", "rho"])

    # Overall metrics
    n_snaps = int(snap_keys.nunique())
    y_fut = df_all["has_future_pit"].to_numpy()
    p_fut = np.clip(df_all["pred_will_pit_again"].to_numpy(), 1e-7, 1.0 - 1e-7)
    y_p3 = df_all["pit_within_3_laps"].to_numpy()
    p_p3 = np.clip(df_all["pred_pit_within_3_laps"].to_numpy(), 1e-7, 1.0 - 1e-7)
    unc = (y_fut == 1) & df_all["laps_until_next_pit"].notna().to_numpy()

    overall = {
        "rho": float(df_rho["rho"].mean()),
        "mae": float(mean_absolute_error(y_pos, p_pos)),
        "win_brier": float(brier_score_loss(y_win, p_win)),
        "win_ll": float(log_loss(y_win, p_win, labels=[0, 1])),
        "pod_brier": float(brier_score_loss(y_pod, p_pod)),
        "pod_ll": float(log_loss(y_pod, p_pod, labels=[0, 1])),
        "top1_acc": float(((p_pos == 1) & (y_pos == 1)).sum()) / max(n_snaps, 1),
        "pod_acc": float(((p_pos <= 3) & (y_pos <= 3)).sum()) / max(n_snaps * 3, 1),
        "h1_will_pit_auc": float(roc_auc_score(y_fut, p_fut)),
        "h1_pit3_auc": float(roc_auc_score(y_p3, p_p3)),
        "h1_laps_until_mae": float(
            mean_absolute_error(df_all.loc[unc, "laps_until_next_pit"], df_all.loc[unc, "pred_laps_until_next_pit"])
        ),
    }

    # Per-race summary for paired race-level bootstrap
    race_rho_map = df_rho.groupby("session_key")["rho"].mean().to_dict()
    race_rows = []
    for sk, grp in df_all.groupby("session_key", sort=True):
        sk_s = str(sk)
        g_y = grp["final_position"].to_numpy()
        g_p = grp["pred_pos"].to_numpy()
        g_yw = grp["is_winner"].to_numpy()
        g_pw = np.clip(grp["p_win"].to_numpy(), 1e-7, 1.0 - 1e-7)
        g_yp = grp["is_podium"].to_numpy()
        g_pp = np.clip(grp["p_pod"].to_numpy(), 1e-7, 1.0 - 1e-7)
        g_snaps = int(grp["lap_number"].nunique())
        g_unc = (grp["has_future_pit"].to_numpy() == 1) & grp["laps_until_next_pit"].notna().to_numpy()
        lu_mae = (
            float(mean_absolute_error(grp.loc[g_unc, "laps_until_next_pit"], grp.loc[g_unc, "pred_laps_until_next_pit"]))
            if g_unc.any()
            else float("nan")
        )
        race_rows.append({
            "session_key": sk_s,
            "n_rows": len(grp),
            "n_snaps": g_snaps,
            "rho": float(race_rho_map.get(sk_s, np.nan)),
            "mae": float(mean_absolute_error(g_y, g_p)),
            "win_ll": float(log_loss(g_yw, g_pw, labels=[0, 1])),
            "pod_ll": float(log_loss(g_yp, g_pp, labels=[0, 1])),
            "top1_acc": float(((g_p == 1) & (g_y == 1)).sum()) / max(g_snaps, 1),
            "pod_acc": float(((g_p <= 3) & (g_y <= 3)).sum()) / max(g_snaps * 3, 1),
            "h1_laps_until_mae": lu_mae,
        })
    df_race = pd.DataFrame(race_rows)

    # Bucket metrics
    bucket_out: dict[str, dict[str, float]] = {}
    for b_label, lo, hi in BUCKETS:
        sub = df_all[(df_all["race_progress"] >= lo) & (df_all["race_progress"] < hi)]
        sub_r = df_rho[(df_rho["prog"] >= lo) & (df_rho["prog"] < hi)]
        if sub.empty:
            continue
        b_snaps = int(make_snapshot_keys(sub).nunique())
        bp = sub["pred_pos"].to_numpy()
        by = sub["final_position"].to_numpy()
        bucket_out[b_label] = {
            "rho": float(sub_r["rho"].mean()),
            "mae": float(mean_absolute_error(by, bp)),
            "win_ll": float(log_loss(sub["is_winner"], np.clip(sub["p_win"], 1e-7, 1.0 - 1e-7), labels=[0, 1])),
            "pod_ll": float(log_loss(sub["is_podium"], np.clip(sub["p_pod"], 1e-7, 1.0 - 1e-7), labels=[0, 1])),
            "top1_acc": float(((bp == 1) & (by == 1)).sum()) / max(b_snaps, 1),
        }

    return overall, df_race, bucket_out


_WORKER_DF: pd.DataFrame | None = None


def _init_worker(cache_path: Path) -> None:
    global _WORKER_DF
    df = pd.read_parquet(cache_path)
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")
    _WORKER_DF = df


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_DF is not None
    t0 = time.time()
    name = task["name"]
    h1_feats = task["h1_features"]
    h2_feats = h1_feats + list(HEAD1_META_COLUMNS)
    seed = task["seed"]
    n_jobs = task["n_jobs"]
    start_val_year = task["start_val_year"]

    df = _WORKER_DF
    val_years = sorted(int(y) for y in df["year"].unique() if y >= start_val_year)
    cat_cols_used = [c for c in CATEGORICAL_COLUMNS if (c in h1_feats or c in h2_feats)]
    eval_frames = []

    for val_year in val_years:
        df_tr = (
            df.loc[df["year"] < val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )
        df_va = (
            df.loc[df["year"] == val_year]
            .sort_values(["year", "round", "session_key", "lap_number", "lap_position"])
            .reset_index(drop=True)
            .copy()
        )
        for col in cat_cols_used:
            df_tr[col] = df_tr[col].astype("category")
            df_va[col] = pd.Categorical(df_va[col].astype("string"), dtype=df_tr[col].dtype)

        weights = compute_lap_sample_weights(df_tr, decay=DEFAULT_DECAY)

        # Head 1
        X1_tr, X1_va = df_tr[h1_feats], df_va[h1_feats]
        race_groups = df_tr["session_key"]
        y_fut = df_tr["has_future_pit"].to_numpy(dtype=np.int32)
        y_p3 = df_tr["pit_within_3_laps"].to_numpy(dtype=np.int32)
        y_laps = df_tr["laps_until_next_pit"].to_numpy(dtype=float)
        laps_rem_tr = df_tr["laps_remaining"].to_numpy(dtype=float)
        laps_rem_va = df_va["laps_remaining"].to_numpy(dtype=float)

        inner_cv = list(GroupKFold(n_splits=3).split(X1_tr, y_fut, groups=race_groups))
        oof_fut_log = np.zeros(len(df_tr), dtype=float)
        oof_p3_log = np.zeros(len(df_tr), dtype=float)
        oof_laps = np.zeros(len(df_tr), dtype=float)
        va_fut_log = np.zeros(len(df_va), dtype=float)
        va_p3_log = np.zeros(len(df_va), dtype=float)
        va_laps = np.zeros(len(df_va), dtype=float)

        for f_tr, f_va in inner_cv:
            m_fut = _make_h1_clf(n_jobs, seed)
            m_fut.fit(X1_tr.iloc[f_tr], y_fut[f_tr], sample_weight=weights[f_tr])
            oof_fut_log[f_va] = m_fut.predict(X1_tr.iloc[f_va], raw_score=True)
            va_fut_log += m_fut.predict(X1_va, raw_score=True) / 3.0

            m_p3 = _make_h1_clf(n_jobs, seed)
            m_p3.fit(X1_tr.iloc[f_tr], y_p3[f_tr], sample_weight=weights[f_tr])
            oof_p3_log[f_va] = m_p3.predict(X1_tr.iloc[f_va], raw_score=True)
            va_p3_log += m_p3.predict(X1_va, raw_score=True) / 3.0

            unc_tr = f_tr[(y_fut[f_tr] == 1) & np.isfinite(y_laps[f_tr])]
            m_lu = _make_h1_reg(n_jobs, seed)
            m_lu.fit(X1_tr.iloc[unc_tr], y_laps[unc_tr], sample_weight=weights[unc_tr])
            oof_laps[f_va] = np.clip(m_lu.predict(X1_tr.iloc[f_va]), 0.5, np.maximum(laps_rem_tr[f_va], 1.0))
            va_laps += m_lu.predict(X1_va) / 3.0

        a_fut, b_fut = _fit_platt_binary(oof_fut_log, y_fut, sample_weight=weights)
        a_p3, b_p3 = _fit_platt_binary(oof_p3_log, y_p3, sample_weight=weights)
        oof_will_pit = expit(a_fut * oof_fut_log + b_fut)
        oof_pit3 = np.minimum(expit(a_p3 * oof_p3_log + b_p3), oof_will_pit)
        va_will_pit = expit(a_fut * va_fut_log + b_fut)
        va_pit3 = np.minimum(expit(a_p3 * va_p3_log + b_p3), va_will_pit)
        va_laps_clipped = np.clip(va_laps, 0.5, np.maximum(laps_rem_va, 1.0))

        df_h2_tr = df_tr.copy()
        df_h2_tr["pred_will_pit_again"] = oof_will_pit
        df_h2_tr["pred_pit_within_3_laps"] = oof_pit3
        df_h2_tr["pred_laps_until_next_pit"] = oof_laps

        df_h2_va = df_va.copy()
        df_h2_va["pred_will_pit_again"] = va_will_pit
        df_h2_va["pred_pit_within_3_laps"] = va_pit3
        df_h2_va["pred_laps_until_next_pit"] = va_laps_clipped

        # Head 2
        X2_tr, X2_va = df_h2_tr[h2_feats], df_h2_va[h2_feats]
        snap_keys_tr = make_snapshot_keys(df_h2_tr)
        snap_starts, snap_sizes = _contiguous_group_layout(snap_keys_tr)
        race_prog_tr = df_h2_tr["race_progress"].to_numpy(dtype=float)

        y_pos_tr = df_h2_tr["final_position"].to_numpy(dtype=float)
        live_pos_tr = df_h2_tr["lap_position"].to_numpy(dtype=float)
        y_rel_tr = np.maximum(0, 21 - y_pos_tr.astype(int))
        y_win_tr = df_h2_tr["is_winner"].to_numpy(dtype=np.int32)
        y_pod_tr = df_h2_tr["is_podium"].to_numpy(dtype=np.int32)

        l1_reg = _make_h2_reg(n_jobs, seed)
        l1_reg.fit(X2_tr, y_pos_tr - live_pos_tr, sample_weight=weights)

        lambdarank = _make_h2_ranker(n_jobs, seed)
        lambdarank.fit(X2_tr, y_rel_tr, group=snap_sizes, sample_weight=weights)

        inner_cv2 = list(GroupKFold(n_splits=3).split(X2_tr, y_win_tr, groups=race_groups))
        oof_win_log = np.zeros(len(df_h2_tr), dtype=float)
        oof_pod_log = np.zeros(len(df_h2_tr), dtype=float)
        va_win_log = np.zeros(len(df_h2_va), dtype=float)
        va_pod_log = np.zeros(len(df_h2_va), dtype=float)

        for f_tr, f_va in inner_cv2:
            mw = _make_h2_clf(n_jobs, seed)
            mw.fit(X2_tr.iloc[f_tr], y_win_tr[f_tr], sample_weight=weights[f_tr])
            oof_win_log[f_va] = mw.predict(X2_tr.iloc[f_va], raw_score=True)
            va_win_log += mw.predict(X2_va, raw_score=True) / 3.0

            mp = _make_h2_clf(n_jobs, seed)
            mp.fit(X2_tr.iloc[f_tr], y_pod_tr[f_tr], sample_weight=weights[f_tr])
            oof_pod_log[f_va] = mp.predict(X2_tr.iloc[f_va], raw_score=True)
            va_pod_log += mp.predict(X2_va, raw_score=True) / 3.0

        win_opt = minimize(
            lambda tk: log_loss(
                y_win_tr,
                np.clip(_softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog_tr, tk[0], tk[1]), 1e-7, 1.0 - 1e-7),
                sample_weight=weights,
            ),
            x0=[1.5, 0.4],
            bounds=[(0.30, 4.0), (-1.5, 2.5)],
        )
        t0_win, k_win = float(win_opt.x[0]), float(win_opt.x[1])
        oof_p_win = _softmax_contiguous(snap_starts, snap_sizes, oof_win_log, race_prog_tr, t0_win, k_win)

        pod_opt = minimize(
            lambda params: log_loss(
                y_pod_tr,
                np.clip(
                    _platt_podium_contiguous(
                        snap_starts, snap_sizes, oof_pod_log, race_prog_tr,
                        params[0], params[1], params[2], params[3], p_win=oof_p_win,
                    ),
                    1e-7, 1.0 - 1e-7,
                ),
                sample_weight=weights,
            ),
            x0=[0.8, 0.5, 0.8, 0.0],
            bounds=[(0.15, 3.5), (-1.5, 3.0), (-3.0, 3.0), (-3.0, 3.0)],
        )
        a0_pod, a1_pod, b0_pod, b1_pod = [float(v) for v in pod_opt.x]

        snap_keys_va = make_snapshot_keys(df_h2_va)
        race_prog_va = df_h2_va["race_progress"].to_numpy(dtype=float)
        live_pos_va = df_h2_va["lap_position"].to_numpy(dtype=float)

        pred_pos_cont = np.clip(live_pos_va + l1_reg.predict(X2_va), 1.0, 20.0)
        w_l1 = DEFAULT_L1_WEIGHT + (1.0 - DEFAULT_L1_WEIGHT) * (race_prog_va ** 2)
        rank_score = w_l1 * _zscore_per_snapshot(snap_keys_va, -pred_pos_cont) + (1.0 - w_l1) * _zscore_per_snapshot(
            snap_keys_va, lambdarank.predict(X2_va)
        )
        pred_pos = _rank_scores_per_snapshot(snap_keys_va, rank_score)

        p_win = _softmax_per_snapshot(snap_keys_va, va_win_log, t0_win, race_prog_va, k_win)
        p_pod = _platt_podium_per_snapshot(
            snap_keys_va, va_pod_log, a0_pod, b0_pod, race_prog_va, a1_pod, b1_pod, p_win=p_win
        )
        p_pod = enforce_podium_win_coherence(snap_keys_va, p_win, p_pod, target_sum=3.0)

        out = df_h2_va[
            [
                "session_key", "lap_number", "race_progress", "final_position",
                "is_winner", "is_podium", "has_future_pit", "pit_within_3_laps",
                "laps_until_next_pit", "pred_will_pit_again", "pred_pit_within_3_laps",
                "pred_laps_until_next_pit",
            ]
        ].copy()
        out["pred_pos"] = pred_pos
        out["p_win"] = p_win
        out["p_pod"] = p_pod
        eval_frames.append(out)

    df_all = pd.concat(eval_frames, ignore_index=True)
    overall, df_race, buckets = _per_race_and_bucket_summary(df_all)
    return {
        "name": name,
        "seed": seed,
        "overall": overall,
        "df_race": df_race,
        "buckets": buckets,
        "elapsed": round(time.time() - t0, 1),
    }


def paired_race_bootstrap(
    race_a: pd.DataFrame,
    race_b: pd.DataFrame,
    n_boot: int = 2000,
    rng_seed: int = 12345,
) -> dict[str, dict[str, float]]:
    """Compute paired race-level bootstrap 95% CI and p-value for (race_b - race_a)."""
    merged = race_a.merge(race_b, on="session_key", suffixes=("_a", "_b"))
    n_races = len(merged)
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n_races, size=(n_boot, n_races))

    out: dict[str, dict[str, float]] = {}
    # (metric, higher_is_better)
    specs = [
        ("rho", True),
        ("mae", False),
        ("win_ll", False),
        ("pod_ll", False),
        ("top1_acc", True),
        ("pod_acc", True),
        ("h1_laps_until_mae", False),
    ]
    for col, higher_better in specs:
        diff = (merged[f"{col}_b"] - merged[f"{col}_a"]).to_numpy(dtype=float)
        valid = np.isfinite(diff)
        diff = diff[valid]
        sub_idx = rng.integers(0, len(diff), size=(n_boot, len(diff))) if len(diff) < n_races else idx
        boot_means = diff[sub_idx].mean(axis=1)
        mean_d = float(np.mean(diff))
        lo, hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
        # One-sided p-value: probability that candidate B is NOT better than A
        p_worse = float(np.mean(boot_means <= 0.0)) if higher_better else float(np.mean(boot_means >= 0.0))
        out[col] = {"delta": mean_d, "ci_lo": lo, "ci_hi": hi, "p_worse": p_worse}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="3-seed Walk-Forward + paired race bootstrap for Model B.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    build_or_load_train_dataset(data_dir=DEFAULT_DATA_DIR, cache_path=DEFAULT_TRAIN_CACHE_PATH)

    tasks = [
        {
            "name": name,
            "h1_features": feats,
            "seed": sd,
            "n_jobs": args.threads_per_worker,
            "start_val_year": config.WALK_FORWARD_START_YEAR,
        }
        for name, feats in CANDIDATES.items()
        for sd in args.seeds
    ]
    print(f"[Model B Bootstrap] Running {len(tasks)} Walk-Forward jobs ({len(CANDIDATES)} archs x {len(args.seeds)} seeds) on {args.workers}x{args.threads_per_worker}t", flush=True)

    raw_results: dict[str, list[dict[str, Any]]] = {k: [] for k in CANDIDATES}
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(DEFAULT_TRAIN_CACHE_PATH,)
    ) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            raw_results[r["name"]].append(r)
            m = r["overall"]
            print(
                f"  [{idx:>2}/{len(tasks)}] {r['name']:<24} seed={r['seed']:<4} ({r['elapsed']:>5.1f}s) | "
                f"rho={m['rho']:.4f} MAE={m['mae']:.4f} WinLL={m['win_ll']:.4f} PodLL={m['pod_ll']:.4f} "
                f"W={m['top1_acc']:.1%} Pod={m['pod_acc']:.1%} H1_MAE={m['h1_laps_until_mae']:.3f}",
                flush=True,
            )

    # 1. Seed-averaged summary table
    print("\n=== Model B 3-Seed Walk-Forward Summary (2021-2024, mean ± seed-std) ===")
    summary_rows = []
    avg_race_tables: dict[str, pd.DataFrame] = {}
    avg_buckets: dict[str, dict[str, dict[str, float]]] = {}

    for name in CANDIDATES:
        runs = raw_results[name]
        row: dict[str, Any] = {"architecture": name, "n_features": len(CANDIDATES[name]) + len(HEAD1_META_COLUMNS)}
        for k in runs[0]["overall"]:
            vals = [r["overall"][k] for r in runs]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)
        print(
            f"  {name:<24} | rho={row['rho_mean']:.4f}±{row['rho_std']:.4f} | "
            f"MAE={row['mae_mean']:.4f}±{row['mae_std']:.4f} | "
            f"WinLL={row['win_ll_mean']:.4f}±{row['win_ll_std']:.4f} | "
            f"PodLL={row['pod_ll_mean']:.4f}±{row['pod_ll_std']:.4f} | "
            f"W={row['top1_acc_mean']:.1%} Pod={row['pod_acc_mean']:.1%} | "
            f"H1_AUC={row['h1_will_pit_auc_mean']:.4f} H1_MAE={row['h1_laps_until_mae_mean']:.3f}"
        )

        # Average per-race metrics across seeds
        race_concat = pd.concat([r["df_race"] for r in runs], ignore_index=True)
        avg_race_tables[name] = race_concat.groupby("session_key", as_index=False).mean(numeric_only=True)

        # Average bucket metrics across seeds
        avg_buckets[name] = {}
        for b_label, _, _ in BUCKETS:
            b_vals = [r["buckets"][b_label] for r in runs if b_label in r["buckets"]]
            avg_buckets[name][b_label] = {
                k: float(np.mean([bv[k] for bv in b_vals])) for k in b_vals[0]
            }

    # 2. Paired Race-Level Bootstrap (90 races, 2000 resamples)
    pairs = [
        ("Full (72)", "dynamic_only (50)"),
        ("Full (72)", "dynamic+con_pace (54)"),
        ("Full (72)", "dynamic+qual+con (58)"),
        ("dynamic_only (50)", "dynamic+con_pace (54)"),
        ("dynamic_only (50)", "dynamic+qual+con (58)"),
        ("dynamic+con_pace (54)", "dynamic+qual+con (58)"),
    ]
    boot_all: dict[str, Any] = {}
    print("\n=== Paired Race-Level Bootstrap (90 races, 2000 resamples; B - A, 95% CI, p_worse) ===")
    for a, b in pairs:
        res = paired_race_bootstrap(avg_race_tables[a], avg_race_tables[b])
        boot_all[f"{b} vs {a}"] = res
        print(f"\n  {b}  vs  {a}:")
        for col in ["rho", "mae", "win_ll", "pod_ll", "top1_acc", "pod_acc", "h1_laps_until_mae"]:
            r = res[col]
            sig = "***" if r["p_worse"] < 0.005 else "**" if r["p_worse"] < 0.025 else "*" if r["p_worse"] < 0.05 else ""
            print(
                f"    {col:<18}: {r['delta']:>+8.4f}  95% CI [{r['ci_lo']:>+8.4f}, {r['ci_hi']:>+8.4f}]  "
                f"p={r['p_worse']:.4f} {sig}"
            )

    # 3. Race-Progress Bucket Comparison
    print("\n=== Race-Progress Bucket Comparison (3-seed mean) ===")
    for b_label, _, _ in BUCKETS:
        print(f"\n  Bucket {b_label}:")
        for name in CANDIDATES:
            bm = avg_buckets[name][b_label]
            print(
                f"    {name:<24} | rho={bm['rho']:.4f} | MAE={bm['mae']:.4f} | "
                f"WinLL={bm['win_ll']:.4f} | PodLL={bm['pod_ll']:.4f} | W={bm['top1_acc']:.1%}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "model_b_bootstrap_summary.csv", index=False)
    (RESULTS_DIR / "model_b_bootstrap_pairs.json").write_text(
        json.dumps({"pairs": boot_all, "buckets": avg_buckets, "elapsed_seconds": round(time.time() - t0, 1)}, indent=2)
    )
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
