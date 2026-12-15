"""Seed-averaged backward feature elimination for Model A / Model A+ using Walk-Forward CV (2021-2024).

Objective (lower is better): mean relative change vs the full model across 4 core metrics,
    score = mean( -Δrho/rho_full, ΔMAE/MAE_full, ΔWinLL/WinLL_full, ΔPodLL/PodLL_full )
so score = -0.01 means "1% better on average". Each subset is scored as the mean over several seeds.

The 2025-2026 seasons are NOT used for any selection decision; they are only evaluated once at the
end to confirm the chosen subsets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR, compute_race_metrics
from src import config

CORE = ("rho", "mae", "win_ll", "pod_ll")
METRIC_KEYS = ("rho", "mae", "win_brier", "win_ll", "pod_brier", "pod_ll", "top1_acc", "pod_acc")

_DF: pd.DataFrame | None = None
_MODEL: str | None = None


# ----------------------------------------------------------------------------- data / runners
def _load_train(model: str) -> pd.DataFrame:
    if model == "a":
        from src.models.model_a.train import DEFAULT_DATASET_PATH, load_dataset

        df = load_dataset(DEFAULT_DATASET_PATH)
        sort_cols = [c for c in ("year", "round", "session_key", "final_position") if c in df.columns]
        return df.sort_values(sort_cols).reset_index(drop=True)
    from src.models.model_a_plus.features import build_or_load_train_dataset

    return build_or_load_train_dataset()


def _all_features(model: str) -> list[str]:
    if model == "a":
        from src.models.model_a.train import FEATURE_COLUMNS

        return list(FEATURE_COLUMNS)
    from src.models.model_a_plus.features import BASE_FEATURES

    return list(BASE_FEATURES)


def _run_wf(df: pd.DataFrame, model: str, feats: list[str], seed: int) -> dict[str, float]:
    if model == "a":
        from feature_validation.validate_model_a import run_model_a_walk_forward

        return run_model_a_walk_forward(df, feats, seed=seed)
    from feature_validation.validate_model_a_plus import run_model_a_plus_walk_forward

    return run_model_a_plus_walk_forward(df, feats, seed=seed)


def _init_worker(model: str) -> None:
    global _DF, _MODEL
    _MODEL = model
    _DF = _load_train(model)


def _worker(task: tuple[tuple[str, ...], int]) -> tuple[tuple[str, ...], int, dict[str, float]]:
    feats, seed = task
    assert _DF is not None and _MODEL is not None
    return feats, seed, _run_wf(_DF, _MODEL, list(feats), seed)


# ----------------------------------------------------------------------------- scoring
def _score(m: dict[str, float], ref: dict[str, float], include_top1: bool = False) -> float:
    terms = [
        -(m["rho"] - ref["rho"]) / ref["rho"],
        (m["mae"] - ref["mae"]) / ref["mae"],
        (m["win_ll"] - ref["win_ll"]) / ref["win_ll"],
        (m["pod_ll"] - ref["pod_ll"]) / ref["pod_ll"],
    ]
    if include_top1:
        terms.append(-(m["top1_acc"] - ref["top1_acc"]) / max(ref["top1_acc"], 1e-9))
    return float(np.mean(terms))


def _aggregate(
    per_seed: list[dict[str, float]],
    ref_per_seed: list[dict[str, float]],
    include_top1: bool = False,
) -> dict[str, float]:
    """Mean metrics over seeds + score mean/std, where each seed is scored against the same-seed full model."""
    out = {k: float(np.mean([m[k] for m in per_seed])) for k in METRIC_KEYS}
    scores = [_score(m, r, include_top1=include_top1) for m, r in zip(per_seed, ref_per_seed)]
    out["score"] = float(np.mean(scores))
    out["score_std"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    return out


# ----------------------------------------------------------------------------- elimination
def backward_eliminate(
    model: str,
    seeds: list[int],
    workers: int,
    min_features: int = 1,
    include_top1: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    full = _all_features(model)
    ctx = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(model,))

    def evaluate(subsets: list[tuple[str, ...]]) -> dict[tuple[str, ...], list[dict[str, float]]]:
        tasks = [(s, sd) for s in subsets for sd in seeds]
        res: dict[tuple[str, ...], dict[int, dict[str, float]]] = {s: {} for s in subsets}
        for feats, sd, m in pool.map(_worker, tasks):
            res[feats][sd] = m
        return {s: [res[s][sd] for sd in seeds] for s in subsets}

    name = "Model A" if model == "a" else "Model A+"
    score_desc = "rho+MAE+WinLL+PodLL+Top1" if include_top1 else "rho+MAE+WinLL+PodLL"
    print(f"\n##### Backward elimination: {name} ({len(full)} features, score={score_desc}, seeds={seeds}, workers={workers}) #####")

    full_key = tuple(full)
    ref_per_seed = evaluate([full_key])[full_key]
    full_agg = _aggregate(ref_per_seed, ref_per_seed, include_top1=include_top1)
    print(
        f"[step  0] FULL ({len(full)}): rho={full_agg['rho']:.4f} MAE={full_agg['mae']:.4f} "
        f"WinLL={full_agg['win_ll']:.4f} PodLL={full_agg['pod_ll']:.4f} W-Top1={full_agg['top1_acc']:.1%}"
    )

    path: list[dict[str, Any]] = [
        {"step": 0, "n_features": len(full), "removed": None, "features": list(full), **full_agg}
    ]
    current = list(full)
    step = 0
    while len(current) > min_features:
        step += 1
        ts = time.time()
        candidates = {f: tuple(c for c in current if c != f) for f in current}
        results = evaluate(list(candidates.values()))
        aggs = {f: _aggregate(results[sub], ref_per_seed, include_top1=include_top1) for f, sub in candidates.items()}
        best_f = min(aggs, key=lambda f: aggs[f]["score"])
        best = aggs[best_f]
        current = list(candidates[best_f])
        path.append({"step": step, "n_features": len(current), "removed": best_f, "features": list(current), **best})
        print(
            f"[step {step:>2}] -{best_f:<24} -> {len(current):>2} feats | score={best['score']*100:+.2f}% "
            f"(±{best['score_std']*100:.2f}) | rho={best['rho']:.4f} MAE={best['mae']:.4f} "
            f"WinLL={best['win_ll']:.4f} PodLL={best['pod_ll']:.4f} W={best['top1_acc']:.1%} | {time.time()-ts:.0f}s",
            flush=True,
        )

    pool.shutdown()

    df_path = pd.DataFrame(path)
    best_idx = int(df_path["score"].idxmin())
    # Parsimonious pick: smallest subset whose score is within 1 seed-std of the best (1-SE style rule)
    thresh = df_path.loc[best_idx, "score"] + df_path.loc[best_idx, "score_std"]
    pars_idx = int(df_path.loc[df_path["score"] <= thresh, "n_features"].idxmin())

    return {
        "model": model,
        "seeds": seeds,
        "path": df_path,
        "best_idx": best_idx,
        "parsimonious_idx": pars_idx,
        "elapsed": time.time() - t0,
    }


# ----------------------------------------------------------------------------- 2025-2026 confirmation
def _fit_predict_test_a(df_tr: pd.DataFrame, df_te: pd.DataFrame, feats: list[str], seed: int):
    from src.models.common import (
        compute_group_sizes,
        enforce_podium_win_coherence,
        normalize_race_probabilities,
        rank_scores_to_positions,
    )
    from src.models.model_a.train import CATEGORICAL_COLUMNS, build_calibrated_classifier, build_ranker

    df_tr = df_tr.copy()
    df_te = df_te.copy()
    for c in [c for c in CATEGORICAL_COLUMNS if c in feats]:
        df_tr[c] = df_tr[c].astype("string").astype("category")
        df_te[c] = pd.Categorical(df_te[c].astype("string"), dtype=df_tr[c].dtype)
    X_tr, X_te = df_tr[feats], df_te[feats]
    g_tr, g_te = df_tr["session_key"], df_te["session_key"]

    rk = build_ranker()
    rk.set_params(random_state=seed, n_jobs=1)
    rk.fit(X_tr, np.maximum(0, 21 - df_tr["final_position"].to_numpy()), group=compute_group_sizes(g_tr))
    pred_pos = rank_scores_to_positions(g_te, rk.predict(X_te))

    cv = list(GroupKFold(n_splits=3).split(X_tr, df_tr["is_winner"], groups=g_tr))
    probs = {}
    for tgt in ("is_winner", "is_podium"):
        clf = build_calibrated_classifier(cv)
        clf.set_params(estimator__random_state=seed, estimator__n_jobs=1)
        clf.fit(X_tr, df_tr[tgt].to_numpy())
        probs[tgt] = clf.predict_proba(X_te)[:, 1]
    p_win = normalize_race_probabilities(g_te, probs["is_winner"], 1.0)
    p_pod = enforce_podium_win_coherence(
        g_te, p_win, normalize_race_probabilities(g_te, probs["is_podium"], 3.0), 3.0
    )
    return pred_pos, p_win, p_pod


def _fit_predict_test_a_plus(df_tr: pd.DataFrame, df_te: pd.DataFrame, feats: list[str], seed: int):
    from feature_validation.validate_model_a_plus import fit_plus_subset, predict_plus_subset
    from src.models.common import align_categories
    from src.models.model_a_plus.features import CATEGORICAL_COLUMNS

    df_tr = df_tr.copy()
    cats = [c for c in CATEGORICAL_COLUMNS if c in feats]
    for c in cats:
        df_tr[c] = df_tr[c].astype("category")
    df_te = align_categories(df_te, {c: df_tr[c].dtype for c in cats})
    models = fit_plus_subset(df_tr, feats, seed=seed)
    return predict_plus_subset(df_te, feats, models)


def _load_test_sets(model: str) -> dict[str, pd.DataFrame]:
    sets: dict[str, pd.DataFrame] = {}
    for yr in config.EVAL_YEARS:
        if model == "a":
            from src.models.model_a.evaluate import fetch_season_dataset

            sets[str(yr)] = fetch_season_dataset(yr, config.DATASETS_DIR / f"model_a_test_{yr}.parquet")
        else:
            from src.models.model_a_plus.features import build_eval_year_dataset, DEFAULT_RAW_DIR

            sets[str(yr)] = build_eval_year_dataset(DEFAULT_RAW_DIR, yr)
    sets["2025-2026"] = pd.concat(list(sets.values()), ignore_index=True)
    return sets


def confirm_on_test(model: str, variants: dict[str, list[str]], seeds: list[int]) -> pd.DataFrame:
    df_tr = _load_train(model)
    tests = _load_test_sets(model)
    fp = _fit_predict_test_a if model == "a" else _fit_predict_test_a_plus
    rows = []
    for label, feats in variants.items():
        per_split: dict[str, list[dict[str, float]]] = {k: [] for k in tests}
        for sd in seeds:
            for split, df_te in tests.items():
                pos, pw, pp = fp(df_tr, df_te, feats, sd)
                per_split[split].append(compute_race_metrics(df_te, pos, pw, pp))
        for split, ms in per_split.items():
            rows.append(
                {
                    "variant": label,
                    "n_features": len(feats),
                    "split": split,
                    **{k: float(np.mean([m[k] for m in ms])) for k in METRIC_KEYS},
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["a", "a_plus"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--include-top1", action="store_true", help="Include Top-1 winner accuracy in the composite score.")
    args = ap.parse_args()

    res = backward_eliminate(args.model, args.seeds, args.workers, include_top1=args.include_top1)
    path: pd.DataFrame = res["path"]
    slug = "model_a" if args.model == "a" else "model_a_plus"
    suffix = "_top1" if args.include_top1 else ""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = path.copy()
    out_path["features"] = out_path["features"].map(lambda fs: "|".join(fs))
    out_path.to_csv(RESULTS_DIR / f"{slug}_backward_elimination{suffix}.csv", index=False)

    b, p = res["best_idx"], res["parsimonious_idx"]
    variants = {
        f"Full ({len(path.loc[0, 'features'])})": list(path.loc[0, "features"]),
        f"BE best-WF ({path.loc[b, 'n_features']})": list(path.loc[b, "features"]),
    }
    if p != b:
        variants[f"BE parsimonious ({path.loc[p, 'n_features']})"] = list(path.loc[p, "features"])

    print(f"\nBest WF subset (step {b}, {path.loc[b, 'n_features']} feats, score {path.loc[b, 'score']*100:+.2f}%):")
    print("  " + ", ".join(path.loc[b, "features"]))
    if p != b:
        print(f"Parsimonious subset (step {p}, {path.loc[p, 'n_features']} feats, score {path.loc[p, 'score']*100:+.2f}%):")
        print("  " + ", ".join(path.loc[p, "features"]))

    print("\nConfirming once on held-out 2025-2026 (seed-averaged)...")
    test_df = confirm_on_test(args.model, variants, args.seeds)
    test_df.to_csv(RESULTS_DIR / f"{slug}_backward_elimination{suffix}_test.csv", index=False)
    for split in test_df["split"].unique():
        sub = test_df[test_df["split"] == split]
        print(f"\n--- Test {split} ---")
        for _, r in sub.iterrows():
            print(
                f"  {r['variant']:<26} rho={r['rho']:.4f} MAE={r['mae']:.4f} WinLL={r['win_ll']:.4f} "
                f"PodLL={r['pod_ll']:.4f} W-Top1={r['top1_acc']:.1%} Pod-3={r['pod_acc']:.1%}"
            )

    meta = {
        "model": slug,
        "include_top1": args.include_top1,
        "seeds": args.seeds,
        "best_step": b,
        "best_features": list(path.loc[b, "features"]),
        "parsimonious_step": p,
        "parsimonious_features": list(path.loc[p, "features"]),
        "elapsed_seconds": round(res["elapsed"], 1),
    }
    (RESULTS_DIR / f"{slug}_backward_elimination{suffix}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone in {res['elapsed']:.0f}s. Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
