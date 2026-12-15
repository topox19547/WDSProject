"""Shared evaluation, comparison, and reporting utilities for Walk-Forward feature validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error

from src.models.common import mean_per_race_spearman

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def compute_race_metrics(
    df_eval: pd.DataFrame,
    pred_pos: np.ndarray,
    p_win: np.ndarray,
    p_pod: np.ndarray,
    group_col: str = "session_key",
) -> dict[str, float]:
    """Compute standard F1 ranking and probability calibration metrics."""
    groups = df_eval[group_col]
    y_pos = df_eval["final_position"].to_numpy()
    y_win = df_eval["is_winner"].to_numpy()
    y_pod = df_eval["is_podium"].to_numpy()
    n_groups = int(groups.nunique())

    rho = mean_per_race_spearman(groups, y_pos, pred_pos)
    mae = float(mean_absolute_error(y_pos, pred_pos))
    win_brier = float(brier_score_loss(y_win, p_win))
    win_ll = float(log_loss(y_win, np.clip(p_win, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
    pod_brier = float(brier_score_loss(y_pod, p_pod))
    pod_ll = float(log_loss(y_pod, np.clip(p_pod, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
    top1_acc = float(((pred_pos == 1) & (y_pos == 1)).sum()) / max(n_groups, 1)
    pod_acc = float(((pred_pos <= 3) & (y_pos <= 3)).sum()) / max(n_groups * 3, 1)

    return {
        "n_groups": n_groups,
        "rho": rho,
        "mae": mae,
        "win_brier": win_brier,
        "win_ll": win_ll,
        "pod_brier": pod_brier,
        "pod_ll": pod_ll,
        "top1_acc": top1_acc,
        "pod_acc": pod_acc,
    }


def classify_feature_verdict(
    delta_rho: float,
    delta_mae: float,
    delta_win_ll: float,
    delta_pod_ll: float,
) -> str:
    """Classify a feature based on Leave-One-Feature-Out (without_f - full_model) deltas.

    Removing a *useful* feature degrades performance:
      - delta_rho < 0 (Spearman drops)
      - delta_mae > 0 (MAE increases)
      - delta_win_ll > 0 (Win Log-Loss increases)
      - delta_pod_ll > 0 (Podium Log-Loss increases)
    """
    # Count how many of the 4 core metrics degraded vs improved (beyond small noise threshold)
    degraded = 0
    improved = 0
    if delta_rho < -0.0005:
        degraded += 1
    elif delta_rho > 0.0005:
        improved += 1

    if delta_mae > 0.005:
        degraded += 1
    elif delta_mae < -0.005:
        improved += 1

    if delta_win_ll > 0.0005:
        degraded += 1
    elif delta_win_ll < -0.0005:
        improved += 1

    if delta_pod_ll > 0.0005:
        degraded += 1
    elif delta_pod_ll < -0.0005:
        improved += 1

    if degraded >= 2 and improved == 0:
        return "KEEP (Beneficial)"
    if degraded > improved:
        return "KEEP (Mostly Beneficial)"
    if improved >= 2 and degraded == 0:
        return "DROP CANDIDATE (Harmful)"
    if improved > degraded:
        return "REVIEW (Slightly Harmful)"
    return "NEUTRAL"


def build_lofo_comparison_df(
    full_metrics: dict[str, float],
    ablation_results: list[dict[str, Any]],
    extra_metric_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Build a sorted DataFrame comparing each feature removal against the full model."""
    core_keys = ["rho", "mae", "win_brier", "win_ll", "pod_brier", "pod_ll", "top1_acc", "pod_acc"]
    all_keys = core_keys + (extra_metric_keys or [])

    rows: list[dict[str, Any]] = []
    # Row 0: Full model baseline
    base_row: dict[str, Any] = {"removed_feature": "NONE (FULL MODEL)", "feature_group": "FULL"}
    for k in all_keys:
        base_row[k] = full_metrics[k]
        base_row[f"delta_{k}"] = 0.0
    base_row["verdict"] = "REFERENCE"
    rows.append(base_row)

    for item in ablation_results:
        feat = item["removed_feature"]
        group = item.get("feature_group", "")
        m = item["metrics"]
        row: dict[str, Any] = {"removed_feature": feat, "feature_group": group}
        for k in all_keys:
            row[k] = m[k]
            row[f"delta_{k}"] = m[k] - full_metrics[k]
        row["verdict"] = classify_feature_verdict(
            row["delta_rho"], row["delta_mae"], row["delta_win_ll"], row["delta_pod_ll"]
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    # Keep reference row on top, sort remaining rows by combined degradation (most important features first)
    ref = df.iloc[:1]
    rest = df.iloc[1:].copy()
    # Positive importance score => removing the feature hurts the model
    rest["_importance_score"] = (
        (-rest["delta_rho"] * 10.0)
        + (rest["delta_mae"] * 2.0)
        + (rest["delta_win_ll"] * 50.0)
        + (rest["delta_pod_ll"] * 50.0)
    )
    rest = rest.sort_values("_importance_score", ascending=False).drop(columns=["_importance_score"])
    return pd.concat([ref, rest], ignore_index=True)


def save_results(
    model_slug: str,
    comparison_df: pd.DataFrame,
    metadata: dict[str, Any],
    results_dir: Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Persist LOFO comparison CSV and metadata JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{model_slug}_lofo.csv"
    json_path = results_dir / f"{model_slug}_lofo_meta.json"
    comparison_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return csv_path, json_path


def print_lofo_table(title: str, df: pd.DataFrame) -> None:
    """Print a compact, human-readable LOFO comparison table to stdout."""
    print(f"\n=== {title} ===")
    print(
        f"{'Removed Feature':<30} | {'rho (Δ)':>15} | {'MAE (Δ)':>15} | "
        f"{'WinLL (Δ)':>16} | {'PodLL (Δ)':>16} | {'Verdict'}"
    )
    print("-" * 124)
    for _, r in df.iterrows():
        feat = str(r["removed_feature"])
        if feat == "NONE (FULL MODEL)":
            print(
                f"{feat:<30} | {r['rho']:>7.4f} (  ref) | {r['mae']:>7.4f} (  ref) | "
                f"{r['win_ll']:>7.4f} (   ref) | {r['pod_ll']:>7.4f} (   ref) | {r['verdict']}"
            )
        else:
            print(
                f"{feat:<30} | {r['rho']:>7.4f} ({r['delta_rho']:>+6.4f}) | "
                f"{r['mae']:>7.4f} ({r['delta_mae']:>+6.4f}) | "
                f"{r['win_ll']:>7.4f} ({r['delta_win_ll']:>+7.4f}) | "
                f"{r['pod_ll']:>7.4f} ({r['delta_pod_ll']:>+7.4f}) | {r['verdict']}"
            )
