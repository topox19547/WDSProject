"""Generate a consolidated Markdown summary report from Walk-Forward LOFO CSV results."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from feature_validation.utils import RESULTS_DIR


def _fmt_table(df: pd.DataFrame, include_h1: bool = False) -> list[str]:
    lines: list[str] = []
    if include_h1:
        lines.append(
            "| Removed Feature | Group | Spearman ρ (Δ) | Pos MAE (Δ) | Win LL (Δ) | Pod LL (Δ) | H1 Pit AUC (Δ) | H1 Laps MAE (Δ) | Verdict |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---|"
        )
    else:
        lines.append(
            "| Removed Feature | Group | Spearman ρ (Δ) | Pos MAE (Δ) | Win Brier (Δ) | Win LL (Δ) | Pod Brier (Δ) | Pod LL (Δ) | Top-1 W (Δ) | Verdict |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
        )

    for _, r in df.iterrows():
        feat = str(r["removed_feature"])
        grp = str(r.get("feature_group", ""))
        is_ref = feat == "NONE (FULL MODEL)"
        if is_ref:
            feat_md = f"**{feat}**"
            rho_s = f"**{r['rho']:.4f}**"
            mae_s = f"**{r['mae']:.4f}**"
            wb_s = f"**{r['win_brier']:.4f}**"
            wl_s = f"**{r['win_ll']:.4f}**"
            pb_s = f"**{r['pod_brier']:.4f}**"
            pl_s = f"**{r['pod_ll']:.4f}**"
            w1_s = f"**{r['top1_acc']:.1%}**"
            h1a_s = f"**{r['h1_will_pit_auc']:.4f}**" if include_h1 else ""
            h1m_s = f"**{r['h1_laps_until_mae']:.3f}**" if include_h1 else ""
        else:
            feat_md = f"`{feat}`"
            rho_s = f"{r['rho']:.4f} ({r['delta_rho']:+.4f})"
            mae_s = f"{r['mae']:.4f} ({r['delta_mae']:+.4f})"
            wb_s = f"{r['win_brier']:.4f} ({r['delta_win_brier']:+.4f})"
            wl_s = f"{r['win_ll']:.4f} ({r['delta_win_ll']:+.4f})"
            pb_s = f"{r['pod_brier']:.4f} ({r['delta_pod_brier']:+.4f})"
            pl_s = f"{r['pod_ll']:.4f} ({r['delta_pod_ll']:+.4f})"
            w1_s = f"{r['top1_acc']:.1%} ({r['delta_top1_acc']:+.1%})"
            h1a_s = f"{r['h1_will_pit_auc']:.4f} ({r['delta_h1_will_pit_auc']:+.4f})" if include_h1 else ""
            h1m_s = f"{r['h1_laps_until_mae']:.3f} ({r['delta_h1_laps_until_mae']:+.3f})" if include_h1 else ""

        if include_h1:
            lines.append(
                f"| {feat_md} | `{grp}` | {rho_s} | {mae_s} | {wl_s} | {pl_s} | {h1a_s} | {h1m_s} | {r['verdict']} |"
            )
        else:
            lines.append(
                f"| {feat_md} | `{grp}` | {rho_s} | {mae_s} | {wb_s} | {wl_s} | {pb_s} | {pl_s} | {w1_s} | {r['verdict']} |"
            )
    return lines


def _verdict_counts(df: pd.DataFrame) -> dict[str, int]:
    sub = df.loc[df["removed_feature"] != "NONE (FULL MODEL)"]
    return sub["verdict"].value_counts().to_dict()


def generate_summary_report(results_dir: Path = RESULTS_DIR) -> Path:
    """Build `summary_report.md` from all available LOFO result CSVs."""
    lines: list[str] = [
        "# Walk-Forward Feature Validation Report (Model A, Model A+, Model B)",
        "",
        "## Methodology",
        "- **Validation Scheme:** Expanding-Window Temporal Walk-Forward Cross-Validation (`2021`, `2022`, `2023`, `2024`; training strictly on seasons `< val_year`).",
        "- **Ablation Technique:** Leave-One-Feature-Out (LOFO). Each feature is removed one at a time, the model is retrained across all Walk-Forward folds, and pooled out-of-sample metrics are compared against the **Full (Final) Model**.",
        "- **Interpretation of Deltas (`without_feature - full_model`):**",
        "  - **Higher** `Pos MAE`, `Win LL`, `Pod LL`, `Brier` or **Lower** `Spearman ρ` when a feature is removed ⇒ the feature **helps** the model (**KEEP**).",
        "  - **Lower** `Pos MAE`, `Win LL`, `Pod LL`, `Brier` and **Higher** `Spearman ρ` when a feature is removed ⇒ removing the feature **improves** the model (**DROP CANDIDATE / REVIEW**).",
        "- **Scope:** Model A (4 features), Model A+ (22 features), and Model B (6 feature groups + 72 individual features). Model C is excluded as requested.",
        "",
    ]

    sections = [
        ("model_a", "Model A — Pre-Race Baseline (4 Features)", False),
        ("model_a_plus", "Model A+ — Engineered Pre-Race Model (22 Features)", False),
        ("model_b_groups", "Model B — Feature-Group Ablation (6 Groups)", True),
        ("model_b", "Model B — Individual Feature LOFO Validation (72 Features)", True),
    ]

    for slug, title, is_b in sections:
        csv_path = results_dir / f"{slug}_lofo.csv"
        meta_path = results_dir / f"{slug}_lofo_meta.json"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        counts = _verdict_counts(df)
        counts_str = ", ".join(f"{k}: **{v}**" for k, v in counts.items())

        lines.append(f"## {title}")
        if meta.get("notes"):
            lines.append(f"> Note: {meta['notes']}")
            lines.append("")
        lines.append(f"- **Verdict breakdown:** {counts_str}")
        if "elapsed_seconds" in meta:
            lines.append(f"- **Runtime:** {meta['elapsed_seconds']}s")
        lines.append("")
        lines.extend(_fmt_table(df, include_h1=is_b))
        lines.append("")

    report_path = results_dir / "summary_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated summary report: {report_path}")
    return report_path


if __name__ == "__main__":
    generate_summary_report()
