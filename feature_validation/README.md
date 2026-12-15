# Feature Validation (Walk-Forward LOFO Ablation)

This folder validates all features for **Model A**, **Model A+**, and **Model B** (ignoring Model C) using **Expanding-Window Temporal Walk-Forward Cross-Validation** (`2021`, `2022`, `2023`, `2024`; each validation season is trained strictly on prior seasons `< val_year`).

## Methodology

For each model:
1. Run the **Full (Final) Model** across all Walk-Forward folds (`2021–2024`) to establish the reference metrics.
2. Remove each feature **one at a time** (Leave-One-Feature-Out / LOFO), retrain the model across the exact same Walk-Forward folds, and compare pooled out-of-sample metrics against the full model:
   - **Ranking:** Mean per-race/snapshot Spearman $\rho$, Position MAE, Top-1 Winner Accuracy, Top-3 Podium Overlap
   - **Probabilities:** Win Brier Score & Log-Loss, Podium Brier Score & Log-Loss
   - **Model B Head 1 (Pit Timing):** `will_pit_again` AUC & Log-Loss, `pit_within_3_laps` AUC & Log-Loss, `laps_until_next_pit` MAE
3. Special leakage guards during ablation:
   - **Model A+ (`grid_position`):** When `grid_position` is removed, the 10% Grid LogReg probability anchor is also disabled so `grid_position` does not leak into `p_win` / `p_pod`.
   - **Model B (`lap_position`):** When `lap_position` is removed, Head 2 switches from the residual target (`final_position - lap_position`) to direct `final_position` so `lap_position` does not leak into the L1 regressor.

## Scripts

- `validate_model_a.py` — Walk-Forward LOFO for Model A (4 features)
- `validate_model_a_plus.py` — Walk-Forward LOFO for Model A+ (22 features)
- `validate_model_b.py` — Walk-Forward group ablation (6 groups) & individual LOFO for Model B (72 features, with checkpoint/resume)
- `generate_report.py` — Builds `results/summary_report.md` from the CSV outputs
- `run_all.py` — Executes all three model validations and builds the summary report

## Usage

```bash
# Run everything (Model A, Model A+, Model B groups + all 72 features)
.venv/bin/python feature_validation/run_all.py

# Or run individually:
.venv/bin/python feature_validation/validate_model_a.py
.venv/bin/python feature_validation/validate_model_a_plus.py --workers 8
.venv/bin/python feature_validation/validate_model_b.py --mode groups --workers 6 --threads-per-worker 2
.venv/bin/python feature_validation/validate_model_b.py --mode features --workers 6 --threads-per-worker 2
.venv/bin/python feature_validation/generate_report.py
```

## Outputs

All outputs are saved in `feature_validation/results/`:
- `model_a_lofo.csv` & `model_a_lofo_meta.json`
- `model_a_plus_lofo.csv` & `model_a_plus_lofo_meta.json`
- `model_b_groups_lofo.csv` & `model_b_groups_lofo_meta.json`
- `model_b_lofo.csv` & `model_b_lofo_meta.json`
- `summary_report.md`
