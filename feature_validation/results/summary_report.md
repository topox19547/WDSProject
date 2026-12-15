# Walk-Forward Feature Validation Report (Model A, Model A+, Model B)

## Methodology
- **Validation Scheme:** Expanding-Window Temporal Walk-Forward Cross-Validation (`2021`, `2022`, `2023`, `2024`; training strictly on seasons `< val_year`).
- **Ablation Technique:** Leave-One-Feature-Out (LOFO). Each feature is removed one at a time, the model is retrained across all Walk-Forward folds, and pooled out-of-sample metrics are compared against the **Full (Final) Model**.
- **Interpretation of Deltas (`without_feature - full_model`):**
  - **Higher** `Pos MAE`, `Win LL`, `Pod LL`, `Brier` or **Lower** `Spearman ρ` when a feature is removed ⇒ the feature **helps** the model (**KEEP**).
  - **Lower** `Pos MAE`, `Win LL`, `Pod LL`, `Brier` and **Higher** `Spearman ρ` when a feature is removed ⇒ removing the feature **improves** the model (**DROP CANDIDATE / REVIEW**).
- **Scope:** Model A (4 features), Model A+ (22 features), and Model B (6 feature groups + 72 individual features). Model C is excluded as requested.

## Model A — Pre-Race Baseline (4 Features)
- **Verdict breakdown:** KEEP (Beneficial): **2**, REVIEW (Slightly Harmful): **1**, NEUTRAL: **1**
- **Runtime:** 14.38s

| Removed Feature | Group | Spearman ρ (Δ) | Pos MAE (Δ) | Win Brier (Δ) | Win LL (Δ) | Pod Brier (Δ) | Pod LL (Δ) | Top-1 W (Δ) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **NONE (FULL MODEL)** | `FULL` | **0.6351** | **3.5420** | **0.0317** | **0.1102** | **0.0751** | **0.2424** | **56.7%** | REFERENCE |
| `grid_position` | `numeric` | 0.5606 (-0.0745) | 4.0434 (+0.5014) | 0.0424 (+0.0106) | 0.1493 (+0.0391) | 0.0999 (+0.0249) | 0.3221 (+0.0797) | 21.1% (-35.6%) | KEEP (Beneficial) |
| `constructor_id` | `categorical` | 0.6089 (-0.0262) | 3.7143 (+0.1723) | 0.0316 (-0.0001) | 0.1102 (+0.0000) | 0.0753 (+0.0003) | 0.2516 (+0.0092) | 54.4% (-2.2%) | KEEP (Beneficial) |
| `driver_id` | `categorical` | 0.6380 (+0.0029) | 3.4964 (-0.0456) | 0.0324 (+0.0007) | 0.1130 (+0.0028) | 0.0750 (-0.0000) | 0.2404 (-0.0019) | 52.2% (-4.4%) | REVIEW (Slightly Harmful) |
| `circuit_key` | `categorical` | 0.6343 (-0.0008) | 3.5542 (+0.0122) | 0.0316 (-0.0002) | 0.1090 (-0.0012) | 0.0748 (-0.0002) | 0.2409 (-0.0015) | 52.2% (-4.4%) | NEUTRAL |

## Model A+ — Engineered Pre-Race Model (22 Features)
> Note: When grid_position is removed, the 10% Grid LogReg probability anchor is also disabled to prevent leakage.

- **Verdict breakdown:** KEEP (Beneficial): **9**, DROP CANDIDATE (Harmful): **5**, KEEP (Mostly Beneficial): **4**, REVIEW (Slightly Harmful): **4**
- **Runtime:** 25.3s

| Removed Feature | Group | Spearman ρ (Δ) | Pos MAE (Δ) | Win Brier (Δ) | Win LL (Δ) | Pod Brier (Δ) | Pod LL (Δ) | Top-1 W (Δ) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **NONE (FULL MODEL)** | `FULL` | **0.6740** | **3.2107** | **0.0282** | **0.0984** | **0.0706** | **0.2241** | **58.9%** | REFERENCE |
| `grid_position` | `qualifying_grid` | 0.6674 (-0.0066) | 3.2707 (+0.0600) | 0.0283 (+0.0001) | 0.1020 (+0.0036) | 0.0734 (+0.0028) | 0.2313 (+0.0073) | 62.2% (+3.3%) | KEEP (Beneficial) |
| `qualifying_rank` | `qualifying_grid` | 0.6691 (-0.0050) | 3.2785 (+0.0678) | 0.0282 (-0.0000) | 0.0984 (-0.0000) | 0.0711 (+0.0005) | 0.2258 (+0.0017) | 57.8% (-1.1%) | KEEP (Beneficial) |
| `con_roll8_podium_rate` | `constructor_form` | 0.6698 (-0.0042) | 3.2474 (+0.0367) | 0.0283 (+0.0001) | 0.0985 (+0.0001) | 0.0711 (+0.0005) | 0.2257 (+0.0016) | 58.9% (+0.0%) | KEEP (Beneficial) |
| `circuit_key` | `identity_categorical` | 0.6697 (-0.0044) | 3.2540 (+0.0434) | 0.0280 (-0.0001) | 0.0980 (-0.0004) | 0.0707 (+0.0001) | 0.2244 (+0.0004) | 58.9% (+0.0%) | KEEP (Beneficial) |
| `con_season_q_gap_pct` | `constructor_form` | 0.6721 (-0.0020) | 3.2396 (+0.0289) | 0.0282 (+0.0000) | 0.0986 (+0.0001) | 0.0708 (+0.0002) | 0.2244 (+0.0003) | 56.7% (-2.2%) | KEEP (Beneficial) |
| `circuit_dnf_rate` | `circuit_profile` | 0.6729 (-0.0011) | 3.2318 (+0.0211) | 0.0281 (-0.0001) | 0.0983 (-0.0001) | 0.0709 (+0.0004) | 0.2251 (+0.0011) | 60.0% (+1.1%) | KEEP (Beneficial) |
| `circuit_grid_corr` | `circuit_profile` | 0.6724 (-0.0017) | 3.2296 (+0.0189) | 0.0281 (-0.0001) | 0.0983 (-0.0001) | 0.0708 (+0.0003) | 0.2248 (+0.0007) | 58.9% (+0.0%) | KEEP (Beneficial) |
| `con_roll3_q_gap_pct` | `constructor_form` | 0.6740 (+0.0000) | 3.2251 (+0.0145) | 0.0282 (+0.0000) | 0.0987 (+0.0003) | 0.0708 (+0.0002) | 0.2248 (+0.0007) | 57.8% (-1.1%) | KEEP (Beneficial) |
| `con_roll8_q_gap_pct` | `constructor_form` | 0.6743 (+0.0003) | 3.2196 (+0.0089) | 0.0282 (-0.0000) | 0.0985 (+0.0001) | 0.0708 (+0.0003) | 0.2246 (+0.0005) | 57.8% (-1.1%) | KEEP (Beneficial) |
| `drv_roll5_q_gap_pct` | `driver_form` | 0.6711 (-0.0030) | 3.2407 (+0.0300) | 0.0281 (-0.0001) | 0.0984 (-0.0000) | 0.0700 (-0.0005) | 0.2226 (-0.0014) | 58.9% (+0.0%) | KEEP (Mostly Beneficial) |
| `qualifying_gap_pct` | `qualifying_grid` | 0.6734 (-0.0006) | 3.2329 (+0.0222) | 0.0285 (+0.0003) | 0.0993 (+0.0009) | 0.0699 (-0.0007) | 0.2224 (-0.0016) | 54.4% (-4.4%) | KEEP (Mostly Beneficial) |
| `driver_id` | `identity_categorical` | 0.6790 (+0.0050) | 3.1996 (-0.0111) | 0.0292 (+0.0010) | 0.1016 (+0.0031) | 0.0700 (-0.0006) | 0.2220 (-0.0020) | 57.8% (-1.1%) | REVIEW (Slightly Harmful) |
| `drv_roll10_dnf_rate` | `driver_form` | 0.6728 (-0.0013) | 3.2340 (+0.0233) | 0.0281 (-0.0000) | 0.0983 (-0.0002) | 0.0701 (-0.0005) | 0.2227 (-0.0014) | 58.9% (+0.0%) | KEEP (Mostly Beneficial) |
| `con_season_pos` | `constructor_form` | 0.6731 (-0.0010) | 3.2229 (+0.0122) | 0.0281 (-0.0001) | 0.0983 (-0.0001) | 0.0701 (-0.0005) | 0.2228 (-0.0013) | 58.9% (+0.0%) | KEEP (Mostly Beneficial) |
| `con_roll3_pos` | `constructor_form` | 0.6746 (+0.0005) | 3.2185 (+0.0078) | 0.0282 (+0.0001) | 0.0987 (+0.0002) | 0.0701 (-0.0005) | 0.2226 (-0.0015) | 60.0% (+1.1%) | REVIEW (Slightly Harmful) |
| `drv_roll5_grid_gain` | `driver_form` | 0.6742 (+0.0002) | 3.2318 (+0.0211) | 0.0279 (-0.0003) | 0.0975 (-0.0010) | 0.0700 (-0.0006) | 0.2223 (-0.0017) | 56.7% (-2.2%) | REVIEW (Slightly Harmful) |
| `drv_roll10_pos` | `driver_form` | 0.6741 (+0.0000) | 3.2229 (+0.0122) | 0.0281 (-0.0001) | 0.0978 (-0.0006) | 0.0699 (-0.0007) | 0.2221 (-0.0019) | 57.8% (-1.1%) | REVIEW (Slightly Harmful) |
| `drv_roll5_pos` | `driver_form` | 0.6753 (+0.0013) | 3.2096 (-0.0011) | 0.0279 (-0.0003) | 0.0978 (-0.0006) | 0.0700 (-0.0006) | 0.2225 (-0.0015) | 57.8% (-1.1%) | DROP CANDIDATE (Harmful) |
| `constructor_id` | `identity_categorical` | 0.6763 (+0.0022) | 3.2007 (-0.0100) | 0.0280 (-0.0002) | 0.0979 (-0.0005) | 0.0702 (-0.0004) | 0.2229 (-0.0012) | 58.9% (+0.0%) | DROP CANDIDATE (Harmful) |
| `con_roll8_pos` | `constructor_form` | 0.6759 (+0.0019) | 3.2062 (-0.0044) | 0.0281 (-0.0001) | 0.0983 (-0.0002) | 0.0700 (-0.0006) | 0.2223 (-0.0018) | 58.9% (+0.0%) | DROP CANDIDATE (Harmful) |
| `grid_penalty_delta` | `qualifying_grid` | 0.6757 (+0.0017) | 3.2040 (-0.0067) | 0.0280 (-0.0002) | 0.0979 (-0.0005) | 0.0700 (-0.0006) | 0.2223 (-0.0018) | 58.9% (+0.0%) | DROP CANDIDATE (Harmful) |
| `drv_season_pos` | `driver_form` | 0.6759 (+0.0019) | 3.1996 (-0.0111) | 0.0279 (-0.0003) | 0.0974 (-0.0010) | 0.0700 (-0.0005) | 0.2225 (-0.0015) | 56.7% (-2.2%) | DROP CANDIDATE (Harmful) |

## Model B — Feature-Group Ablation (6 Groups)
- **Verdict breakdown:** KEEP (Beneficial): **4**, NEUTRAL: **1**, DROP CANDIDATE (Harmful): **1**
- **Runtime:** 426.85s

| Removed Feature | Group | Spearman ρ (Δ) | Pos MAE (Δ) | Win LL (Δ) | Pod LL (Δ) | H1 Pit AUC (Δ) | H1 Laps MAE (Δ) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **NONE (FULL MODEL)** | `FULL` | **0.8363** | **1.8771** | **0.0779** | **0.1829** | **0.9258** | **5.797** | REFERENCE |
| `GROUP:dynamic_position_gaps (10)` | `dynamic_position_gaps` | 0.7901 (-0.0462) | 2.3044 (+0.4273) | 0.0852 (+0.0073) | 0.2273 (+0.0444) | 0.9242 (-0.0015) | 5.808 (+0.011) | KEEP (Beneficial) |
| `GROUP:dynamic_tyre_pit (15)` | `dynamic_tyre_pit` | 0.8337 (-0.0026) | 1.9144 (+0.0372) | 0.0848 (+0.0069) | 0.1844 (+0.0016) | 0.9132 (-0.0125) | 6.090 (+0.293) | KEEP (Beneficial) |
| `GROUP:dynamic_progress_weather (13)` | `dynamic_progress_weather` | 0.8354 (-0.0009) | 1.8921 (+0.0150) | 0.0782 (+0.0003) | 0.1847 (+0.0018) | 0.8699 (-0.0558) | 5.895 (+0.098) | KEEP (Beneficial) |
| `GROUP:dynamic_pace_physics (9)` | `dynamic_pace_physics` | 0.8353 (-0.0010) | 1.8890 (+0.0118) | 0.0776 (-0.0003) | 0.1827 (-0.0002) | 0.9248 (-0.0009) | 5.817 (+0.021) | KEEP (Beneficial) |
| `GROUP:head1_pit_meta (3)` | `head1_pit_meta` | 0.8353 (-0.0009) | 1.8872 (+0.0101) | 0.0773 (-0.0006) | 0.1823 (-0.0006) | 0.9258 (+0.0000) | 5.797 (+0.000) | NEUTRAL |
| `GROUP:pre_race_model_a_plus (22)` | `pre_race_model_a_plus` | 0.8360 (-0.0003) | 1.8358 (-0.0414) | 0.0721 (-0.0058) | 0.1565 (-0.0263) | 0.9274 (+0.0016) | 5.675 (-0.121) | DROP CANDIDATE (Harmful) |
