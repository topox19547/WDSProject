# F1nishLine — Live Formula 1 Race Forecasting

**F1nishLine** is an end-to-end Formula 1 race-forecasting pipeline and interactive dashboard built on nine open seasons of [F1Archive](https://f1archive.org) timing data (2018–2026, 196 Sunday Grands Prix). It progresses from pre-race LightGBM baselines (**Models A & A+**) to strictly causal, two-stage lap-by-lap models (**Models B & C**) that predict upcoming pit stops and update every driver's expected finishing order, win probability, and podium probability after each lap. All datasets are included in the repository so the dashboard, training scripts, and evaluation notebooks run offline out of the box.

## Running the Streamlit Web Interface

**Prerequisites:** Python 3.11+

```bash
git clone https://github.com/topox19547/WDSProject.git
cd WDSProject

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Automatic Model Training
No manual training step is required before launching the app:
- **Models A, A+, and B** automatically train from the included 2018–2024 datasets and cache their bundles under `models/` on first run if a `.joblib` file is missing (Model B takes roughly 15–30 seconds the first time and loads instantaneously afterward).
- **Model C** (causal expanding window for 2025–2026 races) trains on demand from the dashboard via the **"Fit Model C for this race"** button and caches per-race cutoffs in `models/model_c_cache/`.

## Notebooks & Evaluation
To reproduce the exploratory analyses and report results, open the notebooks under `notebooks/`:
- `notebooks/eda.ipynb` and `notebooks/eda_race_dynamics.ipynb` — Exploratory data analysis and race-dynamics diagnostics.
- `notebooks/results_and_evaluation.ipynb` — Reproducible evaluation of Models A, A+, B, and C across Goals 1–3.
