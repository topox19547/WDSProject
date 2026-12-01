"""Interactive CLI to inspect Model A predictions vs actual race results for a given year and race."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from f1archive import F1ArchiveClient

DEFAULT_RAW_DIR = Path("data/cleaned-training-data")
DEFAULT_TRAIN_PATH = Path("data/datasets/model_a_train_2018_2024.parquet")
DEFAULT_PLUS_TRAIN_PATH = Path("data/datasets/model_a_plus_train_2018_2024.parquet")
DEFAULT_TEST_2025_PATH = Path("data/datasets/model_a_test_2025.parquet")
DEFAULT_BUNDLE_PATH = Path("models/model_a_bundle.joblib")
DEFAULT_PLUS_BUNDLE_PATH = Path("models/model_a_plus_bundle.joblib")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_build_mod = _load_module("build_model_a", Path(__file__).parent / "01_build_model_a_dataset.py")
_train_mod = _load_module("train_model_a", Path(__file__).parent / "02_train_and_eval_model_a.py")
_plus_mod = _load_module("model_a_plus", Path(__file__).parent / "05_model_a_plus.py")


def load_year_races(year: int, train_path: Path, test_2025_path: Path) -> pd.DataFrame:
    """Load race rows for the requested year from local datasets or F1Archive API."""
    frames: list[pd.DataFrame] = []
    for path in (train_path, test_2025_path):
        if path.exists():
            df = pd.read_parquet(path)
            if "year" in df.columns:
                sub = df.loc[df["year"] == year].copy()
                if not sub.empty:
                    frames.append(sub)

    if frames:
        return pd.concat(frames, ignore_index=True)

    # Fallback: fetch directly from F1Archive API for any other archived year
    client = F1ArchiveClient()
    season = client.get_season(year)
    gp_events = [e for e in season.get("events", []) if not e.get("is_testing")]
    rows: list[pd.DataFrame] = []
    for event in gp_events:
        slug = event["slug"]
        has_race = any(
            (s.get("slug") or s.get("session_slug") or s.get("name", "")).lower() == "race"
            for s in event.get("sessions", [])
        )
        if not has_race:
            continue
        res = client.get_session_results(year, slug, "race")
        if res.empty:
            continue
        res = res.copy()
        res["session_key"] = f"{year}-{slug}-race"
        res["year"] = year
        res["round"] = int(event.get("round", 0))
        res["circuit_key"] = str(event.get("circuit_key", event.get("circuit", "UNKNOWN"))).strip().upper()
        rows.append(res)

    if not rows:
        raise ValueError(f"No race data found for year {year}.")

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
            "grid_position": grid_position,
            "driver_id": driver_name.astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "constructor_id": _build_mod.standardize_constructor_id(raw["team_name"]),
            "circuit_key": raw["circuit_key"].astype("string").str.strip().str.upper().fillna("UNKNOWN"),
            "final_position": final_position,
            "status": raw["status"].astype("string") if "status" in raw.columns else "",
        }
    )


def select_race(df_year: pd.DataFrame, race_arg: str | None) -> str:
    """List races for the year and resolve the user's race selection."""
    races = list(df_year["session_key"].drop_duplicates())
    if not races:
        raise ValueError("No races found for the selected year.")

    if race_arg is None:
        print(f"\nAvailable races ({len(races)}):")
        for idx, sk in enumerate(races, start=1):
            print(f"  {idx:>2}. {sk}")
        race_arg = input("\nEnter race number or name (e.g. 1 or silverstone): ").strip()

    if race_arg.isdigit():
        idx = int(race_arg) - 1
        if 0 <= idx < len(races):
            return races[idx]
        raise ValueError(f"Race number {race_arg} out of range (1..{len(races)}).")

    query = race_arg.strip().lower()
    exact = [r for r in races if r.lower() == query]
    if exact:
        return exact[0]

    matches = [r for r in races if query in r.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous race '{race_arg}'. Matches: {matches}")
    raise ValueError(f"No race matching '{race_arg}' found.")


def predict_and_display(race_df: pd.DataFrame, bundle: dict, model_version: str) -> None:
    """Run Model A or Model A+ predictions on a single race and print side-by-side results."""
    session_key = str(race_df["session_key"].iloc[0])

    aligned = race_df.copy()
    for col, dtype in bundle["categorical_dtypes"].items():
        aligned[col] = pd.Categorical(aligned[col].astype("string"), dtype=dtype)

    if model_version == "a+":
        models = (
            bundle["ranker"],
            bundle["win_classifier"],
            bundle["podium_classifier"],
            bundle["win_logreg_anchor"],
            bundle["pod_logreg_anchor"],
        )
        pred_pos, win_probs, pod_probs = _plus_mod.predict_plus(aligned, models)
    else:
        X = aligned[bundle["features"]]
        groups = aligned["session_key"]
        scores = bundle["ranker"].predict(X)
        pred_pos = _train_mod.rank_scores_to_positions(groups, scores)
        win_probs = _train_mod.normalize_race_probabilities(
            groups, bundle["win_classifier"].predict_proba(X)[:, 1], target_sum=1.0
        )
        pod_probs = _train_mod.normalize_race_probabilities(
            groups, bundle["podium_classifier"].predict_proba(X)[:, 1], target_sum=3.0
        )

    view = pd.DataFrame(
        {
            "driver_id": race_df["driver_id"].astype(str).to_numpy(),
            "constructor_id": race_df["constructor_id"].astype(str).to_numpy(),
            "grid_position": race_df["grid_position"].astype(int).to_numpy(),
            "pred_pos": pred_pos,
            "win_prob": win_probs,
            "pod_prob": pod_probs,
            "actual_pos": race_df["final_position"].astype(int).to_numpy(),
            "status": race_df["status"].astype(str).to_numpy() if "status" in race_df.columns else "",
        }
    )

    pred_order = view.sort_values("pred_pos").reset_index(drop=True)
    act_order = view.sort_values("actual_pos").reset_index(drop=True)

    # Top Win & Podium summary
    top_win = view.sort_values("win_prob", ascending=False).reset_index(drop=True)
    top_pod = view.sort_values("pod_prob", ascending=False).reset_index(drop=True)
    actual_winner = act_order.iloc[0]

    print(f"\n==================== {session_key} ====================")
    print("\n--- Expected vs Actual Winner ---")
    print(
        f"Expected Winner (Ranker #1) : {pred_order.iloc[0]['driver_id']} "
        f"({pred_order.iloc[0]['constructor_id']}, Grid P{pred_order.iloc[0]['grid_position']})"
    )
    print(
        f"Highest P(Win)              : {top_win.iloc[0]['driver_id']} "
        f"({top_win.iloc[0]['win_prob']:.1%})"
    )
    print(
        f"Actual Winner               : {actual_winner['driver_id']} "
        f"({actual_winner['constructor_id']}, Grid P{actual_winner['grid_position']})"
    )

    print("\n--- Expected Podium (Top 3 by Ranker & P(Podium)) vs Actual Podium ---")
    print(f"{'Pos':<4} {'Ranker Podium':<24} {'Top P(Podium)':<30} {'Actual Podium':<24}")
    print("-" * 86)
    for i in range(min(3, len(view))):
        r_str = f"{pred_order.iloc[i]['driver_id'][:18]} (G{pred_order.iloc[i]['grid_position']})"
        p_str = f"{top_pod.iloc[i]['driver_id'][:18]} ({top_pod.iloc[i]['pod_prob']:.1%})"
        a_str = f"P{act_order.iloc[i]['actual_pos']} {act_order.iloc[i]['driver_id'][:18]}"
        print(f"P{i + 1:<3} {r_str:<24} {p_str:<30} {a_str:<24}")

    print("\n--- Full Finishing Order: Predicted vs Actual ---")
    print(
        f"{'Pred':<4} {'Driver':<20} {'Team':<14} {'Grid':>4} {'P(Win)':>7} {'P(Pod)':>7}  |  "
        f"{'Act':<4} {'Driver':<20} {'Team':<14} {'Grid':>4} {'Status'}"
    )
    print("-" * 116)
    for i in range(len(view)):
        pr = pred_order.iloc[i]
        ar = act_order.iloc[i]
        print(
            f"P{pr['pred_pos']:<3} {pr['driver_id'][:19]:<20} {pr['constructor_id'][:13]:<14} "
            f"{pr['grid_position']:>4} {pr['win_prob']:>6.1%} {pr['pod_prob']:>6.1%}  |  "
            f"P{ar['actual_pos']:<3} {ar['driver_id'][:19]:<20} {ar['constructor_id'][:13]:<14} "
            f"{ar['grid_position']:>4} {ar['status']}"
        )

    rho, _ = spearmanr(view["pred_pos"], view["actual_pos"])
    mae = mean_absolute_error(view["actual_pos"], view["pred_pos"])
    podium_overlap = len(set(pred_order.head(3)["driver_id"]) & set(act_order.head(3)["driver_id"]))
    print(
        f"\nRace Metrics -> Spearman rho: {rho:.4f} | Position MAE: {mae:.2f} | "
        f"Podium Overlap: {podium_overlap}/3"
    )


def select_model_version(model_arg: str | None) -> str:
    """Prompt for or normalize the model version ('a' or 'a+')."""
    if model_arg is None:
        model_arg = input("Select model version [A / A+] (default A+): ").strip() or "a+"

    normalized = model_arg.strip().lower()
    if normalized in ("a", "model_a", "model-a"):
        return "a"
    if normalized in ("a+", "plus", "model_a+", "model_a_plus", "model-a+"):
        return "a+"
    raise ValueError(f"Unknown model version '{model_arg}'. Choose 'A' or 'A+'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Model A or A+ predictions vs actuals for a race.")
    parser.add_argument("--model", type=str, default=None, help="Model version: 'A' or 'A+'.")
    parser.add_argument("--year", type=int, default=None, help="Season year (e.g. 2024, 2025, 2026).")
    parser.add_argument("--race", type=str, default=None, help="Race number or name/slug substring.")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional explicit bundle path.")
    parser.add_argument("--train-dataset", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--plus-train-dataset", type=Path, default=DEFAULT_PLUS_TRAIN_PATH)
    parser.add_argument("--test-dataset", type=Path, default=DEFAULT_TEST_2025_PATH)
    args = parser.parse_args()

    model_version = select_model_version(args.model)
    bundle_path = args.bundle or (DEFAULT_PLUS_BUNDLE_PATH if model_version == "a+" else DEFAULT_BUNDLE_PATH)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}.")

    year = args.year
    if year is None:
        year = int(input("Enter season year (e.g. 2018-2026): ").strip())

    bundle = joblib.load(bundle_path)
    if model_version == "a+":
        if year <= 2024 and args.plus_train_dataset.exists():
            df_all = pd.read_parquet(args.plus_train_dataset)
            df_year = df_all.loc[df_all["year"] == year].reset_index(drop=True)
        else:
            df_year = _plus_mod.build_eval_year_dataset(DEFAULT_RAW_DIR, year)
    else:
        df_year = load_year_races(year, args.train_dataset, args.test_dataset)

    session_key = select_race(df_year, args.race)
    race_df = df_year.loc[df_year["session_key"] == session_key].reset_index(drop=True)

    print(f"\nUsing Model {model_version.upper()} ({bundle_path})")
    predict_and_display(race_df, bundle, model_version)


if __name__ == "__main__":
    main()
