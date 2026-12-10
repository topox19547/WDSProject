"""Unit tests for Model C: strict causality, dynamic grid bounds, unseen entities, fallbacks, and caching."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src import config
from src.data import ingest
from src.models.model_c.features import (
    HEAD1_FEATURES,
    _canonical_circuit_key,
    build_master_lap_dataset,
    build_or_load_master_dataset,
    compute_causal_circuit_pit_loss,
)

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None


def _write_synthetic_cleaned_store(
    out_dir: Path,
    n_races: int = 5,
    n_cars_last_race: int = 22,
    omit_pit_stops_last_race: bool = True,
    unclassified_last_race: bool = False,
) -> None:
    """Create a minimal 9-table cleaned parquet store spanning 2024-2026 with configurable edge cases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions_rows = []
    drivers_rows = []
    results_rows = []
    laps_rows = []
    stints_rows = []
    pit_rows = []
    weather_rows = []
    ts_rows = []
    rc_rows = []

    race_specs = [
        (2024, 1, "bahrain", "Bahrain", 63),
        (2024, 2, "jeddah", "Jeddah", 149),
        (2025, 1, "bahrain", "Bahrain", 63),
        (2025, 2, "madrid", "Madrid", 0),       # brand-new circuit with circuit_key == 0
        (2026, 1, "kyalami", "Kyalami", 0),     # another brand-new circuit with circuit_key == 0
    ][:n_races]

    for r_idx, (year, rnd, slug, circuit, ckey) in enumerate(race_specs):
        is_last = r_idx == (len(race_specs) - 1)
        sk = f"{year}-{slug}-race"
        n_cars = n_cars_last_race if is_last else 20
        total_laps = 10

        sessions_rows.append(
            {
                "session_key": sk,
                "year": year,
                "round": rnd,
                "event": slug,
                "event_slug": slug,
                "official_event_name": f"{year} {slug} GP",
                "circuit": circuit,
                "circuit_key": ckey,
                "location": circuit,
                "country": "Testland",
                "event_format": "conventional",
                "session": "Race",
                "session_slug": "race",
                "session_kind": "race",
                "scheduled_start_utc": pd.Timestamp(f"{year}-03-{rnd:02d}T14:00:00Z"),
                "start_local": f"{year}-03-{rnd:02d}T15:00:00",
                "status": "archived",
                "stream_start_utc": pd.Timestamp(f"{year}-03-{rnd:02d}T14:00:00Z"),
                "total_laps": total_laps,
                "archive_path": "",
            }
        )

        for car_i in range(1, n_cars + 1):
            drv_num = str(car_i)
            full_name = f"NEW ROOKIE {car_i}" if (is_last and car_i > 20) else f"DRIVER {car_i:02d}"
            team_name = "Cadillac" if (is_last and car_i > 20) else f"Team {(car_i - 1) // 2 + 1}"
            con_id = "cadillac" if (is_last and car_i > 20) else f"team_{(car_i - 1) // 2 + 1}"
            drv_slug = full_name.lower().replace(" ", "_")

            drivers_rows.append(
                {
                    "session_key": sk,
                    "driver_number": drv_num,
                    "abbreviation": f"D{car_i:02d}",
                    "full_name": full_name,
                    "team_name": team_name,
                    "constructor_id": con_id,
                    "team_colour": "FFFFFF",
                    "driver_id": drv_slug,
                    "reference": f"REF{car_i:02d}",
                    "country_code": "TST",
                }
            )

            pos_val = pd.NA if (is_last and unclassified_last_race) else car_i
            grid_val = pd.NA if (is_last and car_i == n_cars) else car_i  # test missing grid -> field_size
            status_val = "UNCLASSIFIED" if (is_last and unclassified_last_race) else "Finished"
            results_rows.append(
                {
                    "session_key": sk,
                    "driver_number": drv_num,
                    "driver_id": drv_slug,
                    "abbreviation": f"D{car_i:02d}",
                    "team_name": team_name,
                    "constructor_id": con_id,
                    "position": pos_val,
                    "position_text": str(car_i) if pd.notna(pos_val) else pd.NA,
                    "grid_position": grid_val,
                    "q1_ns": pd.NA,
                    "q2_ns": pd.NA,
                    "q3_ns": pd.NA,
                    "laps": total_laps,
                    "status": status_val,
                    "points": float(max(0, 11 - car_i)),
                    "time_ns": pd.NA,
                    "fastest_lap_rank": pd.NA,
                    "fastest_lap_number": pd.NA,
                    "fastest_lap_time_ns": pd.NA,
                    "fastest_lap_avg_speed": np.nan,
                }
            )

            # Laps 1..total_laps, with a pit stop on lap 5
            base_lap_ns = int((85.0 + 0.1 * car_i) * 1e9)
            cum_ns = 0
            for lap in range(1, total_laps + 1):
                is_pit_in = lap == 5
                is_pit_out = lap == 6
                lap_dur = base_lap_ns + (int(12e9) if (is_pit_in or is_pit_out) else 0)
                start_ns = cum_ns
                end_ns = cum_ns + lap_dur
                cum_ns = end_ns
                laps_rows.append(
                    {
                        "session_key": sk,
                        "driver_number": drv_num,
                        "abbreviation": f"D{car_i:02d}",
                        "lap": lap,
                        "lap_time_ns": lap_dur,
                        "s1_ns": lap_dur // 3,
                        "s2_ns": lap_dur // 3,
                        "s3_ns": lap_dur - 2 * (lap_dur // 3),
                        "lap_start_ns": start_ns,
                        "lap_end_ns": end_ns,
                        "pit_in_ns": end_ns - int(2e9) if is_pit_in else pd.NA,
                        "pit_out_ns": start_ns + int(2e9) if is_pit_out else pd.NA,
                        "position": car_i,
                        "speed_i1": 300.0,
                        "speed_i2": 310.0,
                        "speed_fl": 305.0,
                        "speed_st": 320.0,
                        "is_personal_best": False,
                        "track_status": "1",
                        "deleted": False,
                        "deleted_reason": pd.NA,
                        "is_accurate": True,
                        "fastf1_generated": False,
                        "compound": "MEDIUM" if lap <= 5 else "HARD",
                    }
                )
                if lap in (1, 6):
                    stints_rows.append(
                        {
                            "session_key": sk,
                            "driver_number": drv_num,
                            "ts_ns": start_ns + 1,
                            "stint": 1 if lap == 1 else 2,
                            "compound": "MEDIUM" if lap == 1 else "HARD",
                            "new": True,
                            "tyres_changed": True,
                            "stint_age": 0,
                            "start_lap": 0,
                            "lap_flags": 0,
                        }
                    )

            if not (is_last and omit_pit_stops_last_race):
                pit_rows.append(
                    {
                        "session_key": sk,
                        "driver_id": drv_slug,
                        "stop_number": 1,
                        "lap": 5,
                        "duration_ns": int(23e9),
                        "time_of_day_ns": int(14 * 3600 * 1e9),
                    }
                )

        weather_rows.append(
            {
                "session_key": sk,
                "ts_ns": 0,
                "air_temp_c": 24.0,
                "track_temp_c": 36.0,
                "humidity_pct": 40.0,
                "pressure_mbar": 1013.0,
                "rainfall": False,
                "wind_direction_deg": 180.0,
                "wind_speed_ms": 2.0,
            }
        )
        ts_rows.append({"session_key": sk, "ts_ns": 0, "status": "1", "message": "AllClear"})
        rc_rows.append(
            {
                "session_key": sk,
                "ts_ns": 0,
                "category": "Flag",
                "flag": "GREEN",
                "scope": "Track",
                "sector": pd.NA,
                "driver_number": pd.NA,
                "lap": 1,
                "status": pd.NA,
                "message": "GREEN LIGHT",
            }
        )

    pd.DataFrame(sessions_rows).to_parquet(out_dir / "sessions.parquet", index=False)
    pd.DataFrame(drivers_rows).to_parquet(out_dir / "drivers.parquet", index=False)
    pd.DataFrame(results_rows).to_parquet(out_dir / "results.parquet", index=False)
    pd.DataFrame(laps_rows).to_parquet(out_dir / "laps.parquet", index=False)
    pd.DataFrame(stints_rows).to_parquet(out_dir / "stints.parquet", index=False)
    pd.DataFrame(pit_rows).to_parquet(out_dir / "pit_stops.parquet", index=False)
    pd.DataFrame(weather_rows).to_parquet(out_dir / "weather.parquet", index=False)
    pd.DataFrame(ts_rows).to_parquet(out_dir / "track_status.parquet", index=False)
    pd.DataFrame(rc_rows).to_parquet(out_dir / "race_control.parquet", index=False)


class ModelCFeatureAndCausalityTest(unittest.TestCase):
    def test_canonical_circuit_key_distinguishes_new_circuits_with_zero_key(self):
        races = pd.DataFrame(
            {
                "session_key": ["2024-bahrain-race", "2025-madrid-race", "2026-kyalami-race"],
                "circuit_key": [63, 0, 0],
                "circuit": ["Bahrain", "Madrid", "Kyalami"],
                "event_slug": ["bahrain", "madrid", "kyalami"],
            }
        )
        keys = _canonical_circuit_key(races).tolist()
        self.assertEqual(keys[0], "63")
        self.assertEqual(keys[1], "CIRCUIT_MADRID")
        self.assertEqual(keys[2], "CIRCUIT_KYALAMI")
        self.assertNotEqual(keys[1], keys[2])

    def test_dynamic_22_car_grid_pit_fallback_and_unclassified_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean"
            _write_synthetic_cleaned_store(
                clean_dir,
                n_races=5,
                n_cars_last_race=22,
                omit_pit_stops_last_race=True,
                unclassified_last_race=True,
            )
            df = build_master_lap_dataset(data_dir=clean_dir)

            # All 5 races built; last race has 22 cars and is marked unclassified
            last = df.loc[df["session_key"] == "2026-kyalami-race"]
            self.assertEqual(int(last["field_size"].iloc[0]), 22)
            self.assertFalse(bool(last["is_classified_race"].iloc[0]))
            self.assertTrue(last["final_position"].isna().all())
            # Missing grid position for car 22 defaults to field_size=22, not hardcoded 20
            self.assertEqual(int(last.loc[last["driver_number"] == "22", "grid_position"].iloc[0]), 22)

            # Pit-stop fallback inferred lap-5 pit stop from laps.pit_in_ns despite empty pit_stops
            lap4 = last.loc[last["lap_number"] == 4]
            lap6 = last.loc[last["lap_number"] == 6]
            self.assertTrue((lap4["stops_completed"] == 0).all())
            self.assertTrue((lap4["has_future_pit"] == 1).all())
            self.assertTrue((lap4["pit_within_3_laps"] == 1).all())
            self.assertTrue((lap6["stops_completed"] == 1).all())
            self.assertTrue((lap6["has_future_pit"] == 0).all())

            # Every required Head 1 feature is present
            for col in HEAD1_FEATURES:
                self.assertIn(col, df.columns)

    def test_circuit_pit_loss_is_strictly_causal(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean"
            _write_synthetic_cleaned_store(clean_dir, n_races=4)
            sessions = pd.read_parquet(clean_dir / "sessions.parquet")
            laps = pd.read_parquet(clean_dir / "laps.parquet")

            loss_before = compute_causal_circuit_pit_loss(sessions, laps)

            # Perturb pit-lap times in the LAST race (2025-madrid-race) and verify earlier races don't change
            laps_mod = laps.copy()
            mask_last = (laps_mod["session_key"] == "2025-madrid-race") & (laps_mod["lap"] == 5)
            laps_mod.loc[mask_last, "lap_time_ns"] += int(20e9)
            loss_after = compute_causal_circuit_pit_loss(sessions, laps_mod)

            np.testing.assert_allclose(loss_before.to_numpy(), loss_after.to_numpy(), rtol=1e-12, atol=1e-12)

    def test_master_cache_invalidates_when_cleaned_data_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean"
            cache_path = Path(tmp) / "master.parquet"
            _write_synthetic_cleaned_store(clean_dir, n_races=4)

            df1 = build_or_load_master_dataset(data_dir=clean_dir, cache_path=cache_path)
            self.assertEqual(df1["session_key"].nunique(), 4)
            self.assertTrue(cache_path.is_file())

            # Rewrite cleaned store with 5 races -> sessions.parquet mtime advances -> cache auto-rebuilds
            _write_synthetic_cleaned_store(clean_dir, n_races=5)
            new_mtime = cache_path.stat().st_mtime + 5.0
            import os

            os.utime(clean_dir / "sessions.parquet", (new_mtime, new_mtime))
            df2 = build_or_load_master_dataset(data_dir=clean_dir, cache_path=cache_path)
            self.assertEqual(df2["session_key"].nunique(), 5)

    def test_incremental_sync_skips_classified_and_refetches_unclassified(self):
        existing = {
            "sessions": pd.DataFrame({"session_key": ["2026-r1-race", "2026-r2-race"]}),
            "results": pd.DataFrame(
                {
                    "session_key": ["2026-r1-race", "2026-r1-race", "2026-r2-race", "2026-r2-race"],
                    "position": [1, 2, pd.NA, pd.NA],
                    "status": ["Finished", "Finished", "UNCLASSIFIED", "UNCLASSIFIED"],
                }
            ),
        }
        complete = ingest._cached_complete_session_keys(existing)
        self.assertEqual(complete, {"2026-r1-race"})

    def test_config_discovers_future_raw_api_years(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_raw_api = config.RAW_API_DIR
            try:
                config.RAW_API_DIR = Path(tmp)
                for yr in (2025, 2027, 2028):
                    d = Path(tmp) / str(yr)
                    d.mkdir()
                    (d / "sessions.parquet").write_bytes(b"")
                (Path(tmp) / "not_a_year").mkdir()
                found = [p.name for p in config.api_raw_year_dirs()]
                self.assertEqual(found, ["2025", "2027", "2028"])
            finally:
                config.RAW_API_DIR = orig_raw_api


@unittest.skipUnless(HAS_LIGHTGBM, "lightgbm not installed in current environment")
class ModelCFitPredictCacheTest(unittest.TestCase):
    def test_slice_isolation_continuous_weights_fit_predict_and_cache(self):
        from src.models.model_c.model import (
            compute_continuous_lap_weights,
            fit_or_load_model_c,
            predict_model_c,
            slice_training_before,
        )

        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean"
            cache_dir = Path(tmp) / "bundle_cache"
            _write_synthetic_cleaned_store(clean_dir, n_races=5, n_cars_last_race=22, omit_pit_stops_last_race=True)
            df_master = build_master_lap_dataset(data_dir=clean_dir)

            # Strict temporal isolation
            df_train, df_target = slice_training_before(df_master, "2026-kyalami-race", min_train_races=3)
            self.assertEqual(df_train["session_key"].nunique(), 4)
            self.assertNotIn("2026-kyalami-race", set(df_train["session_key"]))
            # Unseen 2026 team (CADILLAC) and circuit (CIRCUIT_KYALAMI) must NOT leak into training categories
            self.assertNotIn("CADILLAC", set(df_train["constructor_id"].cat.categories))
            self.assertNotIn("CIRCUIT_KYALAMI", set(df_train["circuit_key"].cat.categories))

            # Early race with insufficient history raises ValueError
            with self.assertRaises(ValueError):
                slice_training_before(df_master, "2024-bahrain-race", min_train_races=3)

            # Continuous weights strictly increase with race_idx
            w = compute_continuous_lap_weights(df_train)
            race_w = pd.Series(w).groupby(df_train["race_idx"]).mean().sort_index()
            self.assertTrue((race_w.diff().dropna() > 0).all())

            # First fit -> cache miss; second call -> cache hit
            bundle1, hit1, path1 = fit_or_load_model_c(df_train, cache_dir=cache_dir, max_cached_bundles=2)
            self.assertFalse(hit1)
            self.assertTrue(path1.is_file())

            bundle2, hit2, path2 = fit_or_load_model_c(df_train, cache_dir=cache_dir, max_cached_bundles=2)
            self.assertTrue(hit2)
            self.assertEqual(path1, path2)

            # Inference on 22-car target race
            lap5 = df_target.loc[df_target["lap_number"] == 5].reset_index(drop=True)
            preds = predict_model_c(lap5, bundle2)
            self.assertEqual(len(preds["pred_pos"]), 22)
            self.assertEqual(set(preds["pred_pos"].tolist()), set(range(1, 23)))
            self.assertAlmostEqual(float(preds["p_win"].sum()), 1.0, places=5)
            self.assertAlmostEqual(float(preds["p_pod"].sum()), 3.0, places=5)
            self.assertTrue(np.all(preds["p_pod"] + 1e-9 >= preds["p_win"]))


if __name__ == "__main__":
    unittest.main()
