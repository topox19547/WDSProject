"""API seasons must go through the same cleaning + features as the static export.

Round trip: take two 2024 races from the export, re-express them in the *API shape*
(one row per stint, driver numbers as ints, ...), convert with ``src.data.ingest``, clean them
with the single cleaning pipeline and rebuild the Model B features. The result has to match the
features computed directly from the export.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from src import config
from src.data import clean_training_data as ctd
from src.data import ingest
from src.models.model_a_plus.features import build_eval_year_dataset
from src.models.model_b.features import HEAD1_FEATURES, build_lap_by_lap_dataset
from tests.synthetic_api import make_api_tables, write_static_without

RACES = ["2024-bahrain-race", "2024-monaco-race"]
HAS_DATA = (config.RAW_DIR / "sessions.parquet").is_file() and (config.CLEANED_DIR / "sessions.parquet").is_file()
COMPARE = HEAD1_FEATURES + ["has_future_pit", "pit_within_3_laps", "laps_until_next_pit", "final_position"]
KEYS = ["session_key", "driver_number", "lap_number"]


def _features_via_api_path(tmp: Path, variant: str) -> pd.DataFrame:
    write_static_without(config.RAW_DIR, tmp / "static", RACES)
    tables = make_api_tables(config.CLEANED_DIR, RACES, variant)
    raw = ingest.api_tables_to_raw(tables)
    raw = {n: ingest.conform_to_reference(d, config.RAW_DIR, n) for n, d in raw.items()}
    assert ingest.validate_raw_tables(raw, config.RAW_DIR) == []
    api_dir = tmp / "api2024"
    api_dir.mkdir()
    for name, df in raw.items():
        df.to_parquet(api_dir / f"{name}.parquet", index=False)
    ctd.run_pipeline(tmp / "static", tmp / "clean", extra_raw_dirs=[api_dir])
    df_pre = build_eval_year_dataset(tmp / "clean", 2024)
    out = build_lap_by_lap_dataset(data_dir=tmp / "clean", years=[2024], df_pre=df_pre)
    return out[out["session_key"].isin(RACES)]


def _mismatches(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, int]:
    merged = reference.merge(candidate, on=KEYS, suffixes=("_ref", "_new"))
    assert len(merged) == len(reference) == len(candidate), "different lap rows"
    bad: dict[str, int] = {}
    for col in COMPARE:
        if col in KEYS:
            continue
        a, b = merged[f"{col}_ref"], merged[f"{col}_new"]
        if str(a.dtype) == "category":
            a, b = a.astype(str), b.astype(str)
        if a.dtype.kind in "fiu":
            mask = ~np.isclose(a.astype(float), b.astype(float), equal_nan=True, rtol=1e-6, atol=1e-6)
        else:
            mask = a.astype(str) != b.astype(str)
        if mask.any():
            bad[col] = int(mask.sum())
    return bad


@unittest.skipUnless(HAS_DATA, "static export / cleaned data not available")
class SchemaParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", FutureWarning)
        df_pre = build_eval_year_dataset(config.CLEANED_DIR, 2024)
        ref = build_lap_by_lap_dataset(data_dir=config.CLEANED_DIR, years=[2024], df_pre=df_pre)
        cls.reference = ref[ref["session_key"].isin(RACES)]

    def test_api_shape_with_start_lap_matches_export_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = _features_via_api_path(Path(tmp), "full")
        self.assertEqual(_mismatches(self.reference, got), {})

    def test_api_shape_with_only_max_age_is_close(self):
        """Without start_lap/new only used-tyre stints are approximated (tyre_age family only)."""
        with tempfile.TemporaryDirectory() as tmp:
            got = _features_via_api_path(Path(tmp), "max_age_only")
        bad = _mismatches(self.reference, got)
        self.assertLessEqual(set(bad), {"tyre_age", "tyre_age_delta_ahead", "tyre_age_delta_behind"})
        self.assertLess(bad.get("tyre_age", 0) / len(self.reference), 0.10)

    def test_stint_event_stream_is_idempotent_for_raw_shaped_input(self):
        raw = pd.read_parquet(config.RAW_DIR / "stints.parquet").head(50)
        out = ingest.stints_to_event_stream(raw, pd.DataFrame())
        self.assertEqual(list(out.columns), list(ingest.RAW_COLUMNS["stints"]))
        self.assertEqual(len(out), 50)


if __name__ == "__main__":
    unittest.main()
