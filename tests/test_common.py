"""Unit tests for shared ranking and probability post-processing helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.models.common import (
    DEFAULT_PIT_LOSS_SEC,
    compute_causal_circuit_pit_loss,
    merge_p1_with_ranker,
)


class MergeP1WithRankerTest(unittest.TestCase):
    def test_promotes_highest_pwin_and_shifts_displaced_drivers(self) -> None:
        sk = pd.Series(["r1", "r1", "r1", "r1"])
        ranker_pos = np.array([1, 2, 3, 4])
        p_win = np.array([0.25, 0.20, 0.40, 0.15])

        merged = merge_p1_with_ranker(sk, ranker_pos, p_win)
        # Index 2 (was P3) becomes P1; P1->P2, P2->P3; P4 unchanged
        np.testing.assert_array_equal(merged, np.array([2, 3, 1, 4]))

    def test_agreement_is_noop(self) -> None:
        sk = pd.Series(["r1", "r1", "r1", "r1"])
        ranker_pos = np.array([3, 1, 4, 2])
        p_win = np.array([0.10, 0.55, 0.05, 0.30])

        merged = merge_p1_with_ranker(sk, ranker_pos, p_win)
        np.testing.assert_array_equal(merged, ranker_pos)

    def test_ties_in_pwin_break_by_better_ranker_position(self) -> None:
        sk = pd.Series(["r1", "r1", "r1"])
        ranker_pos = np.array([2, 1, 3])
        p_win = np.array([0.40, 0.40, 0.20])

        merged = merge_p1_with_ranker(sk, ranker_pos, p_win)
        np.testing.assert_array_equal(merged, np.array([2, 1, 3]))

    def test_interleaved_multiple_races_produce_valid_permutations(self) -> None:
        sk = pd.Series(["r1", "r2", "r1", "r2", "r1", "r2"])
        ranker_pos = np.array([1, 1, 2, 2, 3, 3])
        # r1: index 4 (was P3) wins; r2: index 3 (was P2) wins
        p_win = np.array([0.30, 0.20, 0.20, 0.60, 0.50, 0.20])

        merged = merge_p1_with_ranker(sk, ranker_pos, p_win)
        np.testing.assert_array_equal(merged, np.array([2, 2, 3, 1, 1, 3]))

    def test_handles_empty_single_and_nan(self) -> None:
        empty = merge_p1_with_ranker(pd.Series([], dtype="string"), np.array([], dtype=int), np.array([], dtype=float))
        self.assertEqual(len(empty), 0)

        single = merge_p1_with_ranker(pd.Series(["r1"]), np.array([1]), np.array([1.0]))
        np.testing.assert_array_equal(single, np.array([1]))

        with_nan = merge_p1_with_ranker(
            pd.Series(["r1", "r1", "r1"]),
            np.array([1, 2, 3]),
            np.array([np.nan, 0.6, 0.4]),
        )
        np.testing.assert_array_equal(with_nan, np.array([2, 1, 3]))


class CausalCircuitPitLossTest(unittest.TestCase):
    @staticmethod
    def _make_race_laps(
        session_key: str,
        in_excess: float,
        out_excess: float,
        pit_status: str = "1",
    ) -> list[dict]:
        rows = []
        base_s = 90.0
        for lap in range(1, 9):
            is_in = lap == 4
            is_out = lap == 5
            dur = base_s + (in_excess if is_in else 0.0) + (out_excess if is_out else 0.0)
            rows.append(
                {
                    "session_key": session_key,
                    "driver_number": "1",
                    "lap": lap,
                    "lap_time_ns": int(dur * 1e9),
                    "pit_in_ns": int(1e9) if is_in else pd.NA,
                    "pit_out_ns": int(1e9) if is_out else pd.NA,
                    "track_status": pit_status if (is_in or is_out) else "1",
                }
            )
        return rows

    def test_pairs_asymmetric_in_and_out_laps_without_doubling(self) -> None:
        races = pd.DataFrame(
            {
                "session_key": ["2023-bahrain-race", "2024-bahrain-race"],
                "year": [2023, 2024],
                "round": [1, 1],
                "circuit_key": [63, 63],
                "circuit": ["Sakhir", "Sakhir"],
            }
        )
        # Realistic asymmetric split: +4s on pit-in lap, +19s on pit-out lap => 23s total (not 38s)
        laps = pd.DataFrame(
            self._make_race_laps("2023-bahrain-race", in_excess=4.0, out_excess=19.0)
            + self._make_race_laps("2024-bahrain-race", in_excess=3.5, out_excess=18.5)
        )
        loss = compute_causal_circuit_pit_loss(races, laps, default_pit_loss_sec=22.0, shrinkage_k=3.0)
        # First visit has no prior -> falls back to default_pit_loss_sec
        self.assertAlmostEqual(float(loss.iloc[0]), 22.0, places=6)
        # Second visit uses 2023's exact 23.0s stop (both circuit mean and global prior = 23.0s)
        self.assertAlmostEqual(float(loss.iloc[1]), 23.0, places=6)

    def test_ignores_neutralized_and_red_flag_stops(self) -> None:
        races = pd.DataFrame(
            {
                "session_key": ["2023-monza-race", "2024-monza-race"],
                "year": [2023, 2024],
                "round": [1, 1],
                "circuit_key": [14, 14],
                "circuit": ["Monza", "Monza"],
            }
        )
        # 2023 stop occurred under Safety Car (status "4") -> must be excluded
        laps = pd.DataFrame(
            self._make_race_laps("2023-monza-race", in_excess=15.0, out_excess=15.0, pit_status="4")
            + self._make_race_laps("2024-monza-race", in_excess=5.0, out_excess=20.0, pit_status="1")
        )
        loss = compute_causal_circuit_pit_loss(races, laps)
        self.assertAlmostEqual(float(loss.iloc[0]), DEFAULT_PIT_LOSS_SEC, places=6)
        self.assertAlmostEqual(float(loss.iloc[1]), DEFAULT_PIT_LOSS_SEC, places=6)


if __name__ == "__main__":
    unittest.main()
