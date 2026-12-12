"""Unit tests for shared ranking and probability post-processing helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.models.common import merge_p1_with_ranker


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


if __name__ == "__main__":
    unittest.main()
