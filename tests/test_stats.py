"""Paired and participant-level statistics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin.stats import (cluster_bootstrap_ci, clustered_compare, holm, largest,  # noqa: E402
                        mean_without_largest, participant, rank_biserial)


class Holm(unittest.TestCase):
    def test_known_values(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_capped_and_monotone(self):
        p = np.array([0.5, 0.2, 0.9, 0.001])
        adj = holm(p)
        self.assertTrue(np.all(adj <= 1.0))
        self.assertTrue(np.all(adj >= p))
        self.assertTrue(np.all(np.diff(adj[np.argsort(p)]) >= 0))


class EffectSize(unittest.TestCase):
    def test_extremes(self):
        self.assertEqual(rank_biserial([1.0, 2.0, 3.0]), 1.0)
        self.assertEqual(rank_biserial([-1.0, -2.0, -3.0]), -1.0)
        self.assertEqual(rank_biserial([-1.0, 1.0]), 0.0)

    def test_zeros_dropped(self):
        self.assertEqual(rank_biserial([0.0, 0.0, 2.0]), 1.0)
        self.assertEqual(rank_biserial([0.0, 0.0]), 0.0)


class LargestDifferences(unittest.TestCase):
    def test_magnitude_and_ties(self):
        d = [1.0, -9.0, 2.0, 5.0, -2.0]
        self.assertEqual(list(largest(d, 3)), [1, 3, 2])
        self.assertEqual(mean_without_largest(d, 3), -0.5)

    def test_input_unchanged(self):
        d = np.array([3.0, -1.0, 0.5, 0.25, 8.0, -6.0, 0.75])
        copy = d.copy()
        self.assertEqual(mean_without_largest(d), 0.375)
        np.testing.assert_array_equal(d, copy)


class Clusters(unittest.TestCase):
    def test_participant_label(self):
        self.assertEqual(participant("sub-0cGdk9_L"), "sub-0cGdk9")
        self.assertEqual(participant("M01_LASTN"), "M01")

    def test_bootstrap_reproducible_and_ordered(self):
        rng = np.random.default_rng(1)
        d = rng.normal(0.2, 1.0, 60)
        groups = np.repeat(np.arange(20), 3)
        a = cluster_bootstrap_ci(d, groups, n_boot=500)
        b = cluster_bootstrap_ci(d, groups, n_boot=500)
        self.assertEqual(a, b)
        self.assertLess(a[0], a[1])
        self.assertLessEqual(a[0], float(np.median(d)))
        self.assertGreaterEqual(a[1], float(np.median(d)))

    def test_clusters_widen_the_interval(self):
        rng = np.random.default_rng(2)
        centers = rng.normal(0.0, 1.0, 15)
        d = np.repeat(centers, 8) + rng.normal(0.0, 0.05, 120)
        clustered = cluster_bootstrap_ci(d, np.repeat(np.arange(15), 8), n_boot=800)
        independent = cluster_bootstrap_ci(d, np.arange(120), n_boot=800)
        self.assertGreater(clustered[1] - clustered[0], independent[1] - independent[0])

    def test_comparison(self):
        a = np.linspace(1.0, 2.0, 24)
        b = a + np.linspace(0.05, 0.5, 24)
        r = clustered_compare(a, b, np.repeat(np.arange(12), 2), n_boot=200)
        self.assertEqual((r["n"], r["n_clusters"]), (24, 12))
        self.assertEqual((r["frac_better"], r["frac_worse"]), (1.0, 0.0))
        self.assertLess(r["p"], 0.001)
        self.assertEqual(r["r_rb"], 1.0)
        self.assertAlmostEqual(r["median_diff"], float(np.median(b - a)))


if __name__ == "__main__":
    unittest.main()
