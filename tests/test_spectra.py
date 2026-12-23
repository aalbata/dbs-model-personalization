"""Spectral features: aperiodic fit and beta peak."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin.spectra import features, psd, residual_db  # noqa: E402


def synthetic(peak_hz, peak_db, exponent):
    f = np.arange(0.0, 250.5, 0.5)
    base = np.maximum(f, 0.5) ** (-exponent)
    bump = (10 ** (peak_db / 10) - 1) * np.exp(-0.5 * ((f - peak_hz) / 1.5) ** 2)
    return f, base * (1 + bump)


class BetaPeak(unittest.TestCase):
    def test_recovers_peak_and_exponent(self):
        for peak_hz, peak_db, exponent in ((20.0, 6.0, 1.5), (14.5, 3.0, 1.0), (28.0, 12.0, 2.0)):
            f, P = synthetic(peak_hz, peak_db, exponent)
            ft = features(f, P)[0]
            self.assertAlmostEqual(ft["peak_hz"], peak_hz, delta=0.01)
            self.assertAlmostEqual(ft["peak_db"], peak_db, delta=0.05)
            self.assertAlmostEqual(ft["exponent"], exponent, delta=0.01)

    def test_peak_limited_to_search_band(self):
        f, P = synthetic(40.0, 10.0, 1.5)
        ft = features(f, P)[0]
        self.assertGreaterEqual(ft["peak_hz"], 12.0)
        self.assertLessEqual(ft["peak_hz"], 35.0)

    def test_residual_matches_features(self):
        f, P = synthetic(22.0, 8.0, 1.7)
        keep = f > 0
        res = residual_db(f[keep], P[keep])
        band = (f[keep] >= 12) & (f[keep] <= 35)
        self.assertAlmostEqual(float(res[band].max()), features(f, P)[0]["peak_db"], delta=1e-9)

    def test_welch_resolution(self):
        rng = np.random.default_rng(0)
        f, P = psd(rng.standard_normal(20000), 1000.0)
        self.assertAlmostEqual(f[1] - f[0], 0.5)
        self.assertEqual(P.shape, f.shape)


if __name__ == "__main__":
    unittest.main()
