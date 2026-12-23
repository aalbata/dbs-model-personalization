"""Model, severity axis, medication cycle, policies and cost."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin import closedloop as CL  # noqa: E402
from twin.cohort import severity_params  # noqa: E402
from twin.linear import fixed_point_one, rightmost_mode  # noqa: E402
from twin.model import BETA_20HZ, HEALTHY, PARKINSONIAN, inv_sigmoid, sigmoid  # noqa: E402


class SeverityAxis(unittest.TestCase):
    def test_reference_states(self):
        for s, ref in ((-1.0, HEALTHY), (0.0, PARKINSONIAN), (1.0, BETA_20HZ)):
            q = severity_params(s)
            for k in ref:
                self.assertAlmostEqual(float(q[k][0]), ref[k], places=12, msg=f"{k} at s = {s}")

    def test_piecewise_linear(self):
        q = severity_params([-0.5, 0.5])
        for k in HEALTHY:
            self.assertAlmostEqual(float(q[k][0]), 0.5 * (HEALTHY[k] + PARKINSONIAN[k]), places=12)
            self.assertAlmostEqual(float(q[k][1]), 0.5 * (PARKINSONIAN[k] + BETA_20HZ[k]), places=12)


class SteadyStates(unittest.TestCase):
    """Published steady-state rates (s^-1) of the cortex, D1, D2, GPi/SNr, GPe,
    STN, relay nuclei and TRN in the healthy and parkinsonian states."""

    def check(self, params, published):
        for rate, ref in zip(fixed_point_one(params), published):
            self.assertLessEqual(abs(rate - ref) / ref, 0.05)

    def test_healthy(self):
        self.check(HEALTHY, (12, 7.4, 3.5, 69, 48, 28, 14, 28))

    def test_parkinsonian(self):
        self.check(PARKINSONIAN, (12, 2.2, 12, 110, 47, 36, 10, 27))

    def test_stability(self):
        for params, stable in ((HEALTHY, True), (PARKINSONIAN, True), (BETA_20HZ, False)):
            growth, freq = rightmost_mode(params, fixed_point_one(params))
            self.assertEqual(growth < 0, stable)
        self.assertAlmostEqual(freq, 20.0, delta=1.0)

    def test_sigmoid_inverse(self):
        v = np.linspace(-5.0, 30.0, 15)
        q = sigmoid(v, 300.0, 14.0, 3.8)
        np.testing.assert_allclose(inv_sigmoid(q, 300.0, 14.0, 3.8), v, rtol=0, atol=1e-9)


class MedicationCycle(unittest.TestCase):
    def test_levels(self):
        m = CL.medication(np.array([0.0, 20.0, 30.0, 40.0, 75.0, 90.0, 105.0, 120.0]))
        np.testing.assert_allclose(m, [0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)

    def test_range(self):
        m = CL.medication(np.linspace(0.0, 120.0, 2401))
        self.assertTrue(np.all((m >= 0.0) & (m <= 1.0)))


class Policies(unittest.TestCase):
    TC = CL.TC

    def test_continuous(self):
        pol = CL.Continuous(a=np.array([3.0, 4.5]))
        np.testing.assert_allclose(pol.target(np.array([0.2, 5.0]), np.array([0.0, 9.0]), self.TC), [3.0, 4.5])

    def test_single_threshold(self):
        pol = CL.SingleThreshold(thr=1.0, a=5.0, ramp=20.0)
        env = np.array([1.5, 0.5, 1.5, 0.5])
        u = np.array([2.0, 2.0, 4.95, 0.05])
        np.testing.assert_allclose(pol.target(env, u, self.TC), [2.2, 1.8, 5.0, 0.0])

    def test_dual_threshold(self):
        pol = CL.DualThreshold(lo=1.0, gap=0.5, floor=0.4, a_max=5.0, ramp=20.0)
        env = np.array([2.0, 1.2, 0.5, 2.0, 0.5])
        u = np.array([3.0, 3.0, 3.0, 4.9, 2.1])
        np.testing.assert_allclose(pol.target(env, u, self.TC), [3.2, 3.0, 2.8, 5.0, 2.0])

    def test_rate_limit_constant(self):
        self.assertAlmostEqual(CL.R_MAX, 40.0)
        self.assertAlmostEqual(CL.U_MAX, 10.0)

    def test_cost(self):
        out = dict(B=0.3, U=0.4, V=0.2)
        self.assertAlmostEqual(CL.cost(out), 0.3 + 0.5 * 0.4 + 0.05 * 0.2)
        self.assertAlmostEqual(CL.cost(out, lam=1.0), 0.3 + 0.4 + 0.05 * 0.2)


if __name__ == "__main__":
    unittest.main()
