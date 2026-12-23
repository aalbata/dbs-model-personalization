"""Consistency of the shipped result files with the statistics derived from them."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import rules  # noqa: E402
from twin.stats import participant  # noqa: E402

RES = ROOT / "results"
SIZES = {"dev": (40, 20), "test": (34, 21), "synth": (400, 20), "stress": (200, 20)}


class Cohorts(unittest.TestCase):
    def test_sizes(self):
        for cohort, (n, n_part) in SIZES.items():
            pt = pd.read_csv(RES / cohort / "patients.csv")
            self.assertEqual(len(pt), n)
            self.assertEqual(pt.source.map(participant).nunique(), n_part)

    def test_four_evaluation_cycles(self):
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            n_seed = ev.groupby(["pid", "family", "method", "budget", "lam"]).seed.nunique()
            self.assertTrue((n_seed == 4).all())

    def test_cost_definition(self):
        ev = pd.read_csv(RES / "test" / "evaluation.csv")
        np.testing.assert_allclose(ev.J, ev.B + ev.lam * ev.U + 0.05 * ev.V, rtol=0, atol=1e-12)


class Statistics(unittest.TestCase):
    def paired(self, cohort, family):
        ev = pd.read_csv(RES / cohort / "evaluation.csv")
        ev = ev[(ev.family == family) & (ev.lam == 0.5)]
        cost = ev.groupby(["method", "budget", "pid"]).J.mean()
        return cost.loc[("population", 0)] - cost.loc[("twin", 0)]

    def test_model_tuned_against_population(self):
        for cohort in ("test", "synth", "stress"):
            vp = pd.read_csv(RES / "analysis" / f"{cohort}_vs_population.csv")
            for family in ("continuous", "dual"):
                d = self.paired(cohort, family)
                row = vp[(vp.family == family) & (vp.config == "twin")].iloc[0]
                self.assertAlmostEqual(float(np.mean(d > 0)), row.frac_better, places=12)
                self.assertAlmostEqual(float(np.median(d)), row.median_diff, places=12)

    def test_mean_cost(self):
        table = pd.read_csv(RES / "analysis" / "mean_cost.csv").set_index(["cohort", "family", "method"])
        for cohort in SIZES:
            for family in ("continuous", "single", "dual"):
                row = table.loc[(cohort, family, "twin")]
                self.assertAlmostEqual(float(self.paired(cohort, family).mean()), row.mean_diff, places=12)
                self.assertTrue(row.ci_lo < row.mean_diff < row.ci_hi)

    def test_mean_cost_against_the_rule(self):
        table = pd.read_csv(RES / "analysis" / "mean_cost_rule.csv").set_index(["cohort", "family"])
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            ev = ev[(ev.lam == 0.5) & (ev.budget == 0)]
            cost = ev.groupby(["family", "method", "pid"]).J.mean()
            rule = cost.loc[("continuous", "rule2")]
            for family in ("continuous", "single", "dual"):
                row, tuned = table.loc[(cohort, family)], cost.loc[(family, "twin")]
                self.assertAlmostEqual(float((rule - tuned).mean()), row.mean_diff, places=12)
                self.assertAlmostEqual(float(rule.mean() - tuned.mean()), row.mean_rule - row.mean_twin, places=12)
                self.assertTrue(row.ci_lo < row.mean_diff < row.ci_hi)

    def test_threshold_policies_against_constant_amplitudes(self):
        table = pd.read_csv(RES / "analysis" / "family_comparison.csv").set_index(["cohort", "family", "method", "comparator"])
        self.assertEqual(len(table), 26)
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            ev = ev[(ev.lam == 0.5) & (ev.budget == 0)]
            cost = ev.groupby(["family", "method", "pid"]).J.mean()
            fixed = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
            fixed = fixed[fixed.seed.isin(ev.seed.unique())].groupby("pid").J.mean()
            for family in ("single", "dual"):
                for method, comparator, constant in (("population", "population", cost.loc[("continuous", "population")]),
                                                     ("population", "fixed", fixed), ("twin", "twin", cost.loc[("continuous", "twin")])):
                    row, d = table.loc[(cohort, family, method, comparator)], constant - cost.loc[(family, method)]
                    self.assertEqual(row.n, len(d))
                    self.assertAlmostEqual(row.frac_better, np.mean(d > 0), places=12)
                    self.assertAlmostEqual(row.frac_worse, np.mean(d < 0), places=12)
                    self.assertAlmostEqual(float(d.median()), row.median_diff, places=12)
                    self.assertAlmostEqual(float(d.mean()), row.mean_diff, places=12)
                    self.assertTrue(row.mean_lo < row.mean_diff < row.mean_hi)

    def test_policies_against_no_stimulation(self):
        table = pd.read_csv(RES / "analysis" / "no_stimulation.csv").set_index(["cohort", "family", "method", "trials"])
        cases = pd.read_csv(RES / "analysis" / "no_stimulation_cases.csv")
        self.assertEqual(table.n_worse.sum(), len(cases))
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            ev = ev[ev.lam == 0.5]
            controls = pd.concat([pd.read_csv(RES / cohort / f"{name}.csv") for name in ("fixed_amplitude", "refined_rule")])
            controls = controls[controls.seed.isin(ev.seed.unique())]
            cost = pd.concat([ev, controls]).groupby(["family", "method", "budget", "pid"]).J.mean()
            off = cost.loc[("none", "none", 0)]
            for key, row in table.loc[cohort].iterrows():
                excess = cost.loc[key] - off
                self.assertEqual(len(excess), row.n)
                self.assertEqual(int((excess > 0.05).sum()), row.n_worse)
                self.assertAlmostEqual(excess.max(), row.largest, places=12)
                self.assertEqual(excess.idxmax(), row.pid_largest)

    def test_reported_shares(self):
        vals = json.loads((RES / "analysis" / "reported_values.json").read_text(encoding="utf-8"))
        share = lambda d: f"{int(np.floor(100 * np.mean(d > 0) + 0.5))}"
        self.assertEqual(vals["T_CONT_BETTER"], share(self.paired("test", "continuous")))
        self.assertEqual(vals["T_DUAL_BETTER"], share(self.paired("test", "dual")))


class FixedAmplitude(unittest.TestCase):
    """Control with one lower amplitude for every patient."""

    def setUp(self):
        self.a = json.loads((RES / "dev" / "policy_fixed_continuous.json").read_text())["params"]["a"]

    def test_chosen_on_the_development_cohort(self):
        grid = pd.read_csv(RES / "dev" / "fixed_amplitude_grid.csv")
        self.assertTrue((grid.groupby("amplitude").pid.nunique() == SIZES["dev"][0]).all())
        np.testing.assert_allclose(grid.J, grid.B + 0.5 * grid.U + 0.05 * grid.V, rtol=0, atol=1e-12)
        self.assertEqual(grid.groupby("amplitude").J.median().idxmin(), self.a)

    def test_deployment(self):
        for cohort, (n, _) in SIZES.items():
            d = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
            self.assertEqual(len(d), 5 * n)
            self.assertTrue((d.groupby("pid").seed.nunique() == 5).all())
            np.testing.assert_allclose(d.J, d.B + d.lam * d.U + 0.05 * d.V, rtol=0, atol=1e-12)
            np.testing.assert_allclose(d.U, (self.a / 10) ** 2, rtol=0, atol=1e-9)

    def test_comparison_with_the_model_tuned_policy(self):
        table = pd.read_csv(RES / "analysis" / "fixed_amplitude.csv")
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            ev = ev[(ev.family == "continuous") & (ev.lam == 0.5) & (ev.method == "twin")]
            fx = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
            fx = fx[fx.seed.isin(ev.seed.unique())]
            d = fx.groupby("pid").J.mean() - ev.groupby("pid").J.mean()
            r = table[(table.cohort == cohort) & (table.method == "twin") & (table.comparator == "fixed")].iloc[0]
            self.assertAlmostEqual(float(np.mean(d > 0)), r.frac_better, places=12)
            self.assertAlmostEqual(float(np.median(d)), r.median_diff, places=12)
            self.assertAlmostEqual(float(np.mean(d)), r.mean_diff, places=12)
            rest = d.reindex(d.abs().sort_values(ascending=False, kind="stable").index[5:])
            self.assertAlmostEqual(float(rest.mean()), r.mean_diff_without_largest, places=12)


class RefinedRule(unittest.TestCase):
    """Calibration-feature rule with refined coefficients."""

    def setUp(self):
        self.rule = json.loads((RES / "dev" / "rule_rule2_refined.json").read_text())

    def amplitude(self, cohort, params):
        cal = pd.read_csv(RES / cohort / "calibration.csv").set_index("pid")
        return pd.Series(rules.amplitude("rule2", params, cal, self.rule["standardization"]), index=cal.index)

    def test_tuned_on_the_development_cohort(self):
        grid = pd.read_csv(RES / "dev" / "fixed_amplitude_grid.csv").pivot(index="pid", columns="amplitude", values="J")
        ev = pd.read_csv(RES / "dev" / "evaluation.csv")
        off = ev[ev.family == "none"].groupby("pid").J.mean()
        x = np.concatenate([[0.0], grid.columns.values])
        mean_cost = lambda a: np.mean([np.interp(a[k], x, np.concatenate([[off[k]], grid.loc[k].values])) for k in grid.index])
        first = json.loads((RES / "dev" / "rule_rule2.json").read_text())
        self.assertAlmostEqual(mean_cost(self.amplitude("dev", self.rule["params"])), self.rule["mean_cost"], places=12)
        self.assertAlmostEqual(mean_cost(self.amplitude("dev", first["params"])), self.rule["mean_cost_first"], places=12)
        for name, value in self.rule["params"].items():
            for step in (-0.05, 0.05):
                near = dict(self.rule["params"], **{name: value + step})
                self.assertGreater(mean_cost(self.amplitude("dev", near)), self.rule["mean_cost"] - 1e-4)

    def test_deployment(self):
        for cohort, (n, _) in SIZES.items():
            d = pd.read_csv(RES / cohort / "refined_rule.csv")
            self.assertEqual(len(d), 5 * n)
            np.testing.assert_allclose(d.J, d.B + d.lam * d.U + 0.05 * d.V, rtol=0, atol=1e-12)
            a = self.amplitude(cohort, self.rule["params"])
            np.testing.assert_allclose(d.U, (a.loc[d.pid].values / 10) ** 2, rtol=0, atol=1e-9)

    def test_comparisons(self):
        table = pd.read_csv(RES / "analysis" / "refined_rule.csv").set_index(["cohort", "method", "comparator"])
        single = pd.read_csv(RES / "analysis" / "severe_participant.csv").set_index(["cohort", "method", "comparator"])
        for cohort in SIZES:
            ev = pd.read_csv(RES / cohort / "evaluation.csv")
            ev = ev[(ev.lam == 0.5) & (ev.budget == 0)]
            cost = ev.groupby(["family", "method", "pid"]).J.mean()
            d = pd.read_csv(RES / cohort / "refined_rule.csv")
            rule = d[d.seed.isin(ev.seed.unique())].groupby("pid").J.mean()
            pairs = {("refined", "population"): cost.loc[("continuous", "population")] - rule,
                     ("refined", "rule2"): cost.loc[("continuous", "rule2")] - rule,
                     ("twin", "refined"): rule - cost.loc[("continuous", "twin")],
                     ("twin_dual", "refined"): rule - cost.loc[("dual", "twin")]}
            for key, diff in pairs.items():
                r = table.loc[(cohort, *key)]
                self.assertAlmostEqual(float(np.mean(diff > 0)), r.frac_better, places=12)
                self.assertAlmostEqual(float(np.median(diff)), r.median_diff, places=12)
                self.assertAlmostEqual(float(diff.mean()), r.mean_diff, places=12)
            pt = pd.read_csv(RES / cohort / "patients.csv").set_index("pid")
            person = pt.source.str.rsplit("_", n=1).str[0]
            others = person.index[person != person[pt.s_off.idxmax()]]
            for key in (("refined", "population"), ("twin", "refined")):
                r = single.loc[(cohort, *key)]
                self.assertEqual(r.n_excluded, len(pt) - len(others))
                self.assertAlmostEqual(float(pairs[key].mean()), r.mean_diff_all, places=12)
                self.assertAlmostEqual(float(pairs[key].loc[others].mean()), r.mean_diff_without, places=12)


if __name__ == "__main__":
    unittest.main()
