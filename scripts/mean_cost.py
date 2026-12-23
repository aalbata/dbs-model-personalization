"""Mean paired difference in cost between the population policy and the
model-tuned and verified policies, and between the calibration-feature rule and
the model-tuned policy.

The main analysis reports medians of the paired differences and shares of
patients. The mean also reflects how much the cost of the most affected
patients changes. For every cohort and policy family the table gives the
cohort mean of the cost of each policy, the mean paired difference (population
minus configuration, positive values favor the configuration) with its
participant-cluster bootstrap 95% CI, the difference in percent of the mean
cost of the population policy, and the mean difference without the five
patients with the largest absolute differences. A second table gives the same
statistics for the calibration-feature rule against the model-tuned policy of
each family (rule minus model-tuned policy, positive values favor the
model-tuned policy).
Usage: python scripts/mean_cost.py
Writes results/analysis/mean_cost.csv and mean_cost_rule.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.stats import cluster_bootstrap_ci, mean_without_largest, participant  # noqa: E402

RES = ROOT / "results"
COHORTS = ("test", "synth", "stress", "dev")
FAMILIES = ("continuous", "single", "dual")
METHODS = ("twin", "checked_ind")


def main():
    rows, against_rule = [], []
    for cohort in COHORTS:
        pt = pd.read_csv(RES / cohort / "patients.csv")
        groups = pt.source.map(participant).values
        ev = pd.read_csv(RES / cohort / "evaluation.csv")
        ev = ev[np.isclose(ev.lam, 0.5)]

        def cost(family, method):
            x = ev[(ev.family == family) & (ev.method == method)].groupby("pid").J.mean().reindex(pt.pid).values
            assert np.isfinite(x).all(), (cohort, family, method)
            return x

        rule = cost("continuous", "rule2")
        for family in FAMILIES:
            J = {m: cost(family, m) for m in ("population",) + METHODS}
            for m in METHODS:
                d = J["population"] - J[m]
                lo, hi = cluster_bootstrap_ci(d, groups, fn=np.mean)
                rows.append(dict(cohort=cohort, family=family, method=m, n=len(d), mean_population=J["population"].mean(),
                                 mean_config=J[m].mean(), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                 percent=100 * d.mean() / J["population"].mean(), mean_diff_without_largest=mean_without_largest(d)))
            d = rule - J["twin"]
            lo, hi = cluster_bootstrap_ci(d, groups, fn=np.mean)
            against_rule.append(dict(cohort=cohort, family=family, n=len(d), mean_rule=rule.mean(), mean_twin=J["twin"].mean(),
                                     mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                     mean_diff_without_largest=mean_without_largest(d)))
    pd.set_option("display.width", 200)
    for name, table in (("mean_cost", pd.DataFrame(rows)), ("mean_cost_rule", pd.DataFrame(against_rule))):
        table.to_csv(RES / "analysis" / f"{name}.csv", index=False, lineterminator="\n")
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
