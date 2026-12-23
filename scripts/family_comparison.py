"""Threshold policies against constant amplitudes.

The main analysis compares every configuration with the population policy of
its own family. This script compares the families with each other. For every
cohort, the cost of the single-threshold and of the dual-threshold policy is
compared with the cost of the constant amplitude obtained in the same way, as
population policy, by tuning on the individualized model and, in the test
cohort, by direct optimization with the largest number of patient trials of
each family. The threshold population policies are also compared with the
fixed amplitude, which is lower than the constant amplitude of the population
policy. Differences are constant amplitude minus threshold policy, so
positive values favor the threshold policy. The median and the mean have
participant-cluster bootstrap 95% CIs, the Wilcoxon signed-rank test uses
participant means, and the p values are adjusted by the Holm procedure over
the comparisons of a cohort.
Usage: python scripts/family_comparison.py
Writes results/analysis/family_comparison.csv."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.stats import cluster_bootstrap_ci, clustered_compare, holm, participant  # noqa: E402

RES = ROOT / "results"
COHORTS = ("test", "synth", "stress", "dev")
THRESHOLD = ("single", "dual")
EVAL_SEEDS = (777, 7771, 7772, 7773)


def compare(cohort):
    pt = pd.read_csv(RES / cohort / "patients.csv")
    groups = pt.source.map(participant).values
    ev = pd.read_csv(RES / cohort / "evaluation.csv")
    ev = ev[np.isclose(ev.lam, 0.5)]
    fixed = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
    fixed = fixed[fixed.seed.isin(EVAL_SEEDS)]

    def cost(x):
        x = x.groupby("pid").J.mean().reindex(pt.pid).values
        assert np.isfinite(x).all(), cohort
        return x

    def policy(family, method):
        """Cost per patient and number of patient trials, the largest number for direct optimization."""
        x = ev[(ev.family == family) & (ev.method == method)]
        trials = int(x.budget.max())
        return cost(x[x.budget == trials]), trials

    pairs = [("population", "population"), ("population", "fixed"), ("twin", "twin")]
    if ev[ev.method == "direct"].family.nunique() == 3:
        pairs.append(("direct", "direct"))
    rows = []
    for method, comparator in pairs:
        constant, n_constant = (cost(fixed), 0) if comparator == "fixed" else policy("continuous", comparator)
        for family in THRESHOLD:
            threshold, n_threshold = policy(family, method)
            r = clustered_compare(threshold, constant, groups)
            lo, hi = cluster_bootstrap_ci(constant - threshold, groups, fn=np.mean)
            rows.append(dict(cohort=cohort, family=family, method=method, comparator=comparator, trials=n_threshold,
                             trials_comparator=n_constant, n=r["n"], frac_better=r["frac_better"], frac_worse=r["frac_worse"],
                             median_diff=r["median_diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], mean_diff=r["mean_diff"],
                             mean_lo=lo, mean_hi=hi, p=r["p"]))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def main():
    with ProcessPoolExecutor(len(COHORTS)) as ex:
        out = pd.concat(list(ex.map(compare, COHORTS)), ignore_index=True)
    out.to_csv(RES / "analysis" / "family_comparison.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
