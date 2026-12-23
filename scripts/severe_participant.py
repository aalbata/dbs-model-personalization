"""Influence of the most severely affected participant on the mean costs.

The mean paired differences come mainly from a few severely affected patients.
In the development, resampled and mismatch cohorts these patients derive from
the hemispheres of few participants. This analysis repeats the mean paired
differences of the main comparisons without the patients of one participant,
the one with the highest off-medication severity in the cohort.

Each row of the first table is one comparison in one cohort: the mean of the
cost of the comparator minus that of the policy (positive values favor the
policy) for all patients and without this participant, each with its
participant-cluster bootstrap 95% CI, the same differences in percent of the
mean cost of the comparator, the number of patients of the participant
(n_excluded), their lowest severity (s_off_excluded_min) and the highest
severity of the other patients (s_off_others_max). The dual-threshold policies
carry the label _dual; rule2 is the calibration-feature rule, refined its
version of refined_rule.py. The second table gives the mean and the median cost
of the development cohort at the constant amplitudes of fixed_amplitude.py with
and without this participant.
Usage: python scripts/severe_participant.py
Writes results/analysis/severe_participant.csv and
results/analysis/severe_participant_grid.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from refined_rule import COHORTS, RES, costs, patients  # noqa: E402
from twin.stats import cluster_bootstrap_ci, participant  # noqa: E402

COMPARISONS = (("twin", "population"), ("twin_dual", "population_dual"), ("fixed", "population"), ("twin", "fixed"),
               ("rule2", "population"), ("twin", "rule2"), ("twin_dual", "rule2"), ("refined", "population"),
               ("twin", "refined"), ("twin_dual", "refined"))


def excluded(pt):
    """Patients of the participant with the highest off-medication severity."""
    person = pt.source.map(participant)
    return (person == person[pt.s_off.idxmax()]).values


def main():
    rows = []
    for cohort in COHORTS:
        pt = patients(cohort)
        groups, out = pt.source.map(participant).values, excluded(pt)
        J = costs(cohort)[0]
        for a, b in COMPARISONS:
            d = (J[b] - J[a]).values
            r = dict(cohort=cohort, method=a, comparator=b, n=len(d), n_excluded=int(out.sum()),
                     s_off_excluded_min=float(pt.s_off[out].min()), s_off_others_max=float(pt.s_off[~out].max()))
            for label, s in (("all", np.ones(len(d), bool)), ("without", ~out)):
                lo, hi = cluster_bootstrap_ci(d[s], groups[s], fn=np.mean)
                r |= {f"mean_diff_{label}": float(d[s].mean()), f"lo_{label}": lo, f"hi_{label}": hi,
                      f"percent_{label}": float(100 * d[s].mean() / J[b].values[s].mean())}
            rows.append(r)
    pt = patients("dev").set_index("pid")
    grid = pd.read_csv(RES / "dev" / "fixed_amplitude_grid.csv").pivot(index="pid", columns="amplitude", values="J").loc[pt.index]
    out = excluded(pt)
    curves = pd.concat([pd.DataFrame(dict(patients=label, n=int(s.sum()), amplitude=grid.columns, J_mean=grid[s].mean().values,
                                          J_median=grid[s].median().values))
                        for label, s in (("all", np.ones(len(pt), bool)), ("without", ~out))])
    df = pd.DataFrame(rows)
    df.to_csv(RES / "analysis" / "severe_participant.csv", index=False, lineterminator="\n")
    curves.to_csv(RES / "analysis" / "severe_participant_grid.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    print(curves.pivot(index="amplitude", columns="patients", values=["J_mean", "J_median"]).round(4).to_string())


if __name__ == "__main__":
    main()
