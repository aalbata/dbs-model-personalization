"""Policies against no stimulation.

The main analysis compares every configuration with the population policy,
which does not show whether a patient would have been better without any
stimulation. For every cohort and configuration this script counts the
patients whose cost exceeds their cost without stimulation by more than the
margin of a failure (0.05), counts among them those whose beta burden alone
rose by more than this margin, and gives the largest difference of the costs
with the patient in whom it occurred. A negative largest difference means that
every patient had a lower cost than without stimulation. A second file lists
the counted patients with the root-mean-square amplitude and the mean rate of
change of the amplitude.
Usage: python scripts/no_stimulation.py
Writes results/analysis/no_stimulation.csv and no_stimulation_cases.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.closedloop import R_MAX, U_MAX  # noqa: E402

RES = ROOT / "results"
COHORTS = ("test", "synth", "stress", "dev")
EVAL_SEEDS = (777, 7771, 7772, 7773)
MARGIN = 0.05
CONFIGS = {"continuous": (("population", 0), ("fixed", 0), ("twin", 0), ("checked_ind", 0), ("rule1", 0), ("rule2", 0),
                          ("rule2_refined", 0),
                          ("titration", 3), ("titration", 5), ("direct", 5), ("direct", 10), ("direct", 20),
                          ("twinrest", 0), ("twin_opt1", 0), ("twin_opt2", 0)),
           "single": (("population", 0), ("twin", 0), ("checked_ind", 0), ("direct", 10), ("direct", 20), ("direct", 40)),
           "dual": (("population", 0), ("twin", 0), ("checked_ind", 0), ("direct", 10), ("direct", 20), ("direct", 40),
                    ("direct", 60), ("twinrest", 0), ("twin_opt1", 0), ("twin_opt2", 0))}


def compare(cohort):
    pt = pd.read_csv(RES / cohort / "patients.csv").set_index("pid")
    ev = pd.concat([pd.read_csv(RES / cohort / name) for name in ("evaluation.csv", "fixed_amplitude.csv", "refined_rule.csv")])
    ev = ev[np.isclose(ev.lam, 0.5) & ev.seed.isin(EVAL_SEEDS)]
    mean = ev.groupby(["family", "method", "budget", "pid"])[["J", "B", "U", "V"]].mean()
    off = mean.loc[("none", "none", 0)].reindex(pt.index)
    rows, cases = [], []
    for family, method, trials in ((f, *c) for f, configs in CONFIGS.items() for c in configs):
        if (family, method, trials) not in mean.index.droplevel("pid"):
            continue
        policy = mean.loc[(family, method, trials)].reindex(pt.index)
        excess = policy.J - off.J
        assert excess.notna().all(), (cohort, family, method)
        worse = excess > MARGIN
        raised = policy.B - off.B > MARGIN
        config = dict(cohort=cohort, family=family, method=method, trials=trials)
        rows.append(dict(config, n=len(pt), n_worse=int(worse.sum()), n_burden=int((worse & raised).sum()),
                         largest=excess.max(), pid_largest=excess.idxmax()))
        cases += [dict(config, pid=i, s_off=pt.s_off[i], J_off=off.J[i], J=policy.J[i], excess=excess[i], B_off=off.B[i],
                       B=policy.B[i], amplitude=U_MAX * np.sqrt(policy.U[i]), rate=R_MAX * policy.V[i])
                  for i in pt.index[worse]]
    return rows, cases


def main():
    parts = [compare(cohort) for cohort in COHORTS]
    out = pd.DataFrame([r for rows, _ in parts for r in rows])
    cases = pd.DataFrame([r for _, rows in parts for r in rows])
    out.to_csv(RES / "analysis" / "no_stimulation.csv", index=False, lineterminator="\n")
    cases.to_csv(RES / "analysis" / "no_stimulation_cases.csv", index=False, lineterminator="\n")
    print(out.round(3).to_string(index=False))
    print(f"{len(cases)} cases, {int((cases.B - cases.B_off > MARGIN).sum())} of them with a raised beta burden")


if __name__ == "__main__":
    main()
