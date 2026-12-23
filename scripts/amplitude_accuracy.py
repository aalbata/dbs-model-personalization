"""How close the amplitude chosen for a patient comes to the amplitude that
direct optimization on that patient found.

Amplitude of a deployed configuration: the root-mean-square amplitude
U_MAX sqrt(U) of each patient, with U averaged over the evaluation cycles.
Reference: direct optimization with the largest number of patient trials, 20
in the continuous family (test cohort) and 60 in the dual-threshold family
(test, resampled and mismatch cohorts). The amplitude error of a configuration
is the absolute difference between its amplitude and the reference amplitude.

For each cohort and family the table gives the median amplitude error of each
configuration, its mean signed difference from the reference and the Spearman
correlation with it, and compares the error of the model-tuned policy with
that of the population policy, the fixed amplitude, the calibration-feature
rule and titration with three trials (share of patients for whom the
model-tuned amplitude was closer, median difference in mV with its
participant-cluster bootstrap 95% CI, participant-level Wilcoxon p-value, Holm
correction within the cohort and family). The rule, titration and the fixed
amplitude set a constant amplitude and are the same in both families.
Usage: python scripts/amplitude_accuracy.py
Writes results/analysis/amplitude_accuracy.csv and
results/analysis/amplitude_accuracy_patients.csv (amplitudes per patient)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.closedloop import U_MAX  # noqa: E402
from twin.stats import clustered_compare, holm, participant  # noqa: E402

RES = ROOT / "results"
EVAL_SEEDS = (777, 7771, 7772, 7773)
REF = {"continuous": 20, "dual": 60}
COHORTS = ("test", "synth", "stress")
CONFIGS = (("population", None, "population", 0), ("fixed", None, None, 0), ("twin", None, "twin", 0),
           ("checked_ind", None, "checked_ind", 0), ("rule2", "continuous", "rule2", 0),
           ("titration_3", "continuous", "titration", 3), ("titration_5", "continuous", "titration", 5))
"""Label, policy family (None for the family under study), method and budget in evaluation.csv."""
COMPARED = ("population", "fixed", "rule2", "titration_3")


def rms(ev, family, method, budget, pid):
    x = ev[(ev.family == family) & (ev.method == method) & (ev.budget == budget) & np.isclose(ev.lam, 0.5)]
    return U_MAX * np.sqrt(x.groupby("pid").U.mean()).reindex(pid)


def main():
    rows, patients = [], []
    for cohort in COHORTS:
        pt = pd.read_csv(RES / cohort / "patients.csv")
        groups = pt.source.map(participant).values
        ev = pd.read_csv(RES / cohort / "evaluation.csv")
        ev["budget"] = ev.budget.fillna(0).astype(int)
        fx = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
        fixed = U_MAX * np.sqrt(fx[fx.seed.isin(EVAL_SEEDS)].groupby("pid").U.mean()).reindex(pt.pid)
        for family, budget in REF.items():
            ref = rms(ev, family, "direct", budget, pt.pid)
            if ref.isna().any():
                continue
            amp = {lab: fixed if meth is None else rms(ev, fam or family, meth, b, pt.pid)
                   for lab, fam, meth, b in CONFIGS}
            err = {k: np.abs(a.values - ref.values) for k, a in amp.items()}
            res = {k: clustered_compare(err["twin"], err[k], groups) for k in COMPARED}
            p_holm = dict(zip(COMPARED, holm(np.array([res[k]["p"] for k in COMPARED]))))
            for k, a in amp.items():
                varies = np.ptp(a.values) > 1e-6
                r = dict(cohort=cohort, family=family, reference_trials=budget, config=k, n=len(pt),
                         amplitude_median=float(a.median()), error_median=float(np.median(err[k])),
                         signed_mean=float(np.mean(a.values - ref.values)),
                         rho=float(spearmanr(a.values, ref.values)[0]) if varies else np.nan)
                if k in res:
                    c = res[k]
                    r.update(model_closer=c["frac_better"], error_diff_median=c["median_diff"], ci_lo=c["ci_lo"],
                             ci_hi=c["ci_hi"], p=c["p"], p_holm=p_holm[k])
                rows.append(r)
            patients.append(pd.DataFrame(dict(cohort=cohort, family=family, pid=pt.pid, s_off=pt.s_off, reference=ref.values,
                                              **{k: a.values for k, a in amp.items()})))
    out = RES / "analysis"
    df = pd.DataFrame(rows)
    df.to_csv(out / "amplitude_accuracy.csv", index=False, lineterminator="\n")
    pd.concat(patients).to_csv(out / "amplitude_accuracy_patients.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
