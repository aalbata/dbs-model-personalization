"""Print the deployed outcomes of one cohort as a table, from the shipped
result files (no simulation).

Usage: python examples/summary_table.py [cohort]
cohort: test (default), dev, synth (resampled) or stress (mismatch).

Columns: median cost J, median beta burden B and median normalized mean
squared amplitude U over the virtual patients (each patient's value is the
mean over four evaluation cycles); better, share of patients with a lower
cost than under the population policy of the same family; difference, median
paired cost reduction relative to that population policy with its
participant-cluster bootstrap 95% confidence interval."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL_SEEDS = (777, 7771, 7772, 7773)
LABELS = {"none": "No stimulation", "population": "Population", "fixed": "Fixed amplitude", "twin": "Model-tuned",
          "checked_ind": "Verified", "rule1": "Probe-ratio rule", "rule2": "Calibration-feature rule",
          "refined": "Refined rule"}
ORDER = ["none", "population", "fixed", "twin", "checked_ind", "rule1", "rule2", "refined", "titration_3", "titration_5",
         "direct_5", "direct_10", "direct_20", "direct_40", "direct_60"]
CONTROLS = {"fixed": "fixed_amplitude.csv", "refined": "refined_rule.csv"}
"""Controls with their own result files, in results/<cohort> and results/analysis."""


def label(config):
    if config in LABELS:
        return LABELS[config]
    kind, n = config.split("_")
    return f"{'Titration' if kind == 'titration' else 'Direct'}, {n} trials"


def with_controls(cohort, an, summary, against):
    """Add the controls that have their own result files."""
    if cohort not in ("dev", "test", "synth", "stress"):
        return summary, against
    cols = ["frac_better", "median_diff", "ci_lo", "ci_hi"]
    summary, against = summary[["J_median", "B_median", "U_median"]].copy(), against[cols].copy()
    for method, name in CONTROLS.items():
        x = pd.read_csv(ROOT / "results" / cohort / name)
        x = x[x.seed.isin(EVAL_SEEDS)].groupby("pid")[["J", "B", "U"]].mean().median()
        summary.loc[("continuous", method), :] = [x.J, x.B, x.U]
        c = pd.read_csv(an / name)
        c = c[(c.cohort == cohort) & (c.method == method) & (c.comparator == "population")].iloc[0]
        against.loc[("continuous", method), :] = [c[k] for k in cols]
    return summary, against


def main():
    cohort = sys.argv[1] if len(sys.argv) > 1 else "test"
    an = ROOT / "results" / "analysis"
    summary = pd.read_csv(an / f"{cohort}_summary.csv")
    summary = summary[summary.lam == 0.5].set_index(["family", "config"])
    against = pd.read_csv(an / f"{cohort}_vs_population.csv").set_index(["family", "config"])
    summary, against = with_controls(cohort, an, summary, against)
    print("| Family | Configuration | median J | median B | median U | better | difference [95% CI] |")
    print("|---|---|---|---|---|---|---|")
    for family in ("none", "continuous", "single", "dual"):
        for config in ORDER:
            if (family, config) not in summary.index:
                continue
            s = summary.loc[(family, config)]
            cells = [family, label(config), f"{s.J_median:.3f}", f"{s.B_median:.3f}", f"{s.U_median:.3f}", "", ""]
            if (family, config) in against.index:
                a = against.loc[(family, config)]
                cells[5] = f"{int(np.floor(100 * a.frac_better + 0.5))}%"
                cells[6] = f"{a.median_diff:.3f} [{a.ci_lo:.3f}, {a.ci_hi:.3f}]"
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
