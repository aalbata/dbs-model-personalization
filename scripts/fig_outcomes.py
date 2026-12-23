"""Figure: deployed cost of each configuration relative to the population
policy of its family. For the test, resampled and mismatch cohorts (panels),
median of the per-patient paired differences (population minus
configuration; positive values favor the configuration) with the
participant-cluster bootstrap 95% CI. Rows are grouped by policy family and
ordered by the number of patient trials each configuration needs, which is
written next to its name. The two columns to the right of each panel give
the median paired difference and the share of patients with a lower cost
than under the population policy. Amplitude titration, the calibration rules
(the refined rule from scripts/refined_rule.py) and the fixed amplitude
(scripts/fixed_amplitude.py) set a constant amplitude and are compared with
the continuous population policy. Medians outside the axis range are drawn as
arrow heads at its edge. Shares are rounded to the nearest percent, halves up.
Usage: python scripts/fig_outcomes.py  (writes figures/fig_outcomes.pdf/.png
and figures/fig_outcomes_labels.json)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import plotstyle as PS  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

COHORTS = ("test", "synth", "stress")
ROWS = [
    ("continuous", "twin", "Model-tuned", 0, "twin"),
    ("continuous", "fixed", "Fixed {a:g} mV", 0, "fixed"),
    ("continuous", "rule1", "Probe-ratio rule", 0, "rule1"),
    ("continuous", "rule2", "Calibration-feature rule", 0, "rule2"),
    ("continuous", "refined", "Refined rule", 0, "refined"),
    ("continuous", "checked_ind", "Verified", 2, "checked"),
    ("continuous", "titration_3", "Titration", 3, "titration"),
    ("continuous", "titration_5", "Titration", 5, "titration"),
    ("continuous", "direct_5", "Direct optimization", 5, "direct"),
    ("continuous", "direct_10", "Direct optimization", 10, "direct"),
    ("continuous", "direct_20", "Direct optimization", 20, "direct"),
    ("single", "twin", "Model-tuned", 0, "twin"),
    ("single", "checked_ind", "Verified", 2, "checked"),
    ("single", "direct_10", "Direct optimization", 10, "direct"),
    ("single", "direct_20", "Direct optimization", 20, "direct"),
    ("single", "direct_40", "Direct optimization", 40, "direct"),
    ("dual", "twin", "Model-tuned", 0, "twin"),
    ("dual", "checked_ind", "Verified", 2, "checked"),
    ("dual", "direct_10", "Direct optimization", 10, "direct"),
    ("dual", "direct_20", "Direct optimization", 20, "direct"),
    ("dual", "direct_40", "Direct optimization", 40, "direct"),
    ("dual", "direct_60", "Direct optimization", 60, "direct"),
]
TITLES = {"test": "Test cohort", "synth": "Resampled cohort", "stress": "Mismatch cohort"}
MARK = {"twin": "o", "checked": "s", "fixed": "X", "rule1": "v", "rule2": "^", "refined": "^", "titration": "D", "direct": "o"}
OPEN = ("direct", "refined")           # configurations drawn with open markers
XLIM = (-0.05, 0.1)


COL_MEDIAN, COL_BETTER = 0.40, 0.70    # in, right edges of the two columns beside each panel


def comparisons(cohort):
    """Comparisons of every configuration with the population policy of its family."""
    res = ROOT / "results" / "analysis"
    vp = pd.read_csv(res / f"{cohort}_vs_population.csv").set_index(["family", "config"])
    parts = [vp]
    for name, method in (("fixed_amplitude.csv", "fixed"), ("refined_rule.csv", "refined")):
        x = pd.read_csv(res / name)
        x = x[(x.cohort == cohort) & (x.method == method) & (x.comparator == "population")]
        parts.append(x.assign(family="continuous", config=method).set_index(["family", "config"]))
    return pd.concat(parts)


def main():
    fixed = json.loads((ROOT / "results" / "dev" / "policy_fixed_continuous.json").read_text())["params"]["a"]
    left, axis, gap = 1.80, 0.93, 0.85     # in, row labels, panel width and space between panels
    height, top, bottom = 3.7, 0.31, 0.36
    fig = plt.figure(figsize=(PS.PAGE_W, height))
    axs = [fig.add_axes([(left + k * (axis + gap)) / PS.PAGE_W, bottom / height, axis / PS.PAGE_W,
                         (height - top - bottom) / height]) for k in range(len(COHORTS))]
    ypos, y, prev = [], 0.0, None
    for fam, *_ in ROWS:
        if prev is not None and fam != prev:
            y += 0.7
        ypos.append(y)
        y += 1.0
        prev = fam
    ypos = np.array(ypos)
    labels = {}
    for ax, co, letter in zip(axs, COHORTS, "abc"):
        vp = comparisons(co)
        x_med, x_bet = 1 + COL_MEDIAN / axis, 1 + COL_BETTER / axis
        ax.axvline(0, color=PS.COLORS["guide"], lw=PS.LW, ls=(0, (4, 2)), zorder=0)
        for yy, (fam, cfg, lab, trials, col) in zip(ypos, ROWS):
            if (fam, cfg) not in vp.index:
                continue
            r = vp.loc[(fam, cfg)]
            c = PS.COLORS[col]
            if r.median_diff < XLIM[0]:
                ax.plot(XLIM[0] + 0.002, yy, marker="<", ms=3.5, color=c, clip_on=False)
            else:
                lo, hi = max(r.ci_lo, XLIM[0]), min(r.ci_hi, XLIM[1])
                ax.plot([lo, hi], [yy, yy], color=c, lw=0.9, solid_capstyle="butt")
                ax.plot(r.median_diff, yy, MARK[col], ms=3.0, color=c, mfc="white" if col in OPEN else c,
                        mew=0.7)
            tr = ax.get_yaxis_transform()
            ax.text(x_med, yy, PS.num(r.median_diff, 3), transform=tr, va="center", ha="right", fontsize=PS.FONT)
            ax.text(x_bet, yy, f"{PS.pct(r.frac_better)}%", transform=tr, va="center", ha="right", fontsize=PS.FONT)
            labels[f"{co}|{fam}|{cfg}"] = dict(median=PS.num(r.median_diff, 3), better=PS.pct(r.frac_better),
                                               ci_lo=round(float(r.ci_lo), 3), ci_hi=round(float(r.ci_hi), 3))
        ax.set_xlim(*XLIM)
        ax.set_ylim(ypos.max() + 0.7, -0.7)
        ax.set_xticks([-0.04, 0, 0.04, 0.08])
        ax.set_xticklabels([PS.num(-0.04, 2), "0", "0.04", "0.08"])
        PS.panel(ax, letter, TITLES[co], x=0.0, y=1.045)
        ax.text(x_med, 1.005, "median", transform=ax.transAxes, va="bottom", ha="right", fontsize=PS.FONT)
        ax.text(x_bet, 1.005, "better", transform=ax.transAxes, va="bottom", ha="right", fontsize=PS.FONT)
        ax.set_yticks(ypos)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    fig.text((left + 1.5 * axis + gap) / PS.PAGE_W, 0.04 / height,
             "Reduction in cost relative to the population policy of the same family", ha="center", va="bottom",
             fontsize=PS.FONT)
    ax0 = axs[0]
    tr = ax0.get_yaxis_transform()
    for yy, (fam, cfg, lab, trials, col) in zip(ypos, ROWS):
        ax0.text(-0.36 / axis, yy, lab.format(a=fixed), transform=tr, ha="right", va="center", fontsize=PS.FONT)
        ax0.text(-0.13 / axis, yy, str(trials), transform=tr, ha="right", va="center", fontsize=PS.FONT)
    ax0.text(-0.05 / axis, 1.005, "patient\ntrials", transform=ax0.transAxes, ha="right", va="bottom",
             fontsize=PS.FONT, linespacing=0.95)
    for fam, name in (("continuous", "Continuous"), ("single", "Single\nthreshold"), ("dual", "Dual threshold")):
        yy = ypos[[i for i, r in enumerate(ROWS) if r[0] == fam]]
        ax0.text(-1.63 / axis, yy.mean(), name, transform=tr, rotation=90, ha="right", va="center", fontsize=PS.FONT,
                 linespacing=0.95, multialignment="center")
        ax0.plot([-1.60 / axis] * 2, [yy.min() - 0.35, yy.max() + 0.35], transform=tr, color="black", lw=PS.LW,
                 clip_on=False)
    PS.save(fig, ROOT / "figures" / "fig_outcomes")
    (ROOT / "figures" / "fig_outcomes_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")


if __name__ == "__main__":
    main()
