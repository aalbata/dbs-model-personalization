"""Figure: where the gain of the model-tuned policy comes from, and for which
energy weights it exists.
(a) Test cohort, continuous family: amplitude of each virtual patient under
the model-tuned policy and under direct optimization with 20 patient trials
against its off-medication severity, with the common amplitudes of the
population policy and of the fixed-amplitude control (horizontal lines). Gray
lines join the two amplitudes of a patient. The legend gives the Spearman
correlation of each amplitude with the severity.
(b) Resampled cohort, continuous family: mean cost in quarters of the
off-medication severity for the population policy, the fixed amplitude and the
model-tuned policy, with the values.
(c) Median paired difference between the population and the model-tuned
policy (positive favors the model-tuned policy) as a function of the energy
weight. Lines: the policies tuned at an energy weight of 0.5 with their
deployed outcomes re-weighted (dual threshold solid, continuous dashed) in
the test, resampled and mismatch cohorts; ticks on the zero line mark where
each line changes sign. Markers: test cohort with both policies retuned at
energy weights of 0.25, 0.5 and 1 (participant-cluster bootstrap 95% CI;
continuous offset by 0.025 for visibility).
Usage: python scripts/fig_tradeoff.py  (writes figures/fig_tradeoff.pdf/.png
and figures/fig_tradeoff_labels.json)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import plotstyle as PS  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

A = ROOT / "results" / "analysis"
COH = {"test": ("madrid", "Test"), "synth": ("synthetic", "Resampled"), "stress": ("stress", "Mismatch")}


def crossing(x, y):
    k = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    assert len(k) == 1
    k = k[0]
    return x[k] + (0 - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k])


def amplitudes(ax, labels):
    d = pd.read_csv(A / "amplitude_accuracy_patients.csv")
    d = d[(d.cohort == "test") & (d.family == "continuous")].sort_values("s_off")
    pop, fix = float(d.population.iloc[0]), float(d.fixed.iloc[0])
    assert np.ptp(d.population) < 1e-6 and np.ptp(d.fixed) < 1e-6
    ax.vlines(d.s_off, np.minimum(d.twin, d.reference), np.maximum(d.twin, d.reference), color="0.75", lw=PS.LW, zorder=1)
    r_tw, r_ref = spearmanr(d.s_off, d.twin)[0], spearmanr(d.s_off, d.reference)[0]
    ax.plot(d.s_off, d.reference, "o", ms=3, color=PS.COLORS["direct"], mfc="white", mew=0.7, ls="none", zorder=3,
            label=f"Direct, 20 trials, $\\rho$ = {r_ref:.2f}")
    ax.plot(d.s_off, d.twin, "o", ms=2.8, color=PS.COLORS["twin"], mew=0, ls="none", zorder=4,
            label=f"Model-tuned, $\\rho$ = {r_tw:.2f}")
    xl = (-0.36, 1.0)
    ax.axhline(pop, color=PS.COLORS["population"], lw=0.9, zorder=2)
    ax.axhline(fix, color=PS.COLORS["fixed"], lw=0.9, ls=(0, (4, 1.5)), zorder=2)
    ax.text(xl[0] + 0.03, pop + 0.15, f"population {pop:.1f} mV", ha="left", va="bottom", fontsize=PS.FONT)
    ax.text(xl[1] - 0.03, fix - 0.15, f"fixed {fix:g} mV", ha="right", va="top", fontsize=PS.FONT)
    ax.set_xlim(*xl)
    ax.set_ylim(0, 13.2)
    ax.set_yticks([0, 5, 10])
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Severity off medication $s_\\mathrm{off}$")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(loc="upper left", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.2)
    labels["amplitude"] = dict(population=round(pop, 1), fixed=round(fix, 2), rho_twin=round(float(r_tw), 2),
                               rho_reference=round(float(r_ref), 2), above_population_twin=int((d.twin > pop).sum()),
                               above_population_reference=int((d.reference > pop).sum()), n=int(len(d)))
    PS.panel(ax, "a", "Amplitude, test cohort")


def quarters(ax, labels):
    q = pd.read_csv(A / "fixed_amplitude_severity.csv")
    q = q[q.cohort == "synth"].sort_values("quarter")
    width = 0.26
    for k, (key, col, lab) in enumerate((("population", "population", "Population"), ("fixed", "fixed", "Fixed"),
                                         ("twin", "twin", "Model-tuned"))):
        y = q[f"J_mean_{key}"].values
        x = q.quarter.values + (k - 1) * width
        ax.bar(x, y, width * 0.92, color=PS.COLORS[col], lw=0, label=lab, zorder=2)
        for xx, yy, n in zip(x, y, q.quarter):
            ax.text(xx, yy + 0.03, f"{yy:.2f}", rotation=90, ha="center", va="bottom", fontsize=PS.FONT)
            labels[f"quarter{n}|{key}"] = round(float(yy), 3)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0, 2.75)
    ax.set_yticks([0, 1, 2])
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1\nmild", "2", "3", "4\nsevere"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Quarter of $s_\\mathrm{off}$", labelpad=-7)
    ax.set_ylabel("Mean cost $J$")
    ax.legend(loc="upper left", handletextpad=0.3, handlelength=0.9, handleheight=0.6, labelspacing=0.2, borderaxespad=0.2)
    PS.panel(ax, "b", "Cost, resampled cohort")


def weights(ax, labels):
    lr = pd.read_csv(A / "lambda_reweight.csv")
    ax.axhline(0, color=PS.COLORS["guide"], lw=PS.LW, ls=(0, (4, 2)), zorder=0)
    cross = []
    for co, (ck, name) in COH.items():
        for fam, ls in (("dual", "-"), ("continuous", (0, (4, 1.5)))):
            x = lr[(lr.cohort == co) & (lr.family == fam) & (lr.method == "twin")].sort_values("lam")
            ax.plot(x.lam, x.median_diff, ls=ls, color=PS.COLORS[ck], lw=0.9)
            c = crossing(x.lam.values, x.median_diff.values)
            cross.append(c)
            labels[f"crossing|{co}|{fam}"] = round(float(c), 3)
            ax.plot([c, c], [-0.006, 0.006], color=PS.COLORS[ck], lw=0.9)
    lo, hi = np.floor(min(cross) * 100) / 100, np.ceil(max(cross) * 100) / 100
    labels["crossing_min"], labels["crossing_max"] = lo, hi
    ax.annotate(f"zero at $\\lambda$ = {lo:.2f} to {hi:.2f}", xy=(0.5 * (min(cross) + max(cross)), -0.008),
                xytext=(0.40, -0.043), fontsize=PS.FONT, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="0.3", lw=PS.LW, shrinkA=1, shrinkB=1))
    tp = pd.read_csv(A / "test_paired.csv")
    col = PS.COLORS["madrid"]
    for fam, mk, off in (("dual", "o", 0.0), ("continuous", "s", 0.025)):
        x = tp[(tp.family == fam) & (tp.method.str.split("@").str[0] == "twin")
               & (tp.comparator.str.split("@").str[0] == "population")].sort_values("lam")
        for _, r in x.iterrows():
            ax.errorbar(r.lam + off, r.median_diff, yerr=[[r.median_diff - r.ci_lo], [r.ci_hi - r.median_diff]],
                        fmt=mk, ms=3.4, color=col, mfc="white", mew=0.8, elinewidth=0.8, capsize=0, zorder=5)
            labels[f"retuned|{fam}|{r.lam:g}"] = dict(median=round(float(r.median_diff), 3),
                                                      ci_lo=round(float(r.ci_lo), 3), ci_hi=round(float(r.ci_hi), 3))
        labels[f"retuned_label|{fam}"] = ", ".join(PS.num(v, 3) for v in x.median_diff)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.205, 0.2)
    ax.set_yticks([-0.1, 0, 0.1, 0.2])
    ax.set_yticklabels([PS.num(-0.1, 1), "0", "0.1", "0.2"])
    ax.set_xlabel("Energy weight $\\lambda$")
    ax.set_ylabel("Median cost reduction", labelpad=1)
    h = [plt.Line2D([], [], color=PS.COLORS[ck], lw=0.9, label=name) for ck, name in COH.values()]
    first = ax.legend(handles=h, loc="upper left", handletextpad=0.4, labelspacing=0.2, handlelength=1.4,
                      borderaxespad=0.2)
    ax.add_artist(first)
    h2 = [plt.Line2D([], [], color=col, marker="o", mfc="white", ls="none", ms=3.4, mew=0.8,
                     label=f"dual {labels['retuned_label|dual']}"),
          plt.Line2D([], [], color=col, marker="s", mfc="white", ls="none", ms=3.4, mew=0.8,
                     label=f"cont. {labels['retuned_label|continuous']}")]
    ax.legend(handles=h2, loc="lower right", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.2,
              title="Retuned at $\\lambda$ = 0.25, 0.5, 1", title_fontsize=PS.FONT, alignment="left")
    PS.panel(ax, "c", "Energy weight")


def main():
    height = 2.15
    fig = plt.figure(figsize=(PS.PAGE_W, height))
    bottom, top = 0.40, 0.19
    axs = [fig.add_axes([x / PS.PAGE_W, bottom / height, w / PS.PAGE_W, (height - bottom - top) / height])
           for x, w in ((0.40, 1.95), (2.80, 1.75), (5.02, 2.03))]
    labels = {}
    amplitudes(axs[0], labels)
    quarters(axs[1], labels)
    weights(axs[2], labels)
    PS.save(fig, ROOT / "figures" / "fig_tradeoff")
    (ROOT / "figures" / "fig_tradeoff_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(json.dumps(labels))


if __name__ == "__main__":
    main()
