"""Figure: accuracy of the model identification.
Parameters of each virtual patient against the estimates of its
individualized model for the resampled and test cohorts: (a) delay scale,
(b) off- and (c) on-medication severity, (d) stimulation efficacy.
The values written in the panels are computed here from the plotted data:
Spearman correlations, the median absolute error of the test-cohort
estimates (of the log efficacy in (d), with the error of a fixed efficacy
of 1), the number of resampled patients with a low delay scale whose
estimate lies far above it, and the shares of test-cohort efficacy
estimates at the bounds of the search range.
Usage: python scripts/fig_identification.py  (writes
figures/fig_identification.pdf/.png and figures/fig_identification_labels.json)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import plotstyle as PS, study  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

PARAMS = [("c", r"Delay scale $c$", (0.45, 1.85), False),
          ("s_off", r"Severity off medication $s_\mathrm{off}$", (-1.35, 1.2), False),
          ("s_on", r"Severity on medication $s_\mathrm{on}$", (-1.35, 1.2), False),
          ("g", r"Stimulation efficacy $g$", (0.25, 4.0), True)]
C_LOW, C_FAR = 0.7, 0.95      # delay scales below C_LOW with an estimate above C_FAR
G_YLIM = (0.17, 5.6)          # room for the labels of the estimates at the bounds
LABELS = {}


def main():
    data = {}
    for co in ("synth", "test"):
        d = ROOT / "results" / co
        data[co] = pd.read_csv(d / "patients.csv").merge(pd.read_csv(d / "twin.csv"), on="pid", suffixes=("", "_tw"))
    g_lo, g_hi = [(lo, hi) for name, lo, hi, _ in study.TWIN_BOX.spec if name == "g"][0]
    fig, axs = plt.subplots(1, 4, figsize=(PS.PAGE_W, 2.12),
                            gridspec_kw=dict(left=0.075, right=0.985, top=0.705, bottom=0.19, wspace=0.52))
    rng = np.random.default_rng(0)
    names = {"synth": "Resampled cohort", "test": "Test cohort"}
    for ax, letter, (k, lab, lim, log) in zip(axs, "abcd", PARAMS):
        rhos = {}
        for co, color, size in (("synth", PS.COLORS["synthetic"], 3), ("test", PS.COLORS["madrid"], 8)):
            x, y = data[co][k].values, data[co][k + "_tw"].values
            rho = spearmanr(np.log(x), np.log(y))[0] if log else spearmanr(x, y)[0]
            LABELS[f"rho_{k}_{co}"] = round(float(rho), 2)
            rhos[co] = rho
            if k == "c":
                # estimates lie on the library grid: small vertical jitter for visibility
                y = y + rng.uniform(-0.012, 0.012, len(y))
            ax.scatter(x, y, s=size, color=color, lw=0, label=names[co], rasterized=co == "synth")
        ax.plot(lim, lim, color=PS.COLORS["guide"], lw=PS.LW, zorder=0)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            for setter in (ax.set_xticks, ax.set_yticks):
                setter([0.3, 1, 3])
            ax.set_xticklabels(["0.3", "1", "3"])
            ax.set_yticklabels(["0.3", "1", "3"])
            ax.minorticks_off()
        ax.set_xlim(lim)
        ax.set_ylim(G_YLIM if k == "g" else lim)
        ax.set_xlabel("Virtual patient " + lab.split(" ")[-1])
        ax.set_ylabel("Model estimate")
        # median absolute error of the test-cohort estimates, from the plotted values
        t, e = data["test"][k].values, data["test"][k + "_tw"].values
        if log:
            mae, fixed = float(np.median(np.abs(np.log(e) - np.log(t)))), float(np.median(np.abs(np.log(t))))
            LABELS[f"median_abs_error_ln_{k}_test"] = round(mae, 2)
            LABELS[f"median_abs_error_ln_{k}_test_fixed_1"] = round(fixed, 2)
            err = f"error {mae:.2f} test, {fixed:.2f} if ${k}$ = 1"
        else:
            mae = float(np.median(np.abs(e - t)))
            LABELS[f"median_abs_error_{k}_test"] = round(mae, 3)
            err = f"error {mae:.3f} test"
        ax.text(0.5, 1.25, " ".join(lab.split(" ")[:-1]), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=PS.FONT)
        ax.text(0.5, 1.135, rf"$\rho$ = {rhos['test']:.2f} test, {rhos['synth']:.2f} resampled",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=PS.FONT)
        ax.text(0.5, 1.025, err, transform=ax.transAxes, ha="center", va="bottom", fontsize=PS.FONT)
        PS.panel(ax, letter, x=-0.32, y=1.25)

    # (a) low delay scales assigned to a distant library entry, resampled cohort
    s = data["synth"]
    low = s[s.c < C_LOW]
    far = int((low.c_tw > C_FAR).sum())
    LABELS["c_low_n"], LABELS["c_low_far_n"] = int(len(low)), far
    lim = PARAMS[0][2]
    axs[0].add_patch(plt.Rectangle((lim[0] + 0.012, C_FAR), C_LOW - lim[0] - 0.012, lim[1] - C_FAR - 0.012,
                                   fill=False, ec="k", lw=PS.LW, ls=(0, (3, 2)), zorder=3))
    axs[0].text(C_LOW + 0.16, 1.70, f"{far} of {len(low)}", ha="left", va="center", fontsize=PS.FONT)

    # legend above the panels
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0), markerscale=1.6, handletextpad=0.1,
               columnspacing=1.5, borderaxespad=0.0)

    # (d) efficacy estimates at the bounds of the search range, test cohort
    g = data["test"].g_tw.values
    hi, lo = PS.pct(np.mean(g >= g_hi * 0.99)), PS.pct(np.mean(g <= g_lo * 1.01))
    LABELS["g_at_upper_bound_test_pct"], LABELS["g_at_lower_bound_test_pct"] = hi, lo
    LABELS["g_bounds"] = [g_lo, g_hi]
    axs[3].text(0.5, 0.965, f"{hi}% at upper bound", transform=axs[3].transAxes, ha="center", va="top",
                fontsize=PS.FONT)
    axs[3].text(0.5, 0.03, f"{lo}% at lower bound", transform=axs[3].transAxes, ha="center", va="bottom",
                fontsize=PS.FONT)

    PS.save(fig, ROOT / "figures" / "fig_identification")
    (ROOT / "figures" / "fig_identification_labels.json").write_text(json.dumps(LABELS, indent=1), newline="\n")
    print(LABELS)


if __name__ == "__main__":
    main()
