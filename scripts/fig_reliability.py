"""Figure: what limits model-based tuning.
(a) Regret of the model-tuned dual-threshold policy (its deployed cost minus
that of direct optimization after 60 patient trials) against the absolute
error of the identified log stimulation efficacy, in the test, resampled and
mismatch cohorts. Open markers are efficacy estimates at a bound of the
search range; lines join the medians of the regret in bins of the error. The
legend gives the Spearman correlation of each cohort with its
participant-cluster bootstrap interval at the Bonferroni-adjusted level
(scripts/correlation_ci.py), which this script checks against the plotted
data.
(b) Test cohort: root-mean-square amplitude of the deployed model-tuned
dual-threshold policy of each patient after two optimizer replicates and two
replicate calibrations, against that of the original tuning. The legend gives
the Spearman correlation of each replicate with the original and the median
absolute difference of the amplitudes.
Usage: python scripts/fig_reliability.py  (writes figures/fig_reliability.pdf/.png
and figures/fig_reliability_labels.json)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, plotstyle as PS, study  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

RES = ROOT / "results"
COH = {"synth": ("synthetic", "Resampled"), "stress": ("stress", "Mismatch"), "test": ("madrid", "Test")}
BINS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.1])
LINTHRESH = 0.02


def seed_mean(co, fam, meth, budget=0):
    ev = pd.read_csv(RES / co / "evaluation.csv")
    ev["budget"] = ev.budget.fillna(0).astype(int)
    x = ev[(ev.family == fam) & (ev.method == meth) & (ev.budget == budget) & np.isclose(ev.lam, 0.5)]
    return x.groupby("pid")[["J", "U"]].mean()


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(PS.PAGE_W, 2.75),
                               gridspec_kw=dict(wspace=0.25, left=0.07, right=0.99, top=0.92, bottom=0.14))
    labels = {}
    ci = pd.read_csv(RES / "analysis" / "correlation_ci.csv")
    ci = ci[(ci.analysis == "regret") & (ci.family == "dual") & (ci.quantity == "g")].set_index("cohort")
    lo, hi = study.TWIN_BOX.spec[1][1], study.TWIN_BOX.spec[1][2]
    handles = {}
    for co, (ck, name) in COH.items():
        pt = pd.read_csv(RES / co / "patients.csv").set_index("pid")
        tw = pd.read_csv(RES / co / "twin.csv").set_index("pid").reindex(pt.index)
        err = np.abs(np.log(tw.g) - np.log(pt.g))
        reg = (seed_mean(co, "dual", "twin").J - seed_mean(co, "dual", "direct", 60).J).reindex(pt.index)
        rho = spearmanr(err, reg)[0]
        r = ci.loc[co]
        assert abs(rho - r.rho) < 1e-9, (co, rho, r.rho)
        bound = (tw.g >= hi * 0.99) | (tw.g <= lo * 1.01)
        a.plot(err[~bound], reg[~bound], "o", ms=2.4, color=PS.COLORS[ck], alpha=0.6, mew=0, rasterized=True)
        a.plot(err[bound], reg[bound], "o", ms=2.4, mfc="none", mec=PS.COLORS[ck], mew=PS.LW, alpha=0.8,
               rasterized=True)
        k = np.digitize(err, BINS) - 1
        mids, meds = [], []
        for j in range(len(BINS) - 1):
            sel = k == j
            if sel.sum() >= 5:
                mids.append(np.median(err[sel]))
                meds.append(np.median(reg[sel]))
        txt = f"{name}, $\\rho$ = {PS.num(r.rho, 2)} ({PS.num(r.adj_lo, 2)}, {PS.num(r.adj_hi, 2)})"
        handles[co], = a.plot(mids, meds, "-", color=PS.COLORS[ck], lw=1.2, label=txt, zorder=5)
        labels[f"regret_vs_g|{co}"] = dict(rho=round(float(r.rho), 2), adj_lo=round(float(r.adj_lo), 2),
                                           adj_hi=round(float(r.adj_hi), 2), k=int(r.k),
                                           median_regret=round(float(np.median(reg)), 4))
    a.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.6)
    a.set_yticks([-0.1, 0, 0.1, 1, 10])
    a.set_yticklabels([PS.num(-0.1, 1), "0", "0.1", "1", "10"])
    a.minorticks_off()
    a.axhline(0, color=PS.COLORS["guide"], lw=PS.LW, ls=(0, (4, 2)), zorder=0)
    a.set_xlim(-0.05, 2.0)
    a.set_ylim(-0.7, 40)
    a.set_xlabel("Absolute error of the identified log efficacy")
    a.set_ylabel("Regret of the model-tuned policy")
    PS.panel(a, "a", "Regret and efficacy error, dual threshold")
    a.legend(handles=[handles[c] for c in ("test", "synth", "stress")], loc="lower right", handletextpad=0.4,
             labelspacing=0.2, borderaxespad=0.25, fontsize=PS.FONT, title="Binned median; $\\rho$ (adjusted 95% CI)",
             title_fontsize=PS.FONT, alignment="left")

    base = seed_mean("test", "dual", "twin")
    rms0 = CL.U_MAX * np.sqrt(base.U)
    for co, meth, lab, mk in (("test", "twin_opt1", "Optimizer replicate 1", "^"),
                              ("test", "twin_opt2", "Optimizer replicate 2", "v"),
                              ("test_cal1", "twin", "Calibration replicate 1", "s"),
                              ("test_cal2", "twin", "Calibration replicate 2", "D")):
        x = seed_mean(co, "dual", meth).reindex(base.index)
        rms = CL.U_MAX * np.sqrt(x.U)
        rho = spearmanr(rms0, rms)[0]
        mad = float(np.median(np.abs(rms - rms0)))
        labels[f"replicate|{lab}"] = dict(rho=round(float(rho), 2), median_abs_diff_mV=round(mad, 2))
        col = PS.COLORS["twin"] if co == "test" else PS.COLORS["cal_replicate"]
        b.plot(rms0, rms, mk, ms=3, color=col, mfc="none", mew=PS.LW, ls="none",
               label=f"{lab}, $\\rho$ = {rho:.2f}, {mad:.2f} mV")
    b.plot([0, 10.4], [0, 10.4], color=PS.COLORS["guide"], lw=PS.LW, zorder=0)
    b.set_xlim(0, 10.4)
    b.set_ylim(0, 15.8)      # room for the legend above the data
    b.set_yticks([0, 2, 4, 6, 8, 10])
    b.set_xlabel("RMS amplitude, original tuning (mV)")
    b.set_ylabel("RMS amplitude, replicate (mV)")
    PS.panel(b, "b", "Replicates of the tuning, test cohort, dual threshold")
    b.legend(loc="upper left", handletextpad=0.2, labelspacing=0.2, borderaxespad=0.25, fontsize=PS.FONT,
             title="$\\rho$, median absolute difference", title_fontsize=PS.FONT,
             alignment="left")
    PS.save(fig, ROOT / "figures" / "fig_reliability")
    (ROOT / "figures" / "fig_reliability_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(json.dumps(labels))


if __name__ == "__main__":
    main()
