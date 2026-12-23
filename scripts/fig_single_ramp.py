"""Supplementary figure: single-threshold stimulation with fast and slow
ramps. Three development-cohort patients (10th, 50th and 90th percentile of
off-medication severity) held off medication for 40 s, single-threshold
policy with amplitude 7 mV, thresholds 0.6 and 1.0 and ramp rates 1 to
40 mV/s, compared with no stimulation and continuous 7-mV stimulation.
(a) Command and beta envelope of the median patient at 40 and 3 mV/s
(threshold 1.0); (b) beta burden relative to no stimulation against the ramp
rate. The ratios written in the panels are computed from the plotted runs.
Usage: python scripts/fig_single_ramp.py [--simulate]
Without --simulate the runs are read from results/model/single_ramp.csv and
results/model/single_ramp_traces.npz when both exist; otherwise they are
simulated and both files are written. Writes figures/fig_single_ramp.pdf/.png
and figures/fig_single_ramp_labels.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, plotstyle as PS  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

RAMPS = (40.0, 10.0, 3.0, 1.0)
THRESHOLDS = (0.6, 1.0)
AMP, T, SEED = 7.0, 40.0, 3
SHOWN = (40.0, 3.0)
CSV = ROOT / "results" / "model" / "single_ramp.csv"
TRACES = ROOT / "results" / "model" / "single_ramp_traces.npz"


def patients():
    """Development patients at the 10th, 50th and 90th percentile of the
    off-medication severity (row numbers and identifiers)."""
    pt0 = pd.read_csv(ROOT / "results" / "dev" / "patients.csv")
    order = np.argsort(pt0.s_off.values, kind="stable")
    pick = order[[int(round(q * (len(order) - 1))) for q in (0.1, 0.5, 0.9)]]
    return pt0, pick


def simulate():
    d = ROOT / "results" / "dev"
    pt0, pick = patients()
    cal0 = dict(np.load(d / "calib.npz"))
    b_ref = json.loads((d / "b_ref.json").read_text())["b_ref"]
    grid = [(p, thr, r) for p in pick for thr in THRESHOLDS for r in RAMPS]
    rows = np.array([g[0] for g in grid])
    pt = pt0.iloc[rows].reset_index(drop=True)
    calib = {k: (v[..., rows] if k == "phi0" else v[rows]) for k, v in cal0.items()}
    B = len(rows)
    thr = np.array([g[1] for g in grid])
    ramp = np.array([g[2] for g in grid])
    single = CL.run(pt, CL.SingleThreshold(thr=thr, a=np.full(B, AMP), ramp=ramp), "off", calib, SEED, b_ref,
                    T=T, record=True)
    none = CL.run(pt, CL.Continuous(a=np.zeros(B)), "off", calib, SEED, b_ref, T=T)
    cont = CL.run(pt, CL.Continuous(a=np.full(B, AMP)), "off", calib, SEED, b_ref, T=T)
    tr = single["trace"]
    late = tr["t"] >= CL.BURN
    df = pd.DataFrame(dict(pid=pt.pid, s_off=pt.s_off, threshold=thr, ramp=ramp, B_single=single["B"],
                           U_single=single["U"], B_none=none["B"], B_continuous=cont["B"],
                           peak_envelope=tr["env_true"][late].max(axis=0) / b_ref))
    df.to_csv(CSV, index=False, lineterminator="\n")
    # plotted traces: median patient, threshold 1.0, the two ramp rates of panel (a)
    cols = [int(np.flatnonzero((rows == pick[1]) & (thr == 1.0) & (ramp == r))[0]) for r in SHOWN]
    np.savez_compressed(TRACES, t=tr["t"], env=tr["env_true"][:, cols] / b_ref, u=tr["u"][:, cols],
                        ramp=np.array(SHOWN))


def main():
    if "--simulate" in sys.argv or not (CSV.exists() and TRACES.exists()):
        simulate()
    df = pd.read_csv(CSV)
    tr = np.load(TRACES)
    assert tuple(tr["ramp"]) == SHOWN
    pt0, pick = patients()
    fig, axs = plt.subplots(1, 2, figsize=(PS.PAGE_W, 2.4),
                            gridspec_kw=dict(wspace=0.42, width_ratios=[1.5, 1], left=0.065, right=0.99, top=0.9,
                                             bottom=0.17))
    labels = {}
    t = tr["t"]
    sel = (t >= 20) & (t <= 26)
    mid = pt0.pid.values[pick[1]]
    ax = axs[0]
    ax2 = ax.twinx()
    for k, (r, col) in enumerate(zip(SHOWN, ("0.1", "0.55"))):
        j = int(np.flatnonzero((df.pid == mid) & (df.threshold == 1.0) & (df.ramp == r))[0])
        ratio = float(df.B_single[j] / df.B_none[j])
        labels[f"median_patient|threshold_1.0|ramp_{r:g}"] = dict(ratio=round(ratio, 2),
                                                               peak=round(float(df.peak_envelope[j]), 1))
        ax.plot(t[sel], tr["env"][sel, k], color=col, lw=0.8,
                label=f"{r:g} mV s$^{{-1}}$, burden ratio {ratio:.2f}")
        ax2.plot(t[sel], tr["u"][sel, k], color=col, lw=0.8, ls=(0, (1, 1.2)))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Beta envelope (relative, solid)")
    ax2.set_ylabel("Amplitude (mV, dotted)")
    ax2.set_ylim(0, 10)
    ax.set_xlim(20, 26)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.legend(loc="upper left", ncol=2, borderaxespad=0.25, fontsize=PS.FONT, handlelength=1.4, columnspacing=1.2)
    ax = axs[1]
    fast, slow = df.ramp == 40.0, df.ramp <= 3.0
    rr = df.B_single / df.B_none
    for p, mk in zip(pick, ("o", "s", "^")):
        for th, ls in zip(THRESHOLDS, ("-", (0, (4, 1.5)))):
            x = df[(df.pid == pt0.pid.values[p]) & (df.threshold == th)].sort_values("ramp")
            ax.plot(x.ramp, x.B_single / x.B_none, marker=mk, ms=3, lw=PS.LW, ls=ls, color="0.2", mfc="white")
    ax.axhline(1.0, color=PS.COLORS["guide"], lw=PS.LW, ls=(0, (4, 2)), zorder=0)
    labels["ratio_40_min"], labels["ratio_40_max"] = round(float(rr[fast].min()), 2), round(float(rr[fast].max()), 2)
    slow_max = float(np.ceil(rr[slow].max() * 100) / 100)
    labels["ratio_le3_max_rounded_up"] = slow_max
    labels["peak_40_max"] = round(float(df.peak_envelope[fast].max()), 1)
    ax.text(0.97, 0.97, f"40 mV s$^{{-1}}$: {rr[fast].min():.2f} to {rr[fast].max():.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=PS.FONT)
    ax.text(0.03, 0.41, f"3 mV s$^{{-1}}$ or less: at most {slow_max:.2f}", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=PS.FONT)
    h = [plt.Line2D([], [], color="0.2", lw=PS.LW, ls=ls, label=f"Threshold {th:.1f}")
         for th, ls in zip(THRESHOLDS, ("-", (0, (4, 1.5))))]
    h += [plt.Line2D([], [], color="0.2", marker=mk, mfc="white", ls="none", ms=3, label=lab)
          for mk, lab in zip(("o", "s", "^"), ("10th percentile of $s_\\mathrm{off}$", "Median", "90th percentile"))]
    ax.legend(handles=h, loc="upper left", borderaxespad=0.25, fontsize=PS.FONT, labelspacing=0.2, handlelength=1.6)
    ax.set_xscale("log")
    ax.set_xticks(RAMPS)
    ax.set_xticklabels([f"{r:g}" for r in RAMPS])
    ax.minorticks_off()
    ax.set_ylim(0, max(4.0, float(rr.max()) * 1.12))
    ax.set_xlabel("Ramp rate (mV s$^{-1}$)")
    ax.set_ylabel("Beta burden relative to no stimulation")
    PS.panel(axs[0], "a", "Median patient, threshold 1.0", x=0.0)
    PS.panel(axs[1], "b", "Three patients, two thresholds", x=0.0)
    PS.save(fig, ROOT / "figures" / "fig_single_ramp")
    (ROOT / "figures" / "fig_single_ramp_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(df.round(3).to_string())
    print(labels)


if __name__ == "__main__":
    main()
