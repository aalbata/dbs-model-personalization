"""Figure: virtual patients against the recordings they are anchored to.
(a) Beta peak frequency and (b) peak height (off medication filled, on
medication open) of each recorded hemisphere against the same features of
the simulated calibration recording of its virtual patient (development and
test cohorts, hidden traits and recording noise included); (c) anchored off-
and on-medication severities.
The values written in the panels are computed here from the plotted data:
shares of hemispheres reproduced within 1 Hz, Spearman correlations and the
number of hemispheres with a lower severity on medication.
Usage: python scripts/fig_anchoring.py  (writes figures/fig_anchoring.pdf/.png,
figures/fig_anchoring_labels.json and results/patients/virtual_vs_recorded.csv)"""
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

COHORTS = (("dev", "dusseldorf"), ("test", "madrid"))
LABELS = {}


def paired():
    """Recorded features and simulated calibration features, one row per
    hemisphere (virtual patients are built in anchor.csv order)."""
    an = pd.read_csv(ROOT / "results" / "patients" / "anchor.csv")
    out = []
    for co, src in COHORTS:
        a = an[an.cohort == src].reset_index(drop=True)
        pt = pd.read_csv(ROOT / "results" / co / "patients.csv")
        cal = pd.read_csv(ROOT / "results" / co / "calibration.csv")
        assert (pt.source.values == (a.patient + "_" + a.hemisphere).values).all()
        assert (pt.pid.values == cal.pid.values).all()
        out.append(pd.DataFrame(dict(cohort=src, rec_hz=a.peak_hz_off, sim_hz=cal.f_peak, rec_db=a.peak_db_off,
                                     sim_db=cal.peak_db_off, rec_db_on=a.peak_db_on,
                                     sim_db_on=cal.peak_db_on.where(~pt.s_on_imputed), s_off=a.s_off,
                                     s_on=a.s_on)))
    return pd.concat(out, ignore_index=True)


def note(ax, lines, loc="lower right"):
    x, ha = (0.97, "right") if "right" in loc else (0.04, "left")
    y, va = (0.04, "bottom") if "lower" in loc else (0.96, "top")
    ax.text(x, y, "\n".join(lines), transform=ax.transAxes, ha=ha, va=va, fontsize=PS.FONT, linespacing=1.25)


def main():
    d = paired()
    d.to_csv(ROOT / "results" / "patients" / "virtual_vs_recorded.csv", index=False, lineterminator="\n")
    fig, axs = plt.subplots(1, 3, figsize=(PS.PAGE_W, 2.25),
                            gridspec_kw=dict(left=0.075, right=0.985, top=0.92, bottom=0.19, wspace=0.42))
    ax = axs[0]
    for co in ("dusseldorf", "madrid"):
        x = d[d.cohort == co]
        share = PS.pct(np.mean((x.rec_hz - x.sim_hz).abs() <= 1))
        LABELS[f"within_1hz_{co}"] = share
        ax.scatter(x.rec_hz, x.sim_hz, s=8, color=PS.COLORS[co], lw=0,
                   label=f"{PS.LABELS[co]}, {share}% within 1 Hz")
    LABELS["more_than_3hz"] = int(((d.rec_hz - d.sim_hz).abs() > 3).sum())
    LABELS["n_hemispheres"] = int(len(d))
    ax.plot([10, 37], [10, 37], color=PS.COLORS["guide"], lw=PS.LW, zorder=0)
    ax.set_xlim(10, 37)
    ax.set_ylim(10, 39.5)
    ax.set_xticks([10, 20, 30])
    ax.set_yticks([10, 20, 30])
    ax.set_xlabel("Recorded peak frequency (Hz)")
    ax.set_ylabel("Virtual patient (Hz)")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.15, markerscale=1.4, labelspacing=0.15,
              fontsize=PS.FONT)
    ax.text(0.04, 0.47, f"{LABELS['more_than_3hz']} of {len(d)}\ndiffer by\n> 3 Hz", transform=ax.transAxes,
            ha="left", va="center", fontsize=PS.FONT, linespacing=1.15)

    ax = axs[1]
    lines = [r"$\rho$ off, on"]
    for co in ("dusseldorf", "madrid"):
        x = d[d.cohort == co]
        ax.scatter(x.rec_db, x.sim_db, s=8, color=PS.COLORS[co], lw=0)
        ax.scatter(x.rec_db_on, x.sim_db_on, s=8, facecolor="none", edgecolor=PS.COLORS[co], lw=PS.LW)
        y = x.dropna(subset=["rec_db_on", "sim_db_on"])
        r_off, r_on = spearmanr(x.rec_db, x.sim_db)[0], spearmanr(y.rec_db_on, y.sim_db_on)[0]
        LABELS[f"rho_db_off_{co}"], LABELS[f"rho_db_on_{co}"] = round(r_off, 2), round(r_on, 2)
        lines.append(f"{PS.LABELS[co]} {r_off:.2f}, {r_on:.2f}")
    ax.plot([-2, 20], [-2, 20], color=PS.COLORS["guide"], lw=PS.LW, zorder=0)
    ax.set_xlim(-2, 20)
    ax.set_ylim(-2, 20)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 10, 20])
    ax.set_xlabel("Recorded peak height (dB)")
    ax.set_ylabel("Virtual patient (dB)")
    note(ax, lines)

    ax = axs[2]
    both = d[d.s_on.notna()]
    for co in ("dusseldorf", "madrid"):
        x = both[both.cohort == co]
        ax.scatter(x.s_off, x.s_on, s=8, color=PS.COLORS[co], lw=0)
    ax.plot([-1.05, 1.15], [-1.05, 1.15], color=PS.COLORS["guide"], lw=PS.LW, zorder=0)
    ax.set_xlim(-1.05, 1.15)
    ax.set_ylim(-1.05, 1.15)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"Anchored $s_\mathrm{off}$")
    ax.set_ylabel(r"Anchored $s_\mathrm{on}$")
    lower = int((both.s_on < both.s_off).sum())
    LABELS["s_on_lower"], LABELS["n_both"] = lower, int(len(both))
    note(ax, [r"$s_\mathrm{on} < s_\mathrm{off}$ in", f"{lower} of {len(both)} hemispheres"], loc="upper left")

    for ax, s in zip(axs, "abc"):
        PS.panel(ax, s, x=-0.2, y=1.02)
    PS.save(fig, ROOT / "figures" / "fig_anchoring")
    (ROOT / "figures" / "fig_anchoring_labels.json").write_text(json.dumps(LABELS, indent=1), newline="\n")
    print(LABELS)


if __name__ == "__main__":
    main()
