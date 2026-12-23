"""Figure: the model and its severity axis.
(a) Populations and projections of the mean-field model (excitatory
projections solid with arrow heads, inhibitory projections dashed with bars)
with the stimulation input and the sensed signal at the STN.
(b) Beta peak height of the library spectra (linear spectrum of the STN
potential plus the recording background) over delay scale and severity,
with the region of unstable fixed points, the anchors of the recorded
hemispheres off medication and the three reference states of the severity
axis (s = -1, 0 and 1 at delay scale c = 1).
Usage: python scripts/fig_model.py  (writes figures/fig_model.pdf/.png)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import diagram as DG, plotstyle as PS  # noqa: E402
from twin.anchor import feature_table  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

LEVELS = (3, 6, 10, 15, 20)


def circuit(ax):
    """Block diagram of the populations and their projections."""
    ax.set_xlim(0, 4.1)
    ax.set_ylim(-0.2, 2.75)
    ax.axis("off")
    h = 0.3
    pos = {"ctx": (1.34, 2.38), "d1": (0.22, 1.78), "d2": (1.34, 1.78), "gpe": (1.34, 1.18), "stn": (2.52, 1.18),
           "gpi": (0.22, 0.6), "th": (1.34, 0.06), "trn": (2.52, 0.06)}
    width = {k: 0.62 if k in ("stn", "trn") else 0.92 for k in pos}
    names = {"ctx": "Cortex (E, I)", "d1": "Striatum D1", "d2": "Striatum D2", "gpe": "GPe", "stn": "STN",
             "gpi": "GPi/SNr", "th": "Thalamic relay", "trn": "TRN"}
    for k, (x, y) in pos.items():
        beside = k in ("d1", "d2")
        DG.shape(ax, "process", x, y, width[k], h, None if beside else names[k], fontsize=PS.FONT)
        if beside:  # room for the self-inhibition symbol
            ax.text(x + 0.41, y + h / 2, names[k], ha="center", va="center", fontsize=PS.FONT, zorder=2.4)

    def cx(k):
        return pos[k][0] + width[k] / 2

    def top(k):
        return pos[k][1] + h

    def bot(k):
        return pos[k][1]

    def left(k):
        return pos[k][0]

    def right(k):
        return pos[k][0] + width[k]

    def mid(k):
        return pos[k][1] + h / 2

    inh = dict(ls=(0, (3, 2)), bar=0.05)
    bus_l, bus_r = 0.06, 4.02
    # cortex to striatum, STN, thalamic relay and TRN (excitatory)
    DG.arrow(ax, [(cx("ctx") - 0.25, bot("ctx")), (cx("ctx") - 0.25, 2.24), (cx("d1"), 2.24), (cx("d1"), top("d1"))])
    DG.arrow(ax, [(cx("ctx"), bot("ctx")), (cx("d2"), top("d2"))])
    DG.arrow(ax, [(right("ctx"), mid("ctx") - 0.06), (cx("stn"), mid("ctx") - 0.06), (cx("stn"), top("stn"))])
    DG.arrow(ax, [(right("ctx"), mid("ctx") + 0.06), (bus_r, mid("ctx") + 0.06), (bus_r, mid("trn")),
                  (right("trn"), mid("trn"))])
    DG.arrow(ax, [(bus_r, 0.52), (cx("th") + 0.22, 0.52), (cx("th") + 0.22, top("th"))])
    # striatum to pallidum (inhibitory)
    DG.arrow(ax, [(cx("d1"), bot("d1")), (cx("d1"), top("gpi"))], **inh)
    DG.arrow(ax, [(cx("d2"), bot("d2")), (cx("gpe"), top("gpe"))], **inh)
    # GPe and STN
    DG.arrow(ax, [(right("gpe"), mid("gpe") + 0.07), (left("stn"), mid("stn") + 0.07)], **inh)
    DG.arrow(ax, [(left("stn"), mid("stn") - 0.07), (right("gpe"), mid("gpe") - 0.07)])
    DG.arrow(ax, [(cx("gpe") - 0.2, bot("gpe")), (cx("gpe") - 0.2, mid("gpi") + 0.07), (right("gpi"), mid("gpi") + 0.07)],
             **inh)
    DG.arrow(ax, [(cx("stn"), bot("stn")), (cx("stn"), mid("gpi") - 0.07), (right("gpi"), mid("gpi") - 0.07)])
    # GPi/SNr to thalamic relay (inhibitory), relay and TRN
    DG.arrow(ax, [(cx("gpi"), bot("gpi")), (cx("gpi"), mid("th") + 0.05), (left("th"), mid("th") + 0.05)], **inh)
    DG.arrow(ax, [(right("th"), mid("th") + 0.07), (left("trn"), mid("trn") + 0.07)])
    DG.arrow(ax, [(left("trn"), mid("trn") - 0.07), (right("th"), mid("th") - 0.07)], **inh)
    # thalamic relay to cortex and striatum (excitatory)
    DG.arrow(ax, [(left("th"), mid("th") - 0.08), (bus_l, mid("th") - 0.08), (bus_l, mid("ctx")),
                  (left("ctx"), mid("ctx"))])
    DG.arrow(ax, [(bus_l, mid("d1")), (left("d1"), mid("d1"))])
    DG.arrow(ax, [(bus_l, 2.14), (cx("d2") - 0.22, 2.14), (cx("d2") - 0.22, top("d2"))])
    # self-inhibition of the striatal populations and the GPe
    for k in ("d1", "d2", "gpe"):
        ax.text(right(k) - 0.02, mid(k), "$\\circlearrowleft$", fontsize=PS.FONT, ha="right", va="center", zorder=4)
    # brainstem input, stimulation input and sensed signal
    DG.arrow(ax, [(cx("th") - 0.22, -0.15), (cx("th") - 0.22, bot("th"))])
    ax.text(cx("th") - 0.28, -0.11, "Brainstem input", fontsize=PS.FONT, ha="right", va="center")
    DG.arrow(ax, [(right("stn") + 0.36, mid("stn") + 0.07), (right("stn"), mid("stn") + 0.07)])
    ax.text(right("stn") + 0.04, mid("stn") + 0.12, "Stimulation", fontsize=PS.FONT, ha="left", va="bottom")
    DG.arrow(ax, [(right("stn"), mid("stn") - 0.07), (right("stn") + 0.36, mid("stn") - 0.07)])
    ax.text(right("stn") + 0.04, mid("stn") - 0.12, "Sensed LFP", fontsize=PS.FONT, ha="left", va="top")
    # legend of the projection types
    for y, name in ((0.92, "excitatory"), (0.77, "inhibitory"), (0.62, "self-inhibition")):
        if name == "self-inhibition":
            ax.text(3.05, y, "$\\circlearrowleft$", fontsize=PS.FONT, ha="center", va="center")
        else:
            DG.arrow(ax, [(2.94, y), (3.15, y)], **(inh if name == "inhibitory" else {}))
        ax.text(3.2, y, name, fontsize=PS.FONT, ha="left", va="center")


def main():
    lib = dict(np.load(ROOT / "results" / "patients" / "model_library.npz"))
    chi = json.loads((ROOT / "results" / "patients" / "anchor_background.json").read_text())["chi"]
    pk, hdb = feature_table(lib, chi)
    an = pd.read_csv(ROOT / "results" / "patients" / "anchor.csv")

    fig = plt.figure(figsize=(PS.PAGE_W, 2.3))
    ax_a = fig.add_axes([0.0, 0.015, 0.505, 0.94])
    ax_b = fig.add_axes([0.595, 0.165, 0.39, 0.615])

    circuit(ax_a)
    PS.panel(ax_a, "a", x=0.012, y=0.955)

    # (b) peak height over (c, s)
    cg, sg = np.unique(lib["c"]), np.round(np.arange(-1.0, 1.101, 0.025), 3)
    Z = np.full((len(sg), len(cg)), np.nan)
    for c_, s_, h_ in zip(lib["c"], lib["s"], hdb):
        Z[int(np.argmin(np.abs(sg - s_))), int(np.argmin(np.abs(cg - c_)))] = h_
    U = np.zeros_like(Z)
    for c_, s_ in zip(lib["unstable_c"], lib["unstable_s"]):
        U[int(np.argmin(np.abs(sg - s_))), int(np.argmin(np.abs(cg - c_)))] = 1.0
    # lowest unstable severity for each delay scale (step edge of the grid)
    edge_c, edge_s = [], []
    for j, c_ in enumerate(cg):
        k = np.flatnonzero(U[:, j] > 0)
        lo = sg[k].min() - 0.0125 if len(k) else 1.1125
        edge_c += [c_ - 0.025, c_ + 0.025]
        edge_s += [lo, lo]
    ax_b.fill_between(edge_c, edge_s, 1.1125, step=None, color="0.78", lw=0, zorder=1)
    ax_b.plot(edge_c, edge_s, color="0.25", lw=PS.LW, zorder=2)
    cs = ax_b.contour(cg, sg, Z, levels=LEVELS, colors="0.35", linewidths=PS.LW, zorder=1.5)
    ax_b.clabel(cs, fmt=lambda x: f"{x:g} dB", fontsize=PS.FONT, inline_spacing=2,
                manual=[(1.1, -0.35), (1.46, 0.17), (1.42, 0.46), (1.12, 0.78), (0.78, 0.9)])
    for co in ("dusseldorf", "madrid"):
        x = an[an.cohort == co]
        ax_b.plot(x.c, x.s_off, "o", ms=2.6, color=PS.COLORS[co], mew=0, ls="none",
                  label=f"{PS.LABELS[co]}, {len(x)}", zorder=3, clip_on=False)
    ax_b.plot([1, 1, 1], [-1, 0, 1], "s", ms=4, mfc="none", mec="black", mew=0.7, ls="none", zorder=3.5,
              clip_on=False, label="Reference states")
    ax_b.text(1.69, 0.99, "unstable", fontsize=PS.FONT, ha="center", va="center", zorder=4)
    ax_b.set_xlim(0.475, 1.825)
    ax_b.set_ylim(-1.03, 1.1125)
    ax_b.set_xlabel("Delay scale $c$")
    ax_b.set_ylabel("Severity $s$")
    for s_ in (-1.0, 0.0, 1.0):
        ax_b.axhline(s_, color=PS.COLORS["guide"], lw=0.5, ls=(0, (1, 2)), zorder=0.5)
    ax_b.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.2, frameon=True,
                facecolor="white", edgecolor="none", framealpha=1, title="Anchors, off medication",
                title_fontsize=PS.FONT, fontsize=PS.FONT)
    top = ax_b.secondary_xaxis("top")
    # beta peak frequency of the library at s = 0.5 for selected delay scales
    ticks = (0.6, 0.8, 1.0, 1.2, 1.5, 1.8)
    labs = []
    for c_ in ticks:
        k = np.flatnonzero(np.isclose(lib["c"], c_) & np.isclose(lib["s"], 0.5))[0]
        labs.append(f"{pk[k]:g}")
    top.set_xticks(ticks)
    top.set_xticklabels(labs)
    top.set_xlabel("Beta peak frequency at $s = 0.5$ (Hz)", labelpad=3)
    ax_b.text(-0.15, 1.19, "(b)", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=PS.FONT)
    PS.save(fig, ROOT / "figures" / "fig_model")
    print("peak frequency at s = 0.5:", dict(zip(ticks, labs)))
    stable = np.isfinite(Z)
    labels = {"contour_levels_db": list(LEVELS),
              "peak_hz_at_s05": {f"{c_:g}": float(v_) for c_, v_ in zip(ticks, labs)},
              "library_entries": int(stable.sum()), "library_peak_db_max": round(float(np.nanmax(Z)), 1),
              "lowest_unstable_s_min": round(float(min(lib["unstable_s"])), 3),
              "anchors": {co: int((an.cohort == co).sum()) for co in ("dusseldorf", "madrid")},
              "delay_scales_without_instability_max": float(max(c_ for j, c_ in enumerate(cg) if not U[:, j].any()))}
    (ROOT / "figures" / "fig_model_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(labels)


if __name__ == "__main__":
    main()
