"""Supplementary figure: calibration length and disease progression.
(a) Test cohort, dual threshold: cohort median of the cost (mean over the
evaluation seeds of each patient; participant-cluster bootstrap 95% CI) of the
model-tuned and verified policies identified from calibrations with 30, 60
and 120 s of rest per medication state, and of the population policy with the
same sensing calibration.
(b) Disease progression (severities raised after personalization),
development and test cohorts: the original model-tuned policy with the
original and with recalibrated sensing, the policy of the re-identified model
and the population policy (no stimulation is written to the CSV file only).
The plotted medians are written above each group in (a) and next to the
markers in (b).
Usage: python scripts/fig_sensitivity.py  (writes figures/fig_sensitivity.pdf/.png,
figures/fig_sensitivity_labels.json and results/analysis/sensitivity.csv)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import plotstyle as PS  # noqa: E402
from twin.stats import cluster_bootstrap_ci, participant  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

REST = (("test_rest30", 30), ("test", 60), ("test_rest120", 120))
DRIFT = (("stale", "Original", PS.COLORS["stale"]),
         ("stale_recalibrated", "Original,\nrecalibrated", PS.COLORS["stale_recal"]),
         ("updated", "Re-identified", PS.COLORS["twin"]),
         ("population", "Population", PS.COLORS["population"]))


def med_ci(x, groups):
    lo, hi = cluster_bootstrap_ci(x, groups)
    return float(np.median(x)), lo, hi


def groups_of(co):
    return pd.read_csv(ROOT / "results" / co / "patients.csv").set_index("pid").source.map(participant)


def main():
    rows = []
    for co, sec in REST:
        ev = pd.read_csv(ROOT / "results" / co / "evaluation.csv")
        ev = ev[(ev.family == "dual") & np.isclose(ev.lam, 0.5)]
        g = groups_of(co)
        for m in ("twin", "checked_ind", "population"):
            J = ev[ev.method == m].groupby("pid").J.mean()
            rows.append(dict(panel="rest", cohort=co, rest_s=sec, config=m, n=len(J),
                             **dict(zip(("median", "lo", "hi"), med_ci(J.values, g.reindex(J.index).values)))))
    for co in ("dev", "test"):
        de = pd.read_csv(ROOT / "results" / co / "drift_evaluation.csv")
        g = groups_of(co)
        for key in ["none"] + [k for k, _, _ in DRIFT]:
            J = de[de.config == key].groupby("pid").J.mean()
            rows.append(dict(panel="drift", cohort=co, rest_s=np.nan, config=key, n=len(J),
                             **dict(zip(("median", "lo", "hi"), med_ci(J.values, g.reindex(J.index).values)))))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "analysis" / "sensitivity.csv", index=False, lineterminator="\n")
    fig, axs = plt.subplots(1, 2, figsize=(PS.PAGE_W, 2.9),
                            gridspec_kw=dict(wspace=0.22, width_ratios=[1, 1.45], left=0.075, right=0.99, top=0.92,
                                             bottom=0.24))
    labels = {}
    ax = axs[0]
    for row, (m, col, off, lab) in enumerate((("population", PS.COLORS["population"], -0.2, "Population"),
                                              ("twin", PS.COLORS["twin"], 0.0, "Model-tuned"),
                                              ("checked_ind", PS.COLORS["checked"], 0.2, "Verified"))):
        x = df[(df.panel == "rest") & (df.config == m)].sort_values("rest_s")
        xx = np.arange(len(x)) + off
        ax.errorbar(xx, x["median"], yerr=[x["median"] - x.lo, x.hi - x["median"]], fmt="o", ms=3,
                    lw=PS.LW, elinewidth=PS.LW, color=col, label=lab)
        # row of the medians above the three groups of markers
        y = 0.975 - 0.07 * row
        ax.text(-1.32, y, lab, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=PS.FONT)
        for i, (_, r) in enumerate(x.iterrows()):
            labels[f"rest|{m}|{int(r.rest_s)}"] = round(float(r["median"]), 3)
            ax.text(i, y, f"{r['median']:.3f}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=PS.FONT)
    ax.set_xticks(range(len(REST)))
    ax.set_xticklabels([str(sec) for _, sec in REST])
    ax.set_xlim(-1.4, len(REST) - 0.5)
    ax.set_ylim(0.30, 0.72)
    ax.set_xlabel("Rest per medication state (s)")
    ax.set_ylabel("Median cost $J$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=1.2, handletextpad=0.3,
              columnspacing=0.8)
    ax = axs[1]
    for ci, (co, marker) in enumerate((("dev", "s"), ("test", "o"))):
        x = df[(df.panel == "drift") & (df.cohort == co)].set_index("config")
        for k, (key, lab, col) in enumerate(DRIFT):
            r = x.loc[key]
            xx = k + (ci - 0.5) * 0.3
            ax.errorbar(xx, r["median"], yerr=[[r["median"] - r.lo], [r.hi - r["median"]]],
                        fmt=marker, ms=3.5, color=col, elinewidth=PS.LW)
            labels[f"drift|{co}|{key}"] = round(float(r["median"]), 3)
            ax.annotate(f"{r['median']:.3f}", (xx, r["median"]), xytext=(-3 if ci == 0 else 3, 0),
                        textcoords="offset points", ha="right" if ci == 0 else "left", va="center",
                        fontsize=PS.FONT)
    ax.set_xticks(range(len(DRIFT)))
    # first lines on a common baseline, second line written below its tick
    pad, line = 9.0, 8.2
    ax.set_xticklabels([lab.split("\n")[0] for _, lab, _ in DRIFT], va="baseline")
    ax.tick_params(axis="x", pad=pad)
    for k, (_, lab, _) in enumerate(DRIFT):
        if "\n" in lab:
            ax.annotate(lab.split("\n")[1], (k, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -pad - line),
                        textcoords="offset points", ha="center", va="baseline", fontsize=PS.FONT)
    ax.set_xlim(-0.6, len(DRIFT) - 0.4)
    ax.set_ylabel("Median cost $J$ after progression")
    ax.legend(handles=[plt.Line2D([], [], color="0.3", marker=m, ls="none", ms=3.5, label=PS.LABELS[c] + " cohort")
                       for c, m in (("dev", "s"), ("test", "o"))], loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=2)
    PS.panel(axs[0], "a", "Calibration length, test cohort, dual threshold", x=0.0)
    PS.panel(axs[1], "b", "Disease progression, dual threshold", x=0.0)
    PS.save(fig, ROOT / "figures" / "fig_sensitivity")
    (ROOT / "figures" / "fig_sensitivity_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(labels)


if __name__ == "__main__":
    main()
