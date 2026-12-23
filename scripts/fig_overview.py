"""Figure: study design as a flowchart. Recordings anchor the virtual patients
(ground truth); a calibration protocol observed through the sensed signal
identifies an individualized model, on which the policy is tuned; the
verification step compares one patient trial of the model-tuned and of the
population policy; every configuration is deployed on the virtual patient.
Shapes follow one role each: datasets (wavy bottom), main steps (rectangle),
data (parallelogram), decision (diamond), comparators (stadium) and the
reported outcome (display).
Usage: python scripts/fig_overview.py  (writes figures/fig_overview.pdf/.png)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import plotstyle as PS  # noqa: E402
from twin import diagram as DG  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

W, H = PS.PAGE_W, 3.09


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fs = PS.FONT

    def lab(x, y, s, **kw):
        ax.text(x, y, s, fontsize=PS.FONT, color="black", **kw)

    # region: steps that run on the individualized model only
    ax.add_patch(FancyBboxPatch((3.27, 0.74), 3.76, 1.54, boxstyle="round,pad=0.0,rounding_size=0.06",
                                lw=PS.LW, ls=(0, (4, 3)), edgecolor="0.35", facecolor="none", zorder=0.5))
    lab(6.97, 0.765, "Simulations of the individualized model, no patient trial", ha="right", va="bottom")

    # row A: ground truth
    DG.shape(ax, "document", 0.07, 2.42, 1.72, 0.64,
             "Resting STN recordings\nD\u00fcsseldorf, 40 hemispheres\nMadrid, 34 hemispheres", fontsize=fs)
    DG.shape(ax, "process", 2.2, 2.51, 1.95, 0.48,
             "Anchoring\nbeta peak frequency and height\nmatched to a model library", fontsize=fs)
    DG.shape(ax, "process", 4.56, 2.51, 2.47, 0.48,
             "Virtual patient (ground truth)\nmodel instance with anchored $c$, $s_\\mathrm{off}$, $s_\\mathrm{on}$\n"
             "and hidden traits $g$, $\\Delta\\theta$, $\\sigma_\\mathrm{n}$, $\\kappa$", fontsize=fs)
    DG.arrow(ax, [(1.79, 2.75), (2.2, 2.75)])
    DG.arrow(ax, [(4.15, 2.75), (4.56, 2.75)])

    # row B: calibration and identification
    DG.shape(ax, "process", 0.07, 1.72, 1.42, 0.48,
             "Calibration protocol\n200 s, sensed signal only\nrest off, probes, rest on", fontsize=fs)
    DG.shape(ax, "data", 1.72, 1.75, 1.4, 0.42,
             "Calibration features\n$f_\\mathrm{p}$, $h_\\mathrm{off}$, $h_\\mathrm{on}$, $\\psi_1$ to $\\psi_3$",
             fontsize=fs)
    DG.shape(ax, "process", 3.38, 1.72, 1.66, 0.48,
             "Identification\nstep 1, library gives $\\hat{c}$, $\\hat{s}_\\mathrm{off}$, $\\hat{s}_\\mathrm{on}$\n"
             "step 2, BO gives $\\Delta s$, $\\hat{g}$", fontsize=fs)
    DG.shape(ax, "process", 5.3, 1.72, 1.66, 0.48,
             "Individualized model\nmodel instance with the\nestimates, nominal traits", fontsize=fs)
    DG.arrow(ax, [(5.8, 2.51), (5.8, 2.35), (0.78, 2.35), (0.78, 2.20)])
    DG.arrow(ax, [(1.49, 1.96), (1.79, 1.96)])
    DG.arrow(ax, [(3.05, 1.96), (3.38, 1.96)])
    DG.arrow(ax, [(5.04, 1.96), (5.3, 1.96)])

    # row C: tuning and verification
    DG.shape(ax, "process", 5.3, 0.98, 1.66, 0.48,
             "Policy tuning by BO\n12, 30 or 40 simulated\nmedication cycles", fontsize=fs)
    DG.shape(ax, "data", 3.52, 1.01, 1.48, 0.42, "Model-tuned policy\n(per patient)", fontsize=fs)
    DG.shape(ax, "decision", 1.62, 0.86, 1.56, 0.72, "Lower cost\nin one trial\nof each?", fontsize=fs)
    DG.shape(ax, "data", 0.07, 1.01, 1.34, 0.42, "Population policy\n(development cohort)", fontsize=fs)
    DG.arrow(ax, [(6.13, 1.72), (6.13, 1.46)])
    DG.arrow(ax, [(5.3, 1.22), (4.92, 1.22)])
    DG.arrow(ax, [(3.6, 1.22), (3.18, 1.22)])
    DG.arrow(ax, [(1.33, 1.22), (1.62, 1.22)])
    lab(2.4, 1.595, "Verification, 2 patient trials", ha="center", va="bottom")

    # row D: deployment and outcome
    DG.shape(ax, "secondary", 0.07, 0.05, 2.55, 0.42,
             "Comparators: fixed amplitude, rules (0 trials),\ntitration (3 or 5), direct optimization (5 to 60)",
             fontsize=fs)
    DG.shape(ax, "process", 2.95, 0.05, 2.3, 0.42,
             "Deployment on the virtual patient\nfour medication cycles, unused noise", fontsize=fs)
    DG.shape(ax, "display", 5.55, 0.05, 1.48, 0.42, "Deployed cost\n$J = B + \\lambda U + wD$", fontsize=fs)
    DG.arrow(ax, [(2.4, 0.86), (2.4, 0.66), (3.5, 0.66), (3.5, 0.47)])
    lab(2.46, 0.68, "verified policy", ha="left", va="bottom")
    DG.arrow(ax, [(4.26, 1.01), (4.26, 0.47)])
    lab(4.31, 0.56, "model-tuned policy", ha="left", va="bottom")
    DG.arrow(ax, [(0.6, 1.01), (0.6, 0.56), (3.15, 0.56), (3.15, 0.47)])
    lab(0.66, 0.58, "population policy", ha="left", va="bottom")
    DG.arrow(ax, [(2.62, 0.26), (2.95, 0.26)])
    DG.arrow(ax, [(5.25, 0.26), (5.55, 0.26)])
    PS.save(fig, ROOT / "figures" / "fig_overview")


if __name__ == "__main__":
    main()
