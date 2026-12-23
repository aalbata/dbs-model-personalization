"""Common figure style: vector PDF at column or page width, serif lettering of
8 pt (STIX fonts shipped with Matplotlib), thin lines, lower-case panel
letters in parentheses and one fixed color and marker per configuration and
cohort across all figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W = 3.45    # in, single column
PAGE_W = 7.1    # in, two columns
FONT = 8        # pt, all lettering
LW = 0.6        # pt, axes and guide lines

COLORS = {
    "none": "#8c8c8c",
    "guide": "#b0b0b0",
    "population": "#1f4e9c",
    "twin": "#b22222",
    "checked": "#d9822b",
    "fixed": "#c2408f",
    "titration": "#6b4c2a",
    "rule1": "#7a7a00",
    "rule2": "#4b3b8f",
    "refined": "#4b3b8f",
    "direct": "#1a7a3a",
    "reference": "#000000",
    "dusseldorf": "#5b3f99",
    "madrid": "#c05a00",
    "synthetic": "#5a5a5a",
    "stress": "#0f7f8f",
    "cal_replicate": "#4b3b8f",
    "stale": "#6b4c2a",
    "stale_recal": "#0f7f8f",
}
LABELS = {
    "none": "No stimulation",
    "population": "Population",
    "twin": "Model-tuned",
    "checked": "Verified",
    "fixed": "Fixed",
    "reference": "Reference",
    "continuous": "Continuous",
    "single": "Single threshold",
    "dual": "Dual threshold",
    "dusseldorf": "D\u00fcsseldorf",
    "madrid": "Madrid",
    "dev": "Development",
    "test": "Test",
    "synth": "Resampled",
    "stress": "Mismatch",
}
MINUS = "\u2212"


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT,
        "axes.labelsize": FONT,
        "axes.titlesize": FONT,
        "xtick.labelsize": FONT,
        "ytick.labelsize": FONT,
        "legend.fontsize": FONT,
        "axes.linewidth": LW,
        "lines.linewidth": 0.9,
        "lines.markeredgewidth": LW,
        "patch.linewidth": LW,
        "errorbar.capsize": 0,
        "xtick.major.width": LW,
        "ytick.major.width": LW,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def num(v, nd=3):
    """Fixed-point label with a true minus sign."""
    return f"{v:.{nd}f}".replace("-", MINUS)


def pct(frac):
    """Share in percent rounded to the nearest integer, halves up."""
    import numpy as np
    return int(np.floor(100.0 * frac + 0.5 + 1e-9))


def panel(ax, letter, title=None, x=0.0, y=1.03):
    """Panel letter in parentheses at the upper left of an axes, followed by an
    optional title."""
    s = f"({letter.lower()})" + (f" {title}" if title else "")
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT)


def save(fig, path):
    """Save as PDF (vector) and PNG (inspection copy) with neutral metadata."""
    meta = {"Creator": "Matplotlib", "Author": None, "Title": None, "Subject": None, "Keywords": None,
            "CreationDate": None}
    fig.savefig(str(path) + ".pdf", metadata=meta)
    fig.savefig(str(path) + ".png", dpi=300, metadata={"Software": None})
    plt.close(fig)
