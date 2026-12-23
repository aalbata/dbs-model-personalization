"""Shapes for flowcharts and block diagrams: one shape and one vertical color
gradient (top to bottom) per role, thin borders, thin dark arrows and black
text."""
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from . import plotstyle as PS

ROLES = {
    "terminal": ("#F8D5E6", "#E07BAE", "#C0558E"),    # start or end: rounded rectangle
    "process": ("#B8E3DA", "#5FB3A3", "#3F8F80"),     # main process: rectangle
    "secondary": ("#C6E0FF", "#66AAFF", "#4A86D6"),   # alternative process: stadium
    "alternative": ("#D6D3F2", "#8F89DD", "#6C66B8"),  # alternative process: hexagon
    "decision": ("#C3E3A8", "#7DB84E", "#5E9A35"),    # decision: diamond
    "display": ("#FFD9B0", "#FF9F40", "#E07B1A"),     # output to the user: display shape
    "data": ("#FFF2B3", "#FFD54F", "#D6B03A"),        # input or output of data: parallelogram
    "document": ("#E6D5EE", "#A780BF", "#8A63A3"),    # files or datasets: wavy bottom
    "loop": ("#B8E3DA", "#5FB3A3", "#3F8F80"),        # start or end of a loop: clipped corners
}
ARROW = "#222222"


def _arc(cx, cy, r, a0, a1, n=10):
    a = np.radians(np.linspace(a0, a1, n))
    return list(zip(cx + r * np.cos(a), cy + r * np.sin(a)))


def outline(role, x, y, w, h, aspect=1.0):
    """Closed outline (list of points) of the shape of a role in the box with
    lower left corner (x, y), width w and height h. aspect is the ratio of a
    horizontal to a vertical data unit in inches, used for round corners."""
    if role == "process":
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    if role in ("terminal", "secondary"):
        r = (0.5 if role == "secondary" else 0.3) * h
        rx = r / aspect
        pts = []
        for cx, cy, a0 in ((x + w - rx, y + r, -90), (x + w - rx, y + h - r, 0), (x + rx, y + h - r, 90),
                           (x + rx, y + r, 180)):
            a = np.radians(np.linspace(a0, a0 + 90, 10))
            pts += list(zip(cx + rx * np.cos(a), cy + r * np.sin(a)))
        return pts
    if role == "alternative":
        d = 0.5 * h / aspect * 0.6
        return [(x + d, y), (x + w - d, y), (x + w, y + h / 2), (x + w - d, y + h), (x + d, y + h), (x, y + h / 2)]
    if role == "decision":
        return [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
    if role == "data":
        d = 0.35 * h / aspect
        return [(x + d, y + h), (x + w, y + h), (x + w - d, y), (x, y)]
    if role == "display":
        d = 0.45 * h / aspect
        a = np.radians(np.linspace(-90, 90, 16))
        right = list(zip(x + w - d + d * np.cos(a), y + h / 2 + (h / 2) * np.sin(a)))
        return [(x, y + h / 2), (x + d, y)] + right + [(x + d, y + h)]
    if role == "document":
        t = np.linspace(0, 1, 30)
        wave = list(zip(x + w * (1 - t), y + 0.1 * h + 0.1 * h * np.sin(2 * np.pi * t)))
        return [(x, y + h), (x + w, y + h)] + wave
    if role == "loop":
        d = 0.3 * h
        dx = d / aspect
        return [(x + dx, y), (x + w - dx, y), (x + w, y + d), (x + w, y + h - d), (x + w - dx, y + h),
                (x + dx, y + h), (x, y + h - d), (x, y + d)]
    raise ValueError(role)


def shape(ax, role, x, y, w, h, text=None, aspect=1.0, fontsize=None, zorder=2, linespacing=1.15):
    """Draw the gradient-filled shape of a role with centered black text."""
    top, bottom, edge = ROLES[role]
    pts = outline(role, x, y, w, h, aspect)
    path = Path(pts + [pts[0]], [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1) + [Path.CLOSEPOLY])
    patch = PathPatch(path, facecolor="none", edgecolor=edge, lw=PS.LW, zorder=zorder + 0.2)
    c0 = np.array(matplotlib_rgb(top))
    c1 = np.array(matplotlib_rgb(bottom))
    grad = np.linspace(0, 1, 64)[:, None, None] * (c1 - c0) + c0
    im = ax.imshow(grad, extent=(x, x + w, y, y + h), origin="upper", aspect="auto", zorder=zorder,
                   interpolation="bicubic")
    ax.add_patch(patch)
    im.set_clip_path(patch)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="black",
                fontsize=fontsize or PS.FONT, zorder=zorder + 0.4, linespacing=linespacing)
    return patch


def matplotlib_rgb(c):
    from matplotlib.colors import to_rgb
    return to_rgb(c)


def arrow(ax, pts, head=True, style="-|>", ls="-", zorder=1.5, color=ARROW, lw=None, bar=None):
    """Polyline through pts ending in an arrow head (excitatory or generic
    connection), or, with bar set to a half-length in data units, in a short
    solid bar perpendicular to the last segment (inhibitory connection)."""
    xs, ys = zip(*pts)
    lw = PS.LW + 0.1 if lw is None else lw
    if bar is not None:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", zorder=zorder)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        d = np.hypot(x1 - x0, y1 - y0)
        nx, ny = -(y1 - y0) / d, (x1 - x0) / d
        ax.plot([x1 - bar * nx, x1 + bar * nx], [y1 - bar * ny, y1 + bar * ny], color=color, lw=lw + 0.5, ls="-",
                solid_capstyle="butt", zorder=zorder + 0.9)
        return
    if len(pts) > 2 or not head:
        ax.plot(xs[:len(xs) - (1 if head else 0)], ys[:len(ys) - (1 if head else 0)], color=color, lw=lw, ls=ls,
                solid_capstyle="butt", solid_joinstyle="miter", zorder=zorder)
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle=style, lw=lw, color=color, shrinkA=0, shrinkB=0, mutation_scale=6,
                                    ls=ls), zorder=zorder)
