"""Amplitude rules that use the calibration features directly, without the
individualized model; both set a constant stimulation amplitude.

Probe-ratio rule (rule1): the envelope ratios of the three probe steps
(study.PROBE_U, ratio 1 at 0 mV) are interpolated linearly in amplitude and
extrapolated to U_MAX with the slope of the last segment (clipped at 0). The
amplitude is the smallest value on a 0.05-mV grid at which the ratio is at or
below the target rho, or U_MAX if the target is not reached. rho is one
population parameter.

Calibration-feature rule (rule2): amplitude = clip(a0 + a1 z1 + a2 z2 + a3 z3,
0, U_MAX), where z1, z2 and z3 are the off-medication peak height, the
on-medication peak height and the mean log probe ratio, standardized with the
development-cohort means and standard deviations. a0 to a3 are population
parameters."""
import numpy as np

from . import closedloop as CL
from .bo import Box
from .study import PROBE_U

RULE_BOX = {
    "rule1": Box([("rho", 0.2, 1.0, "lin")]),
    "rule2": Box([("a0", 0.0, CL.U_MAX, "lin"), ("a1", -3.0, 3.0, "lin"), ("a2", -3.0, 3.0, "lin"),
                  ("a3", -3.0, 3.0, "lin")]),
}
GRID = np.round(np.arange(0.0, CL.U_MAX + 1e-9, 0.05), 2)


def probe_curve(cal):
    """Interpolated envelope ratio (patients x GRID) from the probe ratios."""
    x = np.concatenate([[0.0], PROBE_U])
    r = np.column_stack([np.ones(len(cal))] + [cal[f"r{k}"].values for k in range(len(PROBE_U))])
    out = np.empty((len(cal), GRID.size))
    for j in range(len(cal)):
        y = np.interp(GRID, x, r[j])
        slope = (r[j, -1] - r[j, -2]) / (x[-1] - x[-2])
        beyond = GRID > x[-1]
        y[beyond] = r[j, -1] + slope * (GRID[beyond] - x[-1])
        out[j] = np.maximum(y, 0.0)
    return out


def features(cal):
    """Calibration features of rule2 (unstandardized)."""
    lr = np.log(cal[[f"r{k}" for k in range(len(PROBE_U))]].values.clip(1e-3)).mean(1)
    return np.column_stack([cal.peak_db_off.values, cal.peak_db_on.values, lr])


def standardization(cal_dev):
    f = features(cal_dev)
    return dict(mean=f.mean(0).tolist(), sd=f.std(0, ddof=1).tolist())


def amplitude(rule, prm, cal, std=None):
    """Constant amplitude (mV) per patient for rule parameters prm (scalars or
    arrays of length 1)."""
    p = {k: float(np.asarray(v).ravel()[0]) for k, v in prm.items()}
    if rule == "rule1":
        below = probe_curve(cal) <= p["rho"]
        first = np.where(below.any(1), below.argmax(1), GRID.size - 1)
        a = np.where(below.any(1), GRID[first], CL.U_MAX)
        return a.astype(float)
    z = (features(cal) - np.asarray(std["mean"])) / np.asarray(std["sd"])
    a = p["a0"] + p["a1"] * z[:, 0] + p["a2"] * z[:, 1] + p["a3"] * z[:, 2]
    return np.clip(a, 0.0, CL.U_MAX)
