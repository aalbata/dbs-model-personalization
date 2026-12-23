"""Simulate the mean-field model in the three reference states of the
severity axis (healthy, parkinsonian steady state, parameter set with a
20-Hz limit cycle) at delay scale 1 and print, for each state, the stability
of the fixed point and the standard deviation and beta peak of the STN
potential.

Usage: python examples/reference_states.py
Simulates 8 s of model time per state (about one minute in total)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL  # noqa: E402
from twin.cohort import severity_params  # noqa: E402
from twin.linear import fixed_point_one, rightmost_mode  # noqa: E402
from twin.model import simulate  # noqa: E402
from twin.spectra import psd  # noqa: E402

STATES = ((-1.0, "healthy"), (0.0, "parkinsonian steady state"), (1.0, "20-Hz limit-cycle set"))
T_SIM, BURN, NOISE_SD, SEED = 8.0, 2.0, 2.0, 1


def main():
    every = int(round(1.0 / (CL.FS * CL.DT)))
    for s, name in STATES:
        q = {k: float(v[0]) for k, v in severity_params(s).items()}
        q["ct_scale"] = 1.0
        phi = fixed_point_one(q)
        growth, freq = rightmost_mode(q, phi, fmin=2.0, fmax=60.0)
        t, rec = simulate(q, T_SIM, dt=CL.DT, B=1, noise_sd=NOISE_SD, seed=SEED, record=("Vz",), burn=BURN,
                          record_every=every)
        v = rec["Vz"][:, 0]
        f, P = psd(v - v.mean(), float(CL.FS))
        band = (f >= 13) & (f <= 30)
        print(f"s = {s:+.0f} ({name}): fixed point {'stable' if growth < 0 else 'unstable'}, "
              f"least damped mode {freq:.1f} Hz, SD of the STN potential {np.std(v):.3f} mV, "
              f"largest 13 to 30 Hz power at {f[band][np.argmax(P[band])]:.1f} Hz")


if __name__ == "__main__":
    main()
