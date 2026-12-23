"""Figure: the three reference states of the severity axis at delay scale
c = 1 with the nominal brainstem noise: healthy (s = -1), parkinsonian steady
state (s = 0) and the parameter set with a 20-Hz limit cycle (s = 1).
(a) STN potential, deviations from the mean, offset for display, with the
standard deviation of each trace.
(b) Welch spectra of the same simulations.
Usage: python scripts/fig_states.py [--simulate]
Without --simulate the traces are read from results/model/reference_states.npz
and .csv when they exist; otherwise they are simulated and both files are
written. Writes figures/fig_states.pdf/.png and figures/fig_states_labels.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, plotstyle as PS, study  # noqa: E402
from twin.cohort import severity_params  # noqa: E402
from twin.linear import fixed_point_one, rightmost_mode  # noqa: E402
from twin.model import simulate  # noqa: E402
from twin.spectra import psd  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402

STATES = ((-1.0, "Healthy", "0.45"), (0.0, "Parkinsonian steady state", PS.COLORS["population"]),
          (1.0, "20-Hz limit cycle", PS.COLORS["twin"]))
NAMES = ("Healthy", "Parkinsonian steady state", "20-Hz limit-cycle set")
T_SIM, BURN, SEED = 70.0, 10.0, 1
CACHE = ROOT / "results" / "model" / "reference_states.npz"


def reference_states():
    """Simulate the three reference states at c = 1 (step and noise of the
    study) and cache the STN potential sampled at 1 kHz."""
    if CACHE.exists() and "--simulate" not in sys.argv:
        d = np.load(CACHE)
        return d["t"], d["v"], pd.read_csv(CACHE.with_suffix(".csv"))
    rows, traces = [], []
    for s, name, _ in STATES:
        q = {k: float(v[0]) for k, v in severity_params(s).items()}
        q["ct_scale"] = 1.0
        phi = fixed_point_one(q)
        growth, freq = rightmost_mode(q, phi, fmin=2.0, fmax=60.0)
        t, rec = simulate(q, T_SIM, dt=CL.DT, B=1, noise_sd=study.NOMINAL["noise"], seed=SEED, record=("Vz", "z"),
                          burn=BURN, record_every=int(round(1.0 / (CL.FS * CL.DT))))
        v = rec["Vz"][:, 0]
        f, P = psd(v - v.mean(), float(CL.FS))
        band = (f >= 13) & (f <= 30)
        rows.append(dict(s=s, state=name, stn_rate_fixed_point=phi[5], growth_rate=growth,
                         mode_hz=freq, stn_rate_mean=rec["z"][:, 0].mean(), v_mean=v.mean(), v_sd=v.std(),
                         beta_peak_hz=f[band][np.argmax(P[band])]))
        traces.append(v)
    df = pd.DataFrame(rows)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, t=t, v=np.array(traces))
    df.to_csv(CACHE.with_suffix(".csv"), index=False, float_format="%.6g", lineterminator="\n")
    return t, np.array(traces), df


def main():
    t, v, df = reference_states()
    fig = plt.figure(figsize=(6.9, 2.3))
    ax_a = fig.add_axes([0.065, 0.185, 0.40, 0.715])
    ax_b = fig.add_axes([0.585, 0.185, 0.40, 0.715])

    # (a) time series
    sel = (t >= BURN + 20.0) & (t <= BURN + 20.5)
    tt = (t[sel] - t[sel][0]) * 1e3
    offs = (2.6, 1.9, 0.0)
    for (s, _, col), name, x, off, (_, r) in zip(STATES, NAMES, v, offs, df.iterrows()):
        ax_a.plot(tt, x[sel] - x.mean() + off, color=col, lw=0.8)
        lab = f"{name}, $s = {PS.num(s, 0)}$, SD {r.v_sd:.3f} mV" if s < 1 else \
            f"{name}, $s = 1$, SD {r.v_sd:.2f} mV, peak at {r.beta_peak_hz:.1f} Hz"
        ax_a.text(8, off + (0.1 if s < 1 else 1.0), lab, fontsize=PS.FONT, ha="left", va="bottom", color="black")
    ax_a.set_xlim(0, 510)
    ax_a.set_ylim(-1.45, 3.25)
    ax_a.set_yticks([-1, 0, 1])
    ax_a.set_xlabel("Time (ms)")
    ax_a.set_ylabel("STN potential deviation (mV)")
    ax_a.yaxis.set_label_coords(-0.1, 0.36)
    PS.panel(ax_a, "a", "STN potential of the reference states, $c = 1$")

    # (b) spectra
    for (s, _, col), name, x in zip(STATES, NAMES, v):
        f, P = psd(x - x.mean(), float(CL.FS))
        k = (f >= 3) & (f <= 45)
        ax_b.semilogy(f[k], P[k], color=col, lw=0.9, label=name)
    ax_b.set_xlim(3, 45)
    ax_b.set_xlabel("Frequency (Hz)")
    ax_b.set_ylabel("PSD of STN potential (mV$^2$ Hz$^{-1}$)")
    ax_b.axvspan(13, 30, color="0.93", lw=0, zorder=0)
    ax_b.text(21.5, 0.035, "13 to 30 Hz", fontsize=PS.FONT, ha="center", va="bottom",
              transform=ax_b.get_xaxis_transform())
    ax_b.set_ylim(top=30)  # head room that keeps the legend clear of the 40-Hz harmonic
    ax_b.legend(loc="upper right", handlelength=1.3, borderaxespad=0.2, labelspacing=0.25)
    PS.panel(ax_b, "b", "Spectra of the reference states")

    PS.save(fig, ROOT / "figures" / "fig_states")
    print(df.round(3).to_string())
    labels = {"sd_healthy_mv": round(float(df.v_sd[0]), 3), "sd_parkinsonian_mv": round(float(df.v_sd[1]), 3),
              "sd_limit_cycle_mv": round(float(df.v_sd[2]), 2), "peak_limit_cycle_hz": float(df.beta_peak_hz[2])}
    (ROOT / "figures" / "fig_states_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(labels)


if __name__ == "__main__":
    main()
