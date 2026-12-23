"""Figure: one medication cycle of a test-cohort patient under the population
dual-threshold policy, the model-tuned dual-threshold policy, the model-tuned
single-threshold policy and no stimulation.
(a) Medication level. (b) Sensed beta envelope, normalized as the policies
receive it, with the lower and upper thresholds of the two dual-threshold
policies. (c) Stimulation amplitude. (d) Beta envelope of the synaptic STN
potential relative to the outcome reference, whose mean is the beta burden.
The patient is the upper of the two middle patients of the test cohort when
ranked by the paired gain of the model-tuned dual-threshold policy over the
population dual-threshold policy (costs averaged over the evaluation seeds);
the traces and the values written in the panels are those of the first
evaluation seed, and the burden, energy and cost written in the panels are
read from results/test/evaluation.csv.
Usage: python scripts/fig_traces.py [--simulate]
Without --simulate the traces are read from results/test/traces.csv when that
file holds the selected patient; with it, or without the file, the cycle is
simulated again for the whole cohort (the noise of a patient depends on the
batch) and the file is rewritten. Writes figures/fig_traces.pdf/.png,
figures/fig_traces_labels.json and results/test/traces.csv."""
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

COHORT = "test"
EVAL_SEED = 777
POP_D, TW_D, TW_S, NONE = ("Dual threshold, population", "Dual threshold, model-tuned",
                           "Single threshold, model-tuned", "No stimulation")


def pick_patient(ev):
    ev = ev[(ev.family == "dual") & ev.method.isin(["population", "twin"]) & np.isclose(ev.lam, 0.5)]
    d = ev.groupby(["pid", "method"]).J.mean().unstack()
    gain = (d["population"] - d["twin"]).sort_values()
    return gain.index[len(gain) // 2]


def configurations(pid):
    """Name, family, evaluation method and parameters of the plotted
    configurations for patient pid, and the row of the patient."""
    d = ROOT / "results" / COHORT
    pt = pd.read_csv(d / "patients.csv")
    j = int(np.flatnonzero(pt.pid.values == pid)[0])
    pop_c = json.loads((ROOT / "results" / "dev" / "policy_population_continuous.json").read_text())["params"]
    pop_d = json.loads((ROOT / "results" / "dev" / "policy_population_dual.json").read_text())["params"]
    tw_d = json.loads((d / "policy_twin_dual.json").read_text())["params"]
    tw_s = json.loads((d / "policy_twin_single.json").read_text())["params"]
    cfg = [("Continuous, population", "continuous", "population", pop_c), (POP_D, "dual", "population", pop_d),
           (TW_D, "dual", "twin", tw_d), (TW_S, "single", "twin", tw_s), (NONE, "none", "none", dict(a=0.0))]
    return pt, j, cfg


def evaluated(ev, pid, family, method):
    """Burden, energy and cost of the evaluated run of the first evaluation seed."""
    r = ev[(ev.pid == pid) & (ev.family == family) & (ev.method == method) & (ev.seed == EVAL_SEED)
           & np.isclose(ev.lam, 0.5)]
    assert len(r) == 1, (pid, family, method, len(r))
    return dict(B=float(r.B.iloc[0]), U=float(r.U.iloc[0]), J=float(r.J.iloc[0]))


def simulate(pid, ev):
    d = ROOT / "results" / COHORT
    pt, j, cfg = configurations(pid)
    calib = dict(np.load(d / "calib.npz"))
    b_ref = json.loads((ROOT / "results" / "dev" / "b_ref.json").read_text())["b_ref"]
    B = len(pt)
    out = {}
    for name, fam, meth, prm in cfg:
        # the whole cohort with the evaluation seed, so that the traces are those of the evaluated runs
        cls = CL.POLICIES["continuous" if fam == "none" else fam]
        pol = cls(**{k: np.broadcast_to(np.asarray(v, float), (B,)) for k, v in prm.items()})
        r = CL.run(pt, pol, "cycle", calib, EVAL_SEED, b_ref, record=True)
        e = evaluated(ev, pid, fam, meth)
        got = dict(B=float(r["B"][j]), U=float(r["U"][j]), J=float(CL.cost(r)[j]))
        assert all(abs(got[k] - e[k]) < 5e-6 for k in e), (name, got, e)
        out[name] = dict(t=r["trace"]["t"], env=r["trace"]["env_true"][:, j] / b_ref, u=r["trace"]["u"][:, j],
                         sensed=r["trace"]["env"][:, j] / calib["b_cal"][j], m=r["trace"]["m"], **e,
                         prm={k: float(np.broadcast_to(np.asarray(v, float), (B,))[j]) for k, v in prm.items()})
    first = next(iter(out.values()))
    cols = {"t": first["t"], "m": first["m"]}
    for n, x in out.items():
        cols[f"{n}|env"], cols[f"{n}|u"] = x["env"], x["u"]
    for n, x in out.items():
        cols[f"{n}|sensed"] = x["sensed"]
    df = pd.DataFrame(cols)
    df.insert(0, "pid", pid)
    df.to_csv(d / "traces.csv", index=False, float_format="%.6g", lineterminator="\n")
    return out


def cached(pid, ev):
    """Traces of patient pid from results/test/traces.csv, or None."""
    f = ROOT / "results" / COHORT / "traces.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    pt, j, cfg = configurations(pid)
    need = [f"{n}|{k}" for n, _, _, _ in cfg for k in ("env", "u", "sensed")]
    if df.pid.iloc[0] != pid or any(c not in df.columns for c in need):
        return None
    B = len(pt)
    return {name: dict(t=df.t.values, m=df.m.values, env=df[f"{name}|env"].values, u=df[f"{name}|u"].values,
                       sensed=df[f"{name}|sensed"].values, **evaluated(ev, pid, fam, meth),
                       prm={k: float(np.broadcast_to(np.asarray(v, float), (B,))[j]) for k, v in prm.items()})
            for name, fam, meth, prm in cfg}


def main():
    ev = pd.read_csv(ROOT / "results" / COHORT / "evaluation.csv")
    pid = pick_patient(ev)
    tr = None if "--simulate" in sys.argv else cached(pid, ev)
    if tr is None:
        tr = simulate(pid, ev)
    first = next(iter(tr.values()))

    t = first["t"]
    late = t >= CL.BURN
    T = CL.SCENARIOS["cycle"]["T"]
    cpop, ctw, cnone = PS.COLORS["population"], PS.COLORS["twin"], PS.COLORS["none"]
    fig, axs = plt.subplots(4, 1, figsize=(PS.COL_W, 4.2), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.36, 1.0, 0.8, 0.95], hspace=0.2, left=0.135,
                                             right=0.975, top=0.985, bottom=0.09))
    labels = dict(pid=pid)
    ax = axs[0]
    ax.plot(t, first["m"], color="k", lw=0.8)
    ax.set_ylabel("Medication")
    ax.set_yticks([0, 1])
    ax.set_ylim(-0.12, 1.12)

    ax = axs[1]
    handles = []
    for name, col, word in ((POP_D, cpop, "Population"), (TW_D, ctw, "Model-tuned")):
        d = tr[name]
        ax.plot(t, d["sensed"], color=col, lw=0.6)
        lo, hi = d["prm"]["lo"], d["prm"]["lo"] + d["prm"]["gap"]
        for v in (lo, hi):
            ax.axhline(v, color=col, lw=PS.LW, ls=(0, (4, 2)))
        key = "pop" if name == POP_D else "tw"
        labels[f"{key}_lower"], labels[f"{key}_upper"] = round(lo, 2), round(hi, 2)
        labels[f"{key}_sensed_max"] = round(float(d["sensed"][late].max()), 2)
        handles.append(plt.Line2D([], [], color=col, lw=PS.LW, ls=(0, (4, 2)),
                                  label=f"{word}, {lo:.2f} and {hi:.2f}, maximum {d['sensed'][late].max():.2f}"))
    ax.set_ylim(0, 6.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Sensed envelope\n(normalized)")
    ax.legend(handles=handles, loc="upper right", fontsize=PS.FONT, handlelength=1.6, labelspacing=0.15,
              borderaxespad=0.15)

    ax = axs[2]
    for name, col, ls, word in ((POP_D, cpop, "-", "Population dual threshold"),
                                (TW_D, ctw, "-", "Model-tuned dual threshold"),
                                (TW_S, ctw, (0, (1, 1.2)), "Model-tuned single threshold")):
        d = tr[name]
        ax.plot(t, d["u"], color=col, lw=0.9, ls=ls)
        med = float(np.median(d["u"][late]))
        rng = float(np.ptp(d["u"][late]))
        key = {POP_D: "pop_dual", TW_D: "tw_dual", TW_S: "tw_single"}[name]
        labels[f"{key}_mV"], labels[f"{key}_range_mV"], labels[f"{key}_U"] = round(med, 1), round(rng, 3), round(d["U"], 3)
        dy = {POP_D: 0.35, TW_D: 0.35, TW_S: -0.4}[name]
        ax.text(T - 1.0, med + dy, f"{word}, {med:.1f} mV, $U$ = {d['U']:.3f}", fontsize=PS.FONT, ha="right",
                va="bottom" if dy > 0 else "top")
    ax.set_ylim(0, CL.U_MAX)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel("Amplitude (mV)")

    ax = axs[3]
    for name, col, word in ((NONE, cnone, "No stimulation"), (POP_D, cpop, "Population dual threshold"),
                            (TW_D, ctw, "Model-tuned dual threshold")):
        d = tr[name]
        ax.plot(t, d["env"], color=col, lw=0.6, label=f"{word}, $B$ = {d['B']:.3f}, $J$ = {d['J']:.3f}")
        key = {NONE: "none", POP_D: "pop_dual", TW_D: "tw_dual"}[name]
        labels[f"{key}_B"] = round(d["B"], 3)
        labels[f"{key}_J"] = round(d["J"], 3)
    top = 1.08 * max(tr[n]["env"][late].max() for n in (NONE, POP_D, TW_D))
    ax.set_ylim(0, top * 1.62)
    ax.set_ylabel("Beta envelope\n(relative)")
    ax.set_xlabel("Time (s)")
    ax.set_xlim(CL.BURN, T)
    ax.legend(loc="upper right", fontsize=PS.FONT, handlelength=1.2, labelspacing=0.15, borderaxespad=0.15)
    for a, s in zip(axs, "abcd"):
        a.text(0.012, 0.955 if s != "a" else 0.86, f"({s})", transform=a.transAxes, ha="left", va="top",
               fontsize=PS.FONT)
    fig.align_ylabels(axs)
    PS.save(fig, ROOT / "figures" / "fig_traces")
    (ROOT / "figures" / "fig_traces_labels.json").write_text(json.dumps(labels, indent=1), newline="\n")
    print(labels)


if __name__ == "__main__":
    main()
