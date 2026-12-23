"""Amplitude titration on the patient: one medication-cycle trial of
continuous stimulation at each amplitude of a grid, each trial with its own
noise realization, and selection of the amplitude with the lowest observed
trial cost. Grids: TITRATION_GRIDS (k amplitudes, k trials).
Usage: python scripts/titrate.py <cohort> trials        run the trials
       python scripts/titrate.py <cohort> select [lambda]
Writes results/<cohort>/titration_trials.csv and
policy_titration_continuous[_lam].json (one amplitude per patient and grid)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL  # noqa: E402

TITRATION_GRIDS = {3: (10 / 3, 20 / 3, 10.0), 5: (2.0, 4.0, 6.0, 8.0, 10.0)}
AMPLITUDES = (2.0, 4.0, 6.0, 8.0, 10.0, 10 / 3, 20 / 3)
TRIAL_SEED = 2001
"""Trial at AMPLITUDES[k] uses noise seed TRIAL_SEED + k."""


def trials(cohort):
    d = ROOT / "results" / cohort
    pt = pd.read_csv(d / "patients.csv")
    calib = dict(np.load(d / "calib.npz"))
    b_ref = json.loads((ROOT / "results" / "dev" / "b_ref.json").read_text())["b_ref"]
    frames = []
    for k, a in enumerate(AMPLITUDES):
        res = CL.run(pt, CL.Continuous(a=np.full(len(pt), a)), "cycle", calib, TRIAL_SEED + k, b_ref)
        frames.append(pd.DataFrame(dict(pid=pt.pid, amplitude=a, seed=TRIAL_SEED + k, B=res["B"], U=res["U"],
                                        V=res["V"])))
        print(f"{cohort} titration {a:.2f} mV done", flush=True)
    pd.concat(frames).to_csv(d / "titration_trials.csv", index=False, lineterminator="\n")


def select(cohort, lam):
    d = ROOT / "results" / cohort
    tr = pd.read_csv(d / "titration_trials.csv")
    tr["J"] = CL.cost(tr, lam)
    pids = pd.read_csv(d / "patients.csv").pid
    out = dict(cohort=cohort, method="titration", family="continuous", lam=lam, params_by_budget={})
    for k, grid in TITRATION_GRIDS.items():
        x = tr[np.isclose(tr.amplitude.values[:, None], np.array(grid)[None]).any(1)]
        best = x.loc[x.groupby("pid").J.idxmin()].set_index("pid").reindex(pids)
        out["params_by_budget"][str(k)] = dict(a=best.amplitude.tolist())
    suffix = "" if lam == 0.5 else f"_lam{lam:g}"
    (d / f"policy_titration_continuous{suffix}.json").write_text(json.dumps(out), newline="\n")


def main():
    cohort, mode = sys.argv[1], sys.argv[2]
    if mode == "trials":
        trials(cohort)
    else:
        select(cohort, float(sys.argv[3]) if len(sys.argv) > 3 else 0.5)


if __name__ == "__main__":
    main()
