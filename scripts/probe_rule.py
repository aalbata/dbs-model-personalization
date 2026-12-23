"""Amplitude rules from the calibration features (twin.rules), tuned on the
development cohort and applied to every cohort.

    tune   one parameter set per rule minimizing the mean medication-cycle cost
           over the development cohort (Bayesian optimization of the cohort
           mean, as for the population policies)
    apply  the amplitude of every patient of a cohort from its calibration
Usage: python scripts/probe_rule.py tune <rule1|rule2> [lambda]
       python scripts/probe_rule.py apply <cohort> [lambda]
Writes results/dev/rule_<rule>[_lam].json and
results/<cohort>/policy_<rule>_continuous[_lam].json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, rules  # noqa: E402
from twin.bo import BatchBO  # noqa: E402
from twin.patients import SEEDS  # noqa: E402

ITERS = {"rule1": 12, "rule2": 30}
N_INIT = {"rule1": 3, "rule2": 7}
SEED_OFFSET = {"rule1": 61, "rule2": 67}
RULES = ("rule1", "rule2")


def suffix(lam):
    return "" if lam == 0.5 else f"_lam{lam:g}"


def tune(rule, lam):
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    d = ROOT / "results" / "dev"
    pt = pd.read_csv(d / "patients.csv")
    cal = pd.read_csv(d / "calibration.csv")
    calib = dict(np.load(d / "calib.npz"))
    b_ref = json.loads((d / "b_ref.json").read_text())["b_ref"]
    std = rules.standardization(cal)
    box = rules.RULE_BOX[rule]
    seed = SEEDS["dev"] % 100000 + SEED_OFFSET[rule]
    bo = BatchBO(box, 1, N_INIT[rule], seed)
    hist = []
    for it in range(ITERS[rule]):
        Z = bo.ask()
        a = rules.amplitude(rule, box.to_params(Z), cal, std)
        res = CL.run(pt, CL.Continuous(a=a), "cycle", calib, seed + 1000 + it, b_ref)
        J = float(np.mean(CL.cost(res, lam)))
        bo.tell(Z, np.array([J]))
        hist.append(J)
        log(f"{rule} {it + 1}/{ITERS[rule]}: mean J {J:.4f}")
    prm = {k: float(v[0]) for k, v in box.to_params(bo.recommend()).items()}
    out = dict(rule=rule, lam=lam, params=prm, standardization=std, history=hist)
    (d / f"rule_{rule}{suffix(lam)}.json").write_text(json.dumps(out), newline="\n")
    log("done")


def apply(cohort, lam):
    d = ROOT / "results" / cohort
    cal = pd.read_csv(d / "calibration.csv")
    for rule in RULES:
        f = ROOT / "results" / "dev" / f"rule_{rule}{suffix(lam)}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        a = rules.amplitude(rule, r["params"], cal, r["standardization"])
        out = dict(cohort=cohort, method=rule, family="continuous", lam=lam, params=dict(a=a.tolist()))
        (d / f"policy_{rule}_continuous{suffix(lam)}.json").write_text(json.dumps(out), newline="\n")
        print(f"{cohort} {rule}: median amplitude {np.median(a):.2f} mV")


def main():
    mode, arg = sys.argv[1], sys.argv[2]
    lam = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    (tune if mode == "tune" else apply)(arg, lam)


if __name__ == "__main__":
    main()
