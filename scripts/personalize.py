"""Policy parameters for one cohort, policy family and method.

Methods
  population  one parameter set minimizing the mean cost over the development
              cohort (Bayesian optimization of the cohort mean)
  twin        per-patient Bayesian optimization on the patient's individualized
              model (results/<cohort>/twin.csv)
  twinrest    the same on the model identified from the rest spectra alone
              (identification step 1, efficacy 1, no severity correction)
  direct      per-patient Bayesian optimization on the patient itself, one
              medication-cycle trial per evaluation; recommendations are kept
              after each trial budget in DIRECT, and the recommendation after
              DIRECT_MAX trials is the reference upper bound
Usage: python scripts/personalize.py <cohort> <method> <family> [lambda] [--opt k]
  --opt k  optimizer replicate k: the seed of the Bayesian optimization is
           shifted by k * OPT_SEED_STEP (same model, same patients)
Writes results/<cohort>/policy_<method>_<family>[_opt<k>][_lam<lambda>].json."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import study, closedloop as CL  # noqa: E402
from twin.bo import BatchBO  # noqa: E402
from twin.patients import SEEDS  # noqa: E402

ITERS = {"continuous": 12, "single": 30, "dual": 40}
DIRECT = {"continuous": (5, 10, 20), "single": (10, 20, 40), "dual": (10, 20, 40)}
DIRECT_MAX = {"continuous": 20, "single": 40, "dual": 60}


def load(cohort):
    d = ROOT / "results" / cohort
    pt = pd.read_csv(d / "patients.csv")
    cal = pd.read_csv(d / "calibration.csv")
    calib = dict(np.load(d / "calib.npz"))
    return pt, cal, calib


OPT_SEED_STEP = 100000


def rest_model(cohort):
    """Model identified from the rest spectra alone: step-1 delay scale and
    severities, efficacy 1, nominal hidden traits."""
    init = pd.read_csv(ROOT / "results" / cohort / "twin_initial.csv")
    return study.twin_table(init.pid.values, init.c.values, init.s_off.values, init.s_on.values,
                            np.ones(len(init)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("method", choices=("population", "twin", "twinrest", "direct"))
    ap.add_argument("family", choices=tuple(study.POLICY_BOX))
    ap.add_argument("lam", nargs="?", type=float, default=0.5)
    ap.add_argument("--opt", type=int, default=0)
    a = ap.parse_args()
    cohort, method, family, lam, opt = a.cohort, a.method, a.family, a.lam, a.opt
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    b_ref = json.loads((ROOT / "results" / "dev" / "b_ref.json").read_text())["b_ref"]
    pt, cal, calib = load(cohort)
    offset = {"population": 11, "twin": 23, "twinrest": 23, "direct": 37}[method]
    seed = SEEDS[cohort.split("_")[0]] % 100000 + offset + opt * OPT_SEED_STEP
    box = study.POLICY_BOX[family]
    out = dict(cohort=cohort, method=method, family=family, lam=lam)
    if method == "population":
        bo = BatchBO(box, 1, study.N_INIT[box.d], seed)
        hist = []
        for it in range(ITERS[family]):
            Z = bo.ask()
            prm = {k: np.repeat(v, len(pt)) for k, v in box.to_params(Z).items()}
            res = CL.run(pt, CL.POLICIES[family](**prm), "cycle", calib, seed + 1000 + it, b_ref)
            J = float(np.mean(CL.cost(res, lam)))
            bo.tell(Z, np.array([J]))
            hist.append(J)
            log(f"population {family} {it + 1}/{ITERS[family]}: mean J {J:.4f}")
        out["params"] = {k: float(v[0]) for k, v in box.to_params(bo.recommend()).items()}
        out["history"] = hist
    elif method in ("twin", "twinrest"):
        tw = pd.read_csv(ROOT / "results" / cohort / "twin.csv") if method == "twin" else rest_model(cohort)
        tcal = dict(calib, phi0=CL.initial_state(tw, tw.s_off.values))
        recs, hist = study.optimize_policy(tw, family, tcal, None, None, b_ref, ITERS[family], seed, lam=lam, log=log)
        out["params"] = {k: v.tolist() for k, v in recs[ITERS[family]].items()}
        out["history_median"] = np.median(hist, axis=1).tolist()
    else:
        recs, hist = study.optimize_policy(pt, family, calib, None, None, b_ref, DIRECT_MAX[family], seed, lam=lam,
                                           record_at=DIRECT[family], log=log)
        out["params_by_budget"] = {str(n): {k: v.tolist() for k, v in r.items()} for n, r in recs.items()}
        out["history"] = hist.tolist()
    out["opt"] = opt
    suffix = (f"_opt{opt}" if opt else "") + ("" if lam == 0.5 else f"_lam{lam:g}")
    (ROOT / "results" / cohort / f"policy_{method}_{family}{suffix}.json").write_text(json.dumps(out), newline="\n")
    log("done")


if __name__ == "__main__":
    main()
