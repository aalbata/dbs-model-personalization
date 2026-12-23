"""Deploy every available configuration on the patients of a cohort in the
medication-cycle scenario and record the outcomes.

Configurations: no stimulation; for each policy family, the population
parameters (development cohort), the parameters tuned on each patient's
individualized model (twin; optimizer replicates twin_opt<k>; model from the
rest spectra alone, twinrest), direct per-patient optimization after each trial
budget, amplitude titration (k trials), the two calibration-feature amplitude
rules, and the verified policies. A verified policy keeps, for each patient,
whichever of the model-tuned and population parameters had the lower cost in
one verification trial of each on the patient: checked uses one noise
realization for both trials (CHECK_SEED), checked_ind independent realizations
(CHECK_SEED for the model-tuned and CHECK_SEED_IND for the population trial).
Policies retuned under another energy weight are deployed with the cost
computed at that weight (column lam).

Every configuration is deployed in one medication cycle at each evaluation
seed (EVAL_SEEDS, not used by any optimization or trial). All configurations
of one seed share the noise realization of each patient (common random
numbers), so a verified policy is deployed exactly as the policy it keeps.

Usage: python scripts/evaluate.py <cohort> trials
       python scripts/evaluate.py <cohort> deploy <seed> [workers] [--methods=m1,m2]
       python scripts/evaluate.py <cohort> merge
Writes results/<cohort>/check_trials.csv, eval_seed<seed>.csv and
evaluation.csv (one row per patient, configuration and seed)."""
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EVAL_SEEDS = (777, 7771, 7772, 7773)
CHECK_SEED = 1777
CHECK_SEED_IND = 1778
ROWS_PER_JOB = 480
FAMILIES = ("continuous", "single", "dual")
NAME = re.compile(r"policy_(population|twin|twinrest|direct|titration|rule1|rule2)_(continuous|single|dual)"
                  r"(?:_opt(\d+))?(?:_lam([0-9.]+))?\.json$")


def _arr(v, P):
    return np.broadcast_to(np.asarray(v, float), (P,)).copy()


def configs(cohort):
    """List of dict(family, method, budget, lam, params) for the cohort."""
    d = ROOT / "results" / cohort
    P = len(pd.read_csv(d / "patients.csv"))
    files = [f for f in sorted(d.glob("policy_*.json")) if (m := NAME.match(f.name)) and m.group(1) != "population"]
    lams = {float(m.group(4)) for f in files if (m := NAME.match(f.name)) and m.group(4)}
    files = [f for f in sorted((ROOT / "results" / "dev").glob("policy_population_*.json"))
             if (m := NAME.match(f.name)) and (m.group(4) is None or float(m.group(4)) in lams)] + files
    out = [dict(family="none", method="none", budget=0, lam=0.5, params=dict(a=np.zeros(P)))]
    for f in files:
        m = NAME.match(f.name)
        meth, fam = m.group(1), m.group(2)
        meth += f"_opt{m.group(3)}" if m.group(3) else ""
        lam = float(m.group(4)) if m.group(4) else 0.5
        js = json.loads(f.read_text())
        if "params_by_budget" in js:
            for b, prm in sorted(js["params_by_budget"].items(), key=lambda x: int(x[0])):
                out.append(dict(family=fam, method=meth, budget=int(b), lam=lam,
                                params={k: _arr(v, P) for k, v in prm.items()}))
        else:
            out.append(dict(family=fam, method=meth, budget=0, lam=lam,
                            params={k: _arr(v, P) for k, v in js["params"].items()}))
    return out


def _load(cohort):
    d = ROOT / "results" / cohort
    pt = pd.read_csv(d / "patients.csv")
    calib = dict(np.load(d / "calib.npz"))
    b_ref = json.loads((ROOT / "results" / "dev" / "b_ref.json").read_text())["b_ref"]
    return pt, calib, b_ref


def run_rows(cohort, seed, cfgs, rows):
    """Simulate (config index, patient index) rows in one stacked batch with
    common random numbers per patient. Returns a DataFrame of outcomes."""
    from twin import closedloop as CL
    pt, calib, b_ref = _load(cohort)
    ci, pi = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    ptS = pt.iloc[pi].reset_index(drop=True)
    calS = {k: v[..., pi] for k, v in calib.items()}
    parts = []
    for c in np.unique(ci):
        sel = np.flatnonzero(ci == c)
        cfg = cfgs[c]
        fam = "continuous" if cfg["family"] == "none" else cfg["family"]
        parts.append((CL.POLICIES[fam](**{k: v[pi[sel]] for k, v in cfg["params"].items()}), sel))
    spec = CL.stream_spec(pt, calib)
    res = CL.run(ptS, CL.Stacked(parts), "cycle", calS, seed, b_ref, streams=dict(spec, index=pi))
    df = pd.DataFrame(dict(pid=ptS.pid, family=[cfgs[c]["family"] for c in ci], method=[cfgs[c]["method"] for c in ci],
                           budget=[cfgs[c]["budget"] for c in ci], lam=[cfgs[c]["lam"] for c in ci], seed=seed,
                           B=res["B"], U=res["U"], V=res["V"]))
    df["J"] = CL.cost(df, df.lam.values)
    return df


def _job(args):
    cohort, seed, cfgs, rows = args
    t0 = time.time()
    df = run_rows(cohort, seed, cfgs, rows)
    return df, f"{cohort} seed {seed}: {len(rows)} rows in {time.time() - t0:.0f} s"


def _pack(cfgs, P, idx=None):
    """Rows (config, patient) grouped into jobs of at most ROWS_PER_JOB rows."""
    rows = [(c, j) for c in (range(len(cfgs)) if idx is None else idx) for j in range(P)]
    return [rows[k:k + ROWS_PER_JOB] for k in range(0, len(rows), ROWS_PER_JOB)]


def trials(cohort):
    """Verification trials of the model-tuned and population parameters."""
    pt, _, _ = _load(cohort)
    cfgs = configs(cohort)
    frames = []
    for lam in sorted({c["lam"] for c in cfgs}):
        for fam in FAMILIES:
            k = {c["method"]: i for i, c in enumerate(cfgs) if c["family"] == fam and c["lam"] == lam
                 and c["method"] in ("twin", "population")}
            if len(k) < 2:
                continue
            same = run_rows(cohort, CHECK_SEED, cfgs, [(k[m], j) for m in ("twin", "population")
                                                        for j in range(len(pt))])
            ind = run_rows(cohort, CHECK_SEED_IND, cfgs, [(k["population"], j) for j in range(len(pt))])
            frames += [same, ind]
            print(f"{cohort} verification trials {fam} lam {lam:g} done", flush=True)
    pd.concat(frames).to_csv(ROOT / "results" / cohort / "check_trials.csv", index=False, lineterminator="\n")


def deploy(cohort, seed, workers, methods=None):
    """Deploy every configuration at one seed, or only the configurations of the
    given methods, replacing their rows in an existing eval_seed file (rows of
    other configurations are unaffected because each patient's noise depends
    only on its stream)."""
    pt, _, _ = _load(cohort)
    cfgs = configs(cohort)
    idx = None if methods is None else [i for i, c in enumerate(cfgs) if c["method"] in methods]
    jobs = [(cohort, seed, cfgs, rows) for rows in _pack(cfgs, len(pt), idx)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for df, msg in ex.map(_job, jobs):
            frames.append(df)
            print(msg, flush=True)
    out = ROOT / "results" / cohort / f"eval_seed{seed}.csv"
    new = pd.concat(frames)
    if methods is not None:
        old = pd.read_csv(out)
        new = pd.concat([old[~old.method.isin(methods)], new])
    new.to_csv(out, index=False, lineterminator="\n")


def verified(ev, tr):
    """Rows of the verified policies, taken from the deployed model-tuned and
    population rows of the same seed."""
    out = []
    for (fam, lam), g in ev[ev.method.isin(["twin", "population"])].groupby(["family", "lam"]):
        t = tr[(tr.family == fam) & (tr.lam == lam)]
        if t.empty:
            continue
        jt = t[(t.method == "twin") & (t.seed == CHECK_SEED)].set_index("pid").J
        for name, seed_p in (("checked", CHECK_SEED), ("checked_ind", CHECK_SEED_IND)):
            jp = t[(t.method == "population") & (t.seed == seed_p)].set_index("pid").J
            keep_twin = (jt <= jp.reindex(jt.index))
            for (meth, sub) in g.groupby("method"):
                pick = keep_twin if meth == "twin" else ~keep_twin
                x = sub[sub.pid.map(pick).astype(bool)].copy()
                x["method"] = name
                out.append(x)
    return pd.concat(out) if out else pd.DataFrame(columns=ev.columns)


def merge(cohort):
    d = ROOT / "results" / cohort
    ev = pd.concat([pd.read_csv(d / f"eval_seed{s}.csv") for s in EVAL_SEEDS])
    tr = pd.read_csv(d / "check_trials.csv") if (d / "check_trials.csv").exists() else pd.DataFrame()
    if not tr.empty:
        ev = pd.concat([ev, verified(ev, tr)])
    order = {p: k for k, p in enumerate(pd.read_csv(d / "patients.csv").pid)}
    ev = ev.assign(_o=ev.pid.map(order)).sort_values(["seed", "family", "method", "lam", "budget", "_o"])
    ev.drop(columns="_o").to_csv(d / "evaluation.csv", index=False, lineterminator="\n")
    print(f"{cohort}: {len(ev)} rows")


def main():
    cohort, mode = sys.argv[1], sys.argv[2]
    if mode == "trials":
        trials(cohort)
    elif mode == "deploy":
        rest = [a for a in sys.argv[3:] if not a.startswith("--methods=")]
        meth = [a.split("=", 1)[1].split(",") for a in sys.argv[3:] if a.startswith("--methods=")]
        deploy(cohort, int(rest[0]), int(rest[1]) if len(rest) > 1 else 2, meth[0] if meth else None)
    else:
        merge(cohort)


if __name__ == "__main__":
    main()
