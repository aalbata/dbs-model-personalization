"""Control with one lower amplitude for every patient (continuous family).

The population policy minimizes the mean cost of the development cohort, which
a few patients with a high cost at low amplitudes pull upward. A lower common
amplitude can therefore have a lower cost for most patients without any
information about them. This control measures how much of the difference
between the model-tuned and the population policy such an amplitude explains.
It is the constant amplitude with the lowest median cost in the development
cohort and is deployed on every cohort like the other configurations.

  tune      cost of the amplitudes GRID in the development cohort, one
            medication cycle per patient at TUNE_SEED, with the same noise for
            every amplitude
  deploy    the chosen amplitude on one cohort at the evaluation seeds of
            evaluate.py and in one verification trial (CHECK_SEED)
  analyze   comparisons with the population policy, the model-tuned policy,
            the calibration-feature rule and the verified policies, and the
            costs in quarters of the off-medication severity, with the number
            of patients of a quarter whose model-tuned amplitude lies above
            that of the population policy (n_above) and the sum of the cost
            reductions of the model-tuned policy over these patients and over
            the others (gain_above, gain_other)

Verified fixed amplitude: whichever of the fixed amplitude and the population
policy had the lower cost in one patient trial of each, with the trials and the
rule of the verified policy (checked_ind). Statistics as in analyze.py; the
Holm correction covers the comparisons of this control within each cohort. The
mean of the paired differences has a participant-cluster bootstrap 95% CI. It
is also given without the five patients with the largest absolute differences
(mean_diff_without_largest), with the number of these patients who belong to
the most severely affected quarter (largest_in_top_quarter).
Usage: python scripts/fixed_amplitude.py tune [workers]
       python scripts/fixed_amplitude.py deploy <cohort> [workers]
       python scripts/fixed_amplitude.py analyze
Writes results/dev/fixed_amplitude_grid.csv, results/dev/policy_fixed_continuous.json,
results/<cohort>/fixed_amplitude.csv, results/analysis/fixed_amplitude.csv and
results/analysis/fixed_amplitude_severity.csv."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import CHECK_SEED, CHECK_SEED_IND, EVAL_SEEDS, _job  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from twin.stats import (cluster_bootstrap_ci, clustered_compare, holm, largest, mean_without_largest,  # noqa: E402
                        participant)

RES = ROOT / "results"
GRID = tuple(k / 2 for k in range(4, 21))   # 2 to 10 mV in steps of 0.5 mV
TUNE_SEED = 3001
AMPS_PER_JOB = 3
COHORTS = ("dev", "test", "synth", "stress")
COMPARISONS = (("fixed", "population"), ("twin", "fixed"), ("rule2", "fixed"), ("fixed_checked", "population"),
               ("checked_ind", "fixed_checked"))
QUARTERS = 4


def config(amplitude, n):
    return dict(family="continuous", method="fixed", budget=0, lam=0.5, params=dict(a=np.full(n, float(amplitude))))


def patients(cohort):
    return pd.read_csv(RES / cohort / "patients.csv")


def tune(workers):
    n = len(patients("dev"))
    cfgs = [config(a, n) for a in GRID]
    jobs = [("dev", TUNE_SEED, cfgs, [(c, j) for c in range(k, min(k + AMPS_PER_JOB, len(GRID))) for j in range(n)])
            for k in range(0, len(GRID), AMPS_PER_JOB)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for (df, msg), job in zip(ex.map(_job, jobs), jobs):
            frames.append(df.assign(amplitude=[GRID[c] for c, _ in job[3]]))
            print(msg, flush=True)
    df = pd.concat(frames)[["pid", "amplitude", "seed", "B", "U", "V", "J"]]
    df.to_csv(RES / "dev" / "fixed_amplitude_grid.csv", index=False, lineterminator="\n")
    cost = df.groupby("amplitude").J.agg(["median", "mean"])
    print(cost.round(4).to_string())
    out = dict(cohort="dev", method="fixed", family="continuous", lam=0.5, criterion="lowest cohort median of J",
               params=dict(a=float(cost["median"].idxmin())), amplitude_lowest_mean=float(cost["mean"].idxmin()))
    (RES / "dev" / "policy_fixed_continuous.json").write_text(json.dumps(out), newline="\n")


def chosen_amplitude():
    return json.loads((RES / "dev" / "policy_fixed_continuous.json").read_text())["params"]["a"]


def population_amplitude():
    p = json.loads((RES / "dev" / "policy_population_continuous.json").read_text())["params"]["a"]
    return float(np.ravel(p)[0])


def deploy(cohort, workers):
    n = len(patients(cohort))
    cfgs = [config(chosen_amplitude(), n)]
    jobs = [(cohort, seed, cfgs, [(0, j) for j in range(n)]) for seed in EVAL_SEEDS + (CHECK_SEED,)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for df, msg in ex.map(_job, jobs):
            frames.append(df)
            print(msg, flush=True)
    pd.concat(frames).to_csv(RES / cohort / "fixed_amplitude.csv", index=False, lineterminator="\n")


def costs(cohort):
    """Cost of each configuration of the control analysis for each patient,
    mean over the evaluation cycles, and the patients whose verification kept
    the fixed amplitude."""
    pid = patients(cohort).pid
    ev = pd.read_csv(RES / cohort / "evaluation.csv")
    ev = ev[(ev.family == "continuous") & np.isclose(ev.lam, 0.5) &
            ev.method.isin(["population", "twin", "rule2", "checked_ind"])]
    J = {m: g.groupby("pid").J.mean().reindex(pid) for m, g in ev.groupby("method")}
    fx = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
    J["fixed"] = fx[fx.seed.isin(EVAL_SEEDS)].groupby("pid").J.mean().reindex(pid)
    ck = pd.read_csv(RES / cohort / "check_trials.csv")
    ck = ck[(ck.family == "continuous") & np.isclose(ck.lam, 0.5)]
    trial_pop = ck[(ck.method == "population") & (ck.seed == CHECK_SEED_IND)].set_index("pid").J.reindex(pid)
    trial_fix = fx[fx.seed == CHECK_SEED].set_index("pid").J.reindex(pid)
    kept = trial_fix <= trial_pop
    J["fixed_checked"] = J["fixed"].where(kept, J["population"])
    assert all(len(x) == len(pid) and x.notna().all() for x in J.values())
    return J, kept


def analyze():
    rows, strata = [], []
    for cohort in COHORTS:
        pt = patients(cohort)
        groups = pt.source.map(participant).values
        J, kept = costs(cohort)
        quarter = np.ceil(pt.s_off.rank(method="first") / len(pt) * QUARTERS).astype(int).values
        res = []
        for a, b in COMPARISONS:
            r = clustered_compare(J[a].values, J[b].values, groups)
            d = (J[b] - J[a]).values
            r["mean_lo"], r["mean_hi"] = cluster_bootstrap_ci(d, groups, fn=np.mean)
            r["mean_diff_without_largest"] = mean_without_largest(d)
            r["largest_in_top_quarter"] = int((quarter[largest(d)] == QUARTERS).sum())
            res.append(dict(cohort=cohort, method=a, comparator=b, **r))
        for r, p in zip(res, holm(np.array([r["p"] for r in res]))):
            r["p_holm"] = p
            r["kept_fixed"] = float(kept.mean())
        rows += res
        amp = {m: np.asarray(json.loads((RES / cohort / f"policy_{m}_continuous.json").read_text())["params"]["a"], float)
               for m in ("twin", "rule2")}
        above = amp["twin"] > population_amplitude()
        gain = (J["population"] - J["twin"]).values
        for q in range(1, QUARTERS + 1):
            s = quarter == q
            strata.append(dict(cohort=cohort, quarter=q, n=int(s.sum()), s_off_min=float(pt.s_off[s].min()),
                               s_off_max=float(pt.s_off[s].max()),
                               **{f"J_mean_{m}": float(J[m].values[s].mean()) for m in ("population", "fixed", "twin", "rule2")},
                               **{f"J_median_{m}": float(np.median(J[m].values[s])) for m in ("population", "fixed", "twin", "rule2")},
                               **{f"amplitude_median_{m}": float(np.median(x[s])) for m, x in amp.items()},
                               n_above=int((s & above).sum()), gain_above=float(gain[s & above].sum()),
                               gain_other=float(gain[s & ~above].sum())))
    out = RES / "analysis"
    df, st = pd.DataFrame(rows), pd.DataFrame(strata)
    df.to_csv(out / "fixed_amplitude.csv", index=False, lineterminator="\n")
    st.to_csv(out / "fixed_amplitude_severity.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(df[["cohort", "method", "comparator", "frac_better", "frac_worse", "median_diff", "ci_lo", "ci_hi", "mean_diff",
              "mean_lo", "mean_hi", "mean_diff_without_largest", "largest_in_top_quarter", "p", "p_holm", "r_rb"]].round(4).to_string())
    print(st.round(3).to_string())


def main():
    mode = sys.argv[1]
    if mode == "tune":
        tune(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif mode == "deploy":
        deploy(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        analyze()


if __name__ == "__main__":
    main()
