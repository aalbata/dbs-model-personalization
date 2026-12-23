"""Calibration-feature rule with refined coefficients (continuous family).

The search of probe_rule.py evaluates 30 sets of the four coefficients of the
calibration-feature rule (twin.rules, rule2), each with new noise, and its best
values occur in the last evaluations. This control tests how good the rule can
be. It tunes the coefficients again on the development cohort, for the same
criterion (lowest mean cost) and in the same search box, but on the simulated
costs of the constant amplitudes of fixed_amplitude.py, which allow a search
without noise and without a limit on the evaluations.

  tune      differential evolution of the mean cost over the development
            cohort. The cost of a patient at an amplitude between two simulated
            amplitudes is interpolated linearly; the cost at 0 mV is that of the
            evaluation cycles without stimulation. The coefficients are rounded
            to two decimals.
  deploy    the amplitudes of one cohort at the evaluation seeds of evaluate.py
            and in one verification trial (CHECK_SEED)
  analyze   comparisons with the population policy, the first version of the
            rule, the fixed amplitude and the model-tuned policies, with and
            without verification, and a summary of each configuration of a
            cohort (median and mean cost, mean cost without the patient with
            the largest cost, median amplitude, share of patients with a lower
            and with a higher cost than under the population policy, share of
            failures, whose cost is higher by more than FAIL_MARGIN, largest
            excess cost, and median distance of the amplitude from that of
            direct optimization, as in amplitude_accuracy.py)

Verified refined rule: whichever of the refined rule and the population policy
had the lower cost in one patient trial of each, with the trials and the rule
of the verified policy (checked_ind). All policies are compared with the
population policy of the continuous family, the dual-threshold policies (label
_dual) with that of their own family in the summary. Statistics as in
fixed_amplitude.py; the Holm correction covers the comparisons of this control
within each cohort.
Usage: python scripts/refined_rule.py tune
       python scripts/refined_rule.py deploy <cohort> [workers]
       python scripts/refined_rule.py analyze
Writes results/dev/rule_rule2_refined.json, results/<cohort>/refined_rule.csv,
results/analysis/refined_rule.csv and results/analysis/refined_rule_summary.csv."""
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
from scipy.optimize import differential_evolution  # noqa: E402
from twin import rules  # noqa: E402
from twin.closedloop import U_MAX  # noqa: E402
from twin.stats import cluster_bootstrap_ci, clustered_compare, holm, mean_without_largest, participant  # noqa: E402

RES = ROOT / "results"
COHORTS = ("dev", "test", "synth", "stress")
NAMES = ("a0", "a1", "a2", "a3")
SEARCH_SEED = 1
FAIL_MARGIN = 0.05
REF_TRIALS = {"continuous": 20, "dual": 60}   # direct optimization, as in amplitude_accuracy.py
COMPARISONS = (("refined", "population"), ("refined", "rule2"), ("refined", "fixed"), ("twin", "refined"),
               ("twin_dual", "refined"), ("refined_checked", "population"), ("checked_ind", "refined_checked"),
               ("checked_ind_dual", "refined_checked"))


def patients(cohort):
    return pd.read_csv(RES / cohort / "patients.csv")


def refined_amplitude(cohort):
    r = json.loads((RES / "dev" / "rule_rule2_refined.json").read_text())
    cal = pd.read_csv(RES / cohort / "calibration.csv").set_index("pid").loc[patients(cohort).pid]
    return rules.amplitude("rule2", r["params"], cal, r["standardization"])


def tune():
    pid = patients("dev").pid
    cal = pd.read_csv(RES / "dev" / "calibration.csv").set_index("pid").loc[pid]
    first = json.loads((RES / "dev" / "rule_rule2.json").read_text())
    ev = pd.read_csv(RES / "dev" / "evaluation.csv")
    off = ev[ev.family == "none"].groupby("pid").J.mean().loc[pid]
    grid = pd.read_csv(RES / "dev" / "fixed_amplitude_grid.csv").pivot(index="pid", columns="amplitude", values="J").loc[pid]
    x = np.concatenate([[0.0], grid.columns.values])
    y = np.column_stack([off.values, grid.values])

    def mean_cost(p):
        a = rules.amplitude("rule2", dict(zip(NAMES, p)), cal, first["standardization"])
        return float(np.mean([np.interp(ai, x, yi) for ai, yi in zip(a, y)]))

    bounds = [(lo, hi) for _, lo, hi, _ in rules.RULE_BOX["rule2"].spec]
    r = differential_evolution(mean_cost, bounds, seed=SEARCH_SEED, popsize=20, maxiter=200, tol=1e-8, polish=False)
    prm = {k: round(float(v), 2) for k, v in zip(NAMES, r.x)}
    out = dict(rule="rule2", lam=0.5, criterion="lowest cohort mean of J on the grid of fixed_amplitude.py", params=prm,
               standardization=first["standardization"], mean_cost=mean_cost(list(prm.values())),
               mean_cost_first=mean_cost([first["params"][k] for k in NAMES]))
    (RES / "dev" / "rule_rule2_refined.json").write_text(json.dumps(out), newline="\n")
    print(prm, f"mean cost {out['mean_cost']:.4f}, first version {out['mean_cost_first']:.4f}, evaluations {r.nfev}")


def deploy(cohort, workers):
    a = refined_amplitude(cohort)
    cfgs = [dict(family="continuous", method="rule2_refined", budget=0, lam=0.5, params=dict(a=a))]
    jobs = [(cohort, seed, cfgs, [(0, j) for j in range(len(a))]) for seed in EVAL_SEEDS + (CHECK_SEED,)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for df, msg in ex.map(_job, jobs):
            frames.append(df)
            print(msg, flush=True)
    pd.concat(frames).to_csv(RES / cohort / "refined_rule.csv", index=False, lineterminator="\n")


def costs(cohort):
    """Cost and mean normalized energy of each configuration for each patient,
    mean over the evaluation cycles, and the patients whose verification kept
    the refined rule."""
    pid = patients(cohort).pid
    ev = pd.read_csv(RES / cohort / "evaluation.csv")
    ev = ev[np.isclose(ev.lam, 0.5)]
    fx = pd.read_csv(RES / cohort / "fixed_amplitude.csv")
    rr = pd.read_csv(RES / cohort / "refined_rule.csv")
    cells = {m: ev[(ev.family == "continuous") & (ev.method == m)] for m in ("population", "rule2", "twin", "checked_ind")}
    cells |= {f"{m}_dual": ev[(ev.family == "dual") & (ev.method == m)] for m in ("population", "twin", "checked_ind")}
    cells |= {"fixed": fx[fx.seed.isin(EVAL_SEEDS)], "refined": rr[rr.seed.isin(EVAL_SEEDS)]}
    J = {m: x.groupby("pid").J.mean().reindex(pid) for m, x in cells.items()}
    U = {m: x.groupby("pid").U.mean().reindex(pid) for m, x in cells.items()}
    ck = pd.read_csv(RES / cohort / "check_trials.csv")
    ck = ck[(ck.family == "continuous") & np.isclose(ck.lam, 0.5)]
    trial_pop = ck[(ck.method == "population") & (ck.seed == CHECK_SEED_IND)].set_index("pid").J.reindex(pid)
    kept = rr[rr.seed == CHECK_SEED].set_index("pid").J.reindex(pid) <= trial_pop
    for x in (J, U):
        x["refined_checked"] = x["refined"].where(kept, x["population"])
        assert all(len(v) == len(pid) and v.notna().all() for v in x.values())
    ref = {}
    for family, trials in REF_TRIALS.items():
        x = ev[(ev.family == family) & (ev.method == "direct") & (ev.budget == trials)]
        if len(x):
            ref[family] = U_MAX * np.sqrt(x.groupby("pid").U.mean()).reindex(pid)
    return J, U, kept, ref


def analyze():
    rows, summary = [], []
    for cohort in COHORTS:
        groups = patients(cohort).source.map(participant).values
        J, U, kept, ref = costs(cohort)
        res = []
        for a, b in COMPARISONS:
            r = clustered_compare(J[a].values, J[b].values, groups)
            d = (J[b] - J[a]).values
            r["mean_lo"], r["mean_hi"] = cluster_bootstrap_ci(d, groups, fn=np.mean)
            r["mean_diff_without_largest"] = mean_without_largest(d)
            res.append(dict(cohort=cohort, method=a, comparator=b, **r))
        for r, p in zip(res, holm(np.array([r["p"] for r in res]))):
            r["p_holm"] = p
        rows += res
        for m, x in J.items():
            pop = J["population_dual" if m.endswith("_dual") else "population"]
            amp = U_MAX * np.sqrt(U[m])
            summary.append(dict(cohort=cohort, config=m, n=len(x), J_median=x.median(), J_mean=x.mean(),
                                J_mean_without_largest=x.drop(x.idxmax()).mean(), amplitude_median=amp.median(),
                                n_zero=int((amp < 1e-6).sum()), n_max=int((amp > U_MAX - 1e-6).sum()),
                                frac_better=float((x < pop).mean()), frac_worse=float((x > pop).mean()),
                                frac_failed=float((x - pop > FAIL_MARGIN).mean()), excess_max=float((x - pop).max()),
                                kept=float(kept.mean()) if m == "refined_checked" else np.nan,
                                **{f"amplitude_error_{f}": float((amp - v).abs().median()) for f, v in ref.items()}))
    out = RES / "analysis"
    df, sm = pd.DataFrame(rows), pd.DataFrame(summary)
    df.to_csv(out / "refined_rule.csv", index=False, lineterminator="\n")
    sm.to_csv(out / "refined_rule_summary.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(df[["cohort", "method", "comparator", "frac_better", "frac_worse", "median_diff", "ci_lo", "ci_hi", "mean_diff",
              "mean_lo", "mean_hi", "mean_diff_without_largest", "p", "p_holm", "r_rb"]].round(4).to_string())
    print(sm.round(3).to_string())


def main():
    mode = sys.argv[1]
    if mode == "tune":
        tune()
    elif mode == "deploy":
        deploy(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        analyze()


if __name__ == "__main__":
    main()
