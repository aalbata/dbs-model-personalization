"""Determinants of the reliability of model-based personalization, from the
deployed outcomes (results/<cohort>/evaluation.csv, means over the
evaluation seeds unless stated).

  energy weight     fixed policies re-weighted: J(lambda) = B + lambda U + w V
                    for lambda on LAMBDA_GRID; paired comparison of the
                    model-tuned and verified policies with the population
                    policy of the same family
  variance          paired difference d = J_population - J_model-tuned:
                    standard deviation across patients, evaluation-noise
                    standard deviation of the seed mean (within-patient
                    standard deviation across seeds / sqrt(seeds)), and
                    one-way intraclass correlations of d among patients of
                    the same participant and, for resampled cohorts, of the
                    same source hemisphere
  identifiability   Spearman correlation of the regret of the model-tuned
                    policy (its cost minus that of the largest direct budget)
                    with the identification errors (|log efficacy error|,
                    |off-medication severity error|, |delay-scale error|),
                    regret of patients whose efficacy estimate lies at a
                    bound of the search range, and, in the stress cohort,
                    with the STN-GPe mismatch
  replicates        test cohort: root-mean-square amplitude and cost of the
                    model-tuned policy across optimizer replicates and
                    calibration replicates
Usage: python scripts/reliability.py
Writes results/analysis/lambda_reweight.csv, variance.csv,
identifiability.csv and replicates.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, study  # noqa: E402
from twin.stats import clustered_compare, participant  # noqa: E402

RES = ROOT / "results"
OUT = RES / "analysis"
LAMBDA_GRID = np.round(np.arange(0.0, 2.0001, 0.05), 2)
W_V = 0.05
COHORTS = ("dev", "test", "synth", "stress")
REF = {"continuous": 20, "dual": 60, "single": 40}


def seed_means(cohort):
    ev = pd.read_csv(RES / cohort / "evaluation.csv")
    ev["budget"] = ev.budget.fillna(0).astype(int)
    keys = ["family", "method", "budget", "lam", "pid"]
    return ev, ev.groupby(keys)[["J", "B", "U", "V"]].mean().reset_index()


def pick(m, fam, meth, budget=0, lam=0.5, pids=None):
    x = m[(m.family == fam) & (m.method == meth) & (m.budget == budget) & np.isclose(m.lam, lam)].set_index("pid")
    return x if pids is None else x.reindex(pids)


def lambda_reweight():
    rows = []
    for co in COHORTS:
        _, m = seed_means(co)
        pt = pd.read_csv(RES / co / "patients.csv")
        groups = pt.source.map(participant).values
        for fam in ("continuous", "single", "dual"):
            pop = pick(m, fam, "population", pids=pt.pid)
            for meth in ("twin", "checked", "checked_ind"):
                x = pick(m, fam, meth, pids=pt.pid)
                if x.J.isna().any():
                    continue
                for lam in LAMBDA_GRID:
                    ja = x.B + lam * x.U + W_V * x.V
                    jb = pop.B + lam * pop.U + W_V * pop.V
                    r = clustered_compare(ja.values, jb.values, groups, n_boot=0)
                    rows.append(dict(cohort=co, family=fam, method=meth, lam=lam, frac_better=r["frac_better"],
                                     median_diff=r["median_diff"], mean_diff=r["mean_diff"], p=r["p"]))
    pd.DataFrame(rows).to_csv(OUT / "lambda_reweight.csv", index=False, lineterminator="\n")


def icc(d, groups):
    """One-way random-effects intraclass correlation (method of moments,
    unbalanced groups); nan if every group has one member."""
    d, groups = np.asarray(d, float), np.asarray(groups)
    labels, inv = np.unique(groups, return_inverse=True)
    k, N = labels.size, d.size
    n_i = np.bincount(inv)
    if k < 2 or (n_i == 1).all():
        return np.nan
    means = np.bincount(inv, d) / n_i
    msb = np.sum(n_i * (means - d.mean()) ** 2) / (k - 1)
    msw = np.sum((d - means[inv]) ** 2) / (N - k)
    n0 = (N - np.sum(n_i ** 2) / N) / (k - 1)
    sb = max((msb - msw) / n0, 0.0)
    return float(sb / (sb + msw))


def variance():
    rows = []
    for co in COHORTS:
        ev, m = seed_means(co)
        pt = pd.read_csv(RES / co / "patients.csv").set_index("pid")
        n_seeds = ev.seed.nunique()
        for fam in ("continuous", "dual"):
            d = (pick(m, fam, "population", pids=pt.index).J - pick(m, fam, "twin", pids=pt.index).J)
            e = ev[(ev.family == fam) & ev.method.isin(["population", "twin"]) & (ev.budget == 0)
                   & np.isclose(ev.lam, 0.5)].pivot_table(index=["pid", "seed"], columns="method", values="J")
            ds = (e.population - e.twin).groupby(level="pid").std(ddof=1)
            rows.append(dict(cohort=co, family=fam, n=len(d), n_participants=pt.source.map(participant).nunique(),
                             n_sources=pt.source.nunique(), sd_between=float(d.std(ddof=1)),
                             sd_noise_of_mean=float(np.sqrt(np.mean(ds ** 2) / n_seeds)),
                             sd_noise_single=float(np.sqrt(np.mean(ds ** 2))),
                             icc_participant=icc(d.values, pt.source.map(participant).values),
                             icc_source=icc(d.values, pt.source.values) if co in ("synth", "stress") else np.nan))
    pd.DataFrame(rows).to_csv(OUT / "variance.csv", index=False, lineterminator="\n")


def identifiability():
    rows = []
    lo, hi = study.TWIN_BOX.spec[1][1], study.TWIN_BOX.spec[1][2]
    for co in COHORTS:
        _, m = seed_means(co)
        pt = pd.read_csv(RES / co / "patients.csv").set_index("pid")
        tw = pd.read_csv(RES / co / "twin.csv").set_index("pid").reindex(pt.index)
        err = pd.DataFrame(dict(g=np.abs(np.log(tw.g) - np.log(pt.g)), s_off=np.abs(tw.s_off - pt.s_off),
                                c=np.abs(tw.c - pt.c), mismatch=np.abs(pt.m_p2z - 1) + np.abs(pt.m_zp2 - 1)))
        bound = (tw.g >= hi * 0.99) | (tw.g <= lo * 1.01)
        for fam in ("continuous", "dual"):
            ref = pick(m, fam, "direct", REF[fam], pids=pt.index)
            if ref.J.isna().any():
                continue
            regret = pick(m, fam, "twin", pids=pt.index).J - ref.J
            for k in ("g", "s_off", "c") + (("mismatch",) if co == "stress" else ()):
                rho, p = spearmanr(err[k], regret)
                rows.append(dict(cohort=co, family=fam, quantity=k, n=len(regret), rho=rho, p=p,
                                 median_regret=float(regret.median())))
            rows.append(dict(cohort=co, family=fam, quantity="bound", n=int(bound.sum()), rho=np.nan, p=np.nan,
                             median_regret=float(regret[bound].median()) if bound.any() else np.nan,
                             median_regret_other=float(regret[~bound].median())))
    pd.DataFrame(rows).to_csv(OUT / "identifiability.csv", index=False, lineterminator="\n")


def replicates():
    rows = []
    pt = pd.read_csv(RES / "test" / "patients.csv")
    _, m = seed_means("test")
    sources = [("test", "twin", "original")] + [("test", f"twin_opt{k}", f"optimizer {k}") for k in (1, 2)]
    sources += [(f"test_cal{k}", "twin", f"calibration {k}") for k in (1, 2)]
    sources += [("test", "twinrest", "rest-only model")]
    for fam in ("continuous", "dual"):
        for co, meth, name in sources:
            if not (RES / co / "evaluation.csv").exists():
                continue
            mm = m if co == "test" else seed_means(co)[1]
            x = pick(mm, fam, meth, pids=pt.pid)
            pop = pick(mm, fam, "population", pids=pt.pid)
            if x.J.isna().any():
                continue
            r = clustered_compare(x.J.values, pop.J.values, pt.source.map(participant).values)
            rows.append(dict(family=fam, replicate=name, cohort=co, method=meth, J_median=float(x.J.median()),
                             a_rms_median=float(np.median(CL.U_MAX * np.sqrt(x.U))), frac_better=r["frac_better"],
                             median_diff=r["median_diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"],
                             **{f"a_rms_{p}": float(a) for p, a in zip(pt.pid, CL.U_MAX * np.sqrt(x.U))},
                             **{f"J_{p}": float(j) for p, j in zip(pt.pid, x.J)}))
    pd.DataFrame(rows).to_csv(OUT / "replicates.csv", index=False, lineterminator="\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lambda_reweight()
    variance()
    identifiability()
    replicates()


if __name__ == "__main__":
    main()
