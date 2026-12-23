"""Uncertainty of the reported Spearman correlations.

Every correlation is recomputed from the result files and given a percentile
confidence interval from a bootstrap that resamples participants with all of
their hemispheres or derived virtual patients (10 000 resamples).

  identification   true against identified parameter (delay scale c,
                   off- and on-medication severity, log efficacy), per cohort
  regret           regret of the model-tuned policy (its deployed cost minus
                   that of the direct-optimization reference) against the
                   absolute identification errors and, in the mismatch
                   cohort, the size of the parameter mismatch

For the regret correlations, which are interpreted, the interval is also
given at the Bonferroni-adjusted level 1 - 0.05/k, where k is the number of
regret correlations examined in the cohort (families times quantities); a
correlation is marked as distinguishable from zero when this adjusted
interval excludes zero.
Usage: python scripts/correlation_ci.py
Writes results/analysis/correlation_ci.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.stats import participant  # noqa: E402

RES = ROOT / "results"
OUT = RES / "analysis"
N_BOOT, SEED, ALPHA = 10000, 7, 0.05
REF = {"continuous": 20, "dual": 60}
ID_COHORTS = ("dev", "test", "synth", "stress")
REGRET_COHORTS = ("test", "synth", "stress")


def spearman(x, y):
    """Spearman correlation as the Pearson correlation of average ranks."""
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    return float(np.sum(rx * ry) / den) if den > 0 else np.nan


def cluster_boot(x, y, groups, levels):
    """Percentile intervals of the Spearman correlation at the given
    confidence levels, resampling whole clusters with replacement."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    labels, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(labels.size)]
    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate([members[k] for k in rng.integers(0, labels.size, labels.size)])
        boot[b] = spearman(x[idx], y[idx])
    boot = boot[np.isfinite(boot)]
    return [(float(np.quantile(boot, (1 - lv) / 2)), float(np.quantile(boot, 1 - (1 - lv) / 2))) for lv in levels]


def seed_mean_cost(cohort, family, method, budget, pids):
    ev = pd.read_csv(RES / cohort / "evaluation.csv")
    ev["budget"] = ev.budget.fillna(0).astype(int)
    x = ev[(ev.family == family) & (ev.method == method) & (ev.budget == budget) & np.isclose(ev.lam, 0.5)]
    return x.groupby("pid").J.mean().reindex(pids)


def main():
    rows = []
    acc = pd.read_csv(OUT / "twin_accuracy.csv")
    acc = acc[acc.step == "refined"].set_index(["cohort", "param"]).rho
    for co in ID_COHORTS:
        pt = pd.read_csv(RES / co / "patients.csv")
        tw = pd.read_csv(RES / co / "twin.csv")
        assert (pt.pid.values == tw.pid.values).all()
        groups = pt.source.map(participant).values
        for k in ("c", "s_off", "s_on", "g"):
            x, y = pt[k].values, tw[k].values
            if k == "g":
                x, y = np.log(x), np.log(y)
            rho = spearman(x, y)
            assert abs(rho - acc[(co, k)]) < 1e-9, (co, k)
            (lo, hi), = cluster_boot(x, y, groups, [1 - ALPHA])
            rows.append(dict(analysis="identification", cohort=co, family="", quantity=k, n=len(x),
                             n_clusters=len(np.unique(groups)), rho=rho, ci_lo=lo, ci_hi=hi, k=np.nan,
                             adj_lo=np.nan, adj_hi=np.nan, nonzero_adjusted=""))
    ident = pd.read_csv(OUT / "identifiability.csv").set_index(["cohort", "family", "quantity"]).rho
    for co in REGRET_COHORTS:
        pt = pd.read_csv(RES / co / "patients.csv").set_index("pid")
        tw = pd.read_csv(RES / co / "twin.csv").set_index("pid").reindex(pt.index)
        groups = pt.source.map(participant).values
        err = dict(g=np.abs(np.log(tw.g) - np.log(pt.g)).values, s_off=np.abs(tw.s_off - pt.s_off).values,
                   c=np.abs(tw.c - pt.c).values, mismatch=(np.abs(pt.m_p2z - 1) + np.abs(pt.m_zp2 - 1)).values)
        quantities = ("g", "s_off", "c") + (("mismatch",) if co == "stress" else ())
        cases = []
        for fam in ("continuous", "dual"):
            ref = seed_mean_cost(co, fam, "direct", REF[fam], pt.index)
            if ref.isna().any():
                continue
            regret = (seed_mean_cost(co, fam, "twin", 0, pt.index) - ref).values
            cases += [(fam, q, regret) for q in quantities]
        k = len(cases)
        for fam, q, regret in cases:
            rho = spearman(err[q], regret)
            assert abs(rho - ident[(co, fam, q)]) < 1e-9, (co, fam, q)
            (lo, hi), (alo, ahi) = cluster_boot(err[q], regret, groups, [1 - ALPHA, 1 - ALPHA / k])
            rows.append(dict(analysis="regret", cohort=co, family=fam, quantity=q, n=len(regret),
                             n_clusters=len(np.unique(groups)), rho=rho, ci_lo=lo, ci_hi=hi, k=k, adj_lo=alo,
                             adj_hi=ahi, nonzero_adjusted="yes" if (alo > 0 or ahi < 0) else "no"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "correlation_ci.csv", index=False, lineterminator="\n")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
