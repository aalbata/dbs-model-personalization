"""Paired statistics for per-instance comparisons."""
import numpy as np
import pandas as pd
from scipy import stats


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation of paired differences d
    (positive when positive differences dominate); zeros are dropped."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def bootstrap_ci(x, fn=np.median, n_boot=10000, seed=7, alpha=0.05):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, (n_boot, x.size))
    boot = fn(x[idx], axis=1)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (p.size - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_compare(a, b):
    """a, b: per-instance values (lower is better). Returns the median of
    b - a, its bootstrap CI, the fraction of instances where a < b, the
    two-sided Wilcoxon signed-rank p-value and the rank-biserial effect size
    (positive when a is lower than b)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    lo, hi = bootstrap_ci(d)
    w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return dict(median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, mean_diff=float(d.mean()),
                frac_better=float(np.mean(d > 0)), p=float(w.pvalue), r_rb=rank_biserial(d),
                shapiro_p=float(stats.shapiro(d).pvalue) if 3 <= d.size <= 5000 else np.nan, n=int(d.size))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (float(c - h), float(c + h))


def largest(d, k=5):
    """Indices of the k values of d with the largest magnitude (all of them if
    d has fewer), largest first; ties keep the order of d."""
    return np.argsort(-np.abs(np.asarray(d, float)), kind="stable")[:k]


def mean_without_largest(d, k=5):
    """Mean of d without its k values of largest magnitude, which shows how
    much a few instances contribute to the mean."""
    d = np.asarray(d, float)
    return float(np.delete(d, largest(d, k)).mean())


def participant(source):
    """Participant identifier of a virtual patient's source hemisphere
    ('<participant>_<hemisphere>')."""
    return str(source).rsplit("_", 1)[0]


def cluster_bootstrap_ci(d, groups, fn=np.median, n_boot=10000, seed=7, alpha=0.05):
    """Percentile CI of fn(d) when whole clusters (groups) are resampled with
    replacement, keeping all members of a drawn cluster."""
    d, groups = np.asarray(d, float), np.asarray(groups)
    labels, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(labels.size)]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, labels.size, labels.size)
        boot[b] = fn(d[np.concatenate([members[k] for k in pick])])
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def clustered_compare(a, b, groups, n_boot=10000):
    """Paired comparison of per-instance values a and b (lower is better) with
    instances clustered by participant. d = b - a, positive when a is lower.
    Returns the share of instances with a < b, the median and mean of d, a
    participant-cluster bootstrap CI of the median, the Wilcoxon signed-rank
    p-value on participant means of d (cluster-level test) and on the
    instances, and the instance-level rank-biserial correlation (n_boot = 0
    skips the CI)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    groups = np.asarray(groups)
    lo, hi = cluster_bootstrap_ci(d, groups, n_boot=n_boot) if n_boot else (np.nan, np.nan)
    pm = pd.Series(d).groupby(groups).mean().values
    p_cl = float(stats.wilcoxon(pm, zero_method="wilcox").pvalue) if np.any(pm != 0) else 1.0
    p_in = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    return dict(n=int(d.size), n_clusters=int(pm.size), frac_better=float(np.mean(d > 0)),
                frac_worse=float(np.mean(d < 0)), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
                ci_lo=lo, ci_hi=hi, p=p_cl, p_instance=p_in, r_rb=rank_biserial(d))
