"""Statistics of the deployed configurations of one cohort
(results/<cohort>/evaluation.csv).

Outcome per patient and configuration: the mean of the cost J and of its
components B, U and V over the evaluation seeds. Configurations are labelled
method[_budget][@lambda].

Paired comparisons, per policy family and energy weight: the model-tuned
(twin) and verified (checked, checked_ind) policies against each other and
against every other configuration of the family, and against the constant
amplitudes set without the model (titration, rule1, rule2); optimizer
replicates (twin_opt<k>) and the rest-only model (twinrest) against the
population and model-tuned policies. Each comparison reports the share of
patients with a lower cost, the median and mean of the paired differences
(comparator minus first configuration, positive when the first configuration
is better), a participant-cluster bootstrap 95% CI of the median, the
Wilcoxon signed-rank p-value on participant means (and on patients), and the
rank-biserial correlation; Holm correction within each cohort, family, energy
weight and comparison set (main, variants).
Every configuration against the population policy of its family (no
correction; used for the figures). Per-seed replication of the main
comparisons with the population policy.
Usage: python scripts/analyze.py <cohort>
Writes results/analysis/<cohort>_summary.csv, <cohort>_paired.csv,
<cohort>_vs_population.csv and <cohort>_seeds.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.stats import clustered_compare, holm, participant  # noqa: E402

PRIMARY = ("twin", "checked", "checked_ind")
AMPLITUDE = ("titration", "rule1", "rule2")
VARIANTS = ("twin_opt1", "twin_opt2", "twinrest")
OUT = ROOT / "results" / "analysis"


def label(method, budget, lam):
    s = method + (f"_{int(budget)}" if budget else "")
    return s + ("" if np.isclose(lam, 0.5) else f"@{lam:g}")


def load(cohort):
    d = ROOT / "results" / cohort
    ev = pd.read_csv(d / "evaluation.csv")
    ev["budget"] = ev.budget.fillna(0).astype(int)
    ev["config"] = [label(m, b, l) for m, b, l in zip(ev.method, ev.budget, ev.lam)]
    pt = pd.read_csv(d / "patients.csv")
    groups = pt.set_index("pid").source.map(participant)
    return ev, pt, groups


def comparisons(configs, fam, amp):
    """(first, comparator, set) pairs for one family and energy weight."""
    out, done = [], set()
    others = [c for c in configs if c.split("@")[0] not in PRIMARY + VARIANTS] + amp
    for p in sorted([c for c in configs if c.split("@")[0] in PRIMARY], key=lambda c: PRIMARY.index(c.split("@")[0])):
        for c in others + [q for q in configs if q.split("@")[0] in PRIMARY and q != p]:
            if frozenset((p, c)) in done:
                continue
            done.add(frozenset((p, c)))
            out.append((p, c, "main"))
    base = {c.split("@")[0]: c for c in configs}
    for v in [c for c in configs if c.split("@")[0] in VARIANTS]:
        for c in ("population", "twin"):
            if c in base:
                out.append((v, base[c], "variants"))
    return out


def paired_table(J, groups, ev):
    rows = []
    for (fam, lam), g in ev[ev.family != "none"].groupby(["family", "lam"]):
        configs = sorted(g.config.unique())
        amp = [] if fam == "continuous" else sorted(ev[(ev.family == "continuous") & (ev.lam == lam) &
                                                       ev.method.isin(AMPLITUDE)].config.unique())
        res = []
        for a, b, kind in comparisons(configs, fam, amp):
            fa = fam
            fb = "continuous" if b.split("_")[0].split("@")[0] in AMPLITUDE else fam
            x, y = J[(fa, a)], J[(fb, b)]
            r = clustered_compare(x.values, y.reindex(x.index).values, groups.reindex(x.index).values)
            r.update(family=fam, lam=lam, method=a, comparator=b, comparator_family=fb, set=kind)
            res.append(r)
        for kind in ("main", "variants"):
            sel = [r for r in res if r["set"] == kind]
            for r, p in zip(sel, holm(np.array([r["p"] for r in sel])) if sel else []):
                r["p_holm"] = p
        rows += res
    return pd.DataFrame(rows)


def main():
    cohort = sys.argv[1]
    ev, pt, groups = load(cohort)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["family", "config", "method", "budget", "lam", "pid"]
    m = ev.groupby(keys)[["J", "B", "U", "V"]].mean().reset_index()
    sd = ev.groupby(keys).J.std(ddof=1).rename("J_sd_seed").reset_index()
    m = m.merge(sd, on=keys)
    summ = m.groupby(["family", "config", "method", "budget", "lam"]).agg(
        n=("J", "size"), J_median=("J", "median"), J_mean=("J", "mean"), B_median=("B", "median"),
        B_mean=("B", "mean"), U_median=("U", "median"), U_mean=("U", "mean"), V_median=("V", "median"),
        J_sd_seed_median=("J_sd_seed", "median")).reset_index()
    summ.to_csv(OUT / f"{cohort}_summary.csv", index=False, lineterminator="\n")
    J = {k: g.set_index("pid").J.reindex(pt.pid) for k, g in m.groupby(["family", "config"])}
    paired = paired_table(J, groups, m)
    paired.insert(0, "cohort", cohort)
    paired.to_csv(OUT / f"{cohort}_paired.csv", index=False, lineterminator="\n")
    vp = []
    for (fam, cfg), x in J.items():
        pop = J.get((fam, label("population", 0, float(cfg.split("@")[1]) if "@" in cfg else 0.5)))
        if fam == "none" or pop is None or cfg.split("@")[0] == "population":
            continue
        r = clustered_compare(x.values, pop.values, groups.reindex(pt.pid).values)
        vp.append(dict(cohort=cohort, family=fam, config=cfg, **r))
    pd.DataFrame(vp).to_csv(OUT / f"{cohort}_vs_population.csv", index=False, lineterminator="\n")
    seeds = []
    for seed, g in ev.groupby("seed"):
        Js = {k: x.set_index("pid").J.reindex(pt.pid) for k, x in g.groupby(["family", "config"])}
        for fam in ("continuous", "single", "dual"):
            for a in [c for c in ("twin", "checked", "checked_ind") if (fam, c) in Js]:
                for b in [c for c in ("population", "titration_5", "rule1") if (fam, c) in Js or
                          ("continuous", c) in Js]:
                    y = Js.get((fam, b), Js.get(("continuous", b)))
                    if y is None:
                        continue
                    r = clustered_compare(Js[(fam, a)].values, y.values, groups.reindex(pt.pid).values, n_boot=0)
                    seeds.append(dict(cohort=cohort, seed=seed, family=fam, method=a, comparator=b,
                                      frac_better=r["frac_better"], median_diff=r["median_diff"], p=r["p"]))
    pd.DataFrame(seeds).to_csv(OUT / f"{cohort}_seeds.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())
    print(paired[["family", "lam", "method", "comparator", "frac_better", "median_diff", "ci_lo", "ci_hi", "p",
                  "p_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
