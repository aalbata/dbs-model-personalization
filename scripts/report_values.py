"""Every value reported in the article and its supplementary material,
computed from the result files and formatted as printed, with the source of
each value.
Usage: python scripts/report_values.py
Writes results/analysis/reported_values.json (value per key) and
reported_values_sources.json (file, selection and calculation per key)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin import closedloop as CL, rules, study  # noqa: E402
from twin.patients import N_SYNTH  # noqa: E402
from twin.stats import clustered_compare, holm, participant  # noqa: E402

RES = ROOT / "results"
AN = RES / "analysis"
FAMS = ("continuous", "single", "dual")
FAM_NAME = {"continuous": "Continuous", "single": "Single threshold", "dual": "Dual threshold"}
COH_NAME = {"dev": "Development", "test": "Test", "synth": "Resampled", "stress": "Mismatch",
            "test_rest30": "Rest 30~s", "test_rest120": "Rest 120~s", "test_cal1": "Calibration 1",
            "test_cal2": "Calibration 2"}
CFG_NAME = {"population": "Population", "twin": "Model-tuned", "checked_ind": "Verified",
            "checked": "Verified, shared noise", "rule1": "Probe-ratio rule", "rule2": "Calibration-feature rule",
            "twinrest": "Rest-only model", "twin_opt1": "Optimizer replicate 1", "twin_opt2": "Optimizer replicate 2",
            "none": "No stimulation"}
EVAL_SEEDS = (777, 7771, 7772, 7773)
FAIL_MARGIN = 0.05
"""A policy fails for a patient when its cost exceeds that of the population
policy of the same family by more than this margin."""
LARGE_MED = 1.0
"""A medication effect s_off - s_on of at least this size counts as large."""
ADAPT = 0.1
"""mV/s; a policy adapts when its mean command change exceeds this rate."""
HELD = ("test", "synth", "stress")
ALL4 = ("dev", "test", "synth", "stress")

VALUES, SOURCES = {}, {}


def put(key, value, source):
    assert key not in VALUES, key
    VALUES[key] = value
    SOURCES[key] = source


# formatting -----------------------------------------------------------------

def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def sgn(x, d=3):
    """Signed number; negative values in math mode so that they print a minus sign."""
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return f"${s}$" if s.startswith("-") else s


def r0(p):
    """Integer percentage, halves rounded up."""
    return f"{np.floor(p + 0.5 + 1e-9):.0f}"


def pct(x):
    return r0(100 * x)


def upper(x, d):
    """Upper bound: x rounded up at d decimals."""
    return f"{np.ceil(x * 10 ** d - 1e-9) / 10 ** d + 0.0:.{d}f}".replace("-0.", "0.")


def lower(x, d):
    """Lower bound: x rounded down at d decimals."""
    return f"{np.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def p_upper(p):
    """Upper bound of p values, rounded up at three decimals."""
    return "<0.001" if p < 0.001 else upper(p, 3)


def pmath(p):
    """p-value for use after '$p = $' style text: '<0.001' or the number."""
    return pfmt(p)


def rng(a, b):
    """'a to b', or a single value when both print alike."""
    return a if a == b else f"{a} to {b}"


def join(items):
    items = list(items)
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# data access ----------------------------------------------------------------

def cfg_label(method, budget, lam):
    s = method + (f"_{int(budget)}" if budget else "")
    return s + ("" if np.isclose(lam, 0.5) else f"@{lam:g}")


_CACHE = {}


def seed_means(co):
    """Per-patient means over the evaluation seeds (columns J, B, U, V), with
    the configuration label."""
    if co not in _CACHE:
        ev = pd.read_csv(RES / co / "evaluation.csv")
        ev["budget"] = ev.budget.fillna(0).astype(int)
        m = ev.groupby(["family", "method", "budget", "lam", "pid"])[["J", "B", "U", "V"]].mean().reset_index()
        m["config"] = [cfg_label(a, b, c) for a, b, c in zip(m.method, m.budget, m.lam)]
        _CACHE[co] = (ev, m)
    return _CACHE[co]


def pids(co):
    return pd.read_csv(RES / co / "patients.csv").pid


def cost(co, fam, cfg, col="J"):
    _, m = seed_means(co)
    x = m[(m.family == fam) & (m.config == cfg)].set_index("pid")[col]
    assert len(x), (co, fam, cfg)
    return x.reindex(pids(co))


def kept(co, fam, meth):
    """Share of patients for whom the verification kept the model-tuned
    policy, from the two verification trials (rule of evaluate.py)."""
    if "evaluate" not in _CACHE:
        _CACHE["evaluate"] = load_script("evaluate")
    seeds = _CACHE["evaluate"]
    seed_pop = {"checked": seeds.CHECK_SEED, "checked_ind": seeds.CHECK_SEED_IND}[meth]
    t = pd.read_csv(RES / co / "check_trials.csv")
    t = t[(t.family == fam) & np.isclose(t.lam, 0.5)]
    jt = t[(t.method == "twin") & (t.seed == seeds.CHECK_SEED)].set_index("pid").J.reindex(pids(co))
    jp = t[(t.method == "population") & (t.seed == seed_pop)].set_index("pid").J.reindex(pids(co))
    assert jt.notna().all() and jp.notna().all(), (co, fam, meth)
    x, tw, pp = cost(co, fam, meth), cost(co, fam, "twin"), cost(co, fam, "population")
    keep = jt.values <= jp.values
    assert np.array_equal(x.values, np.where(keep, tw.values, pp.values)), (co, fam, meth)
    return float(np.mean(keep))


def summary(co):
    return pd.read_csv(AN / f"{co}_summary.csv")


def smed(co, fam, cfg, col="J_median"):
    s = summary(co)
    x = s[(s.family == fam) & (s.config == cfg)]
    assert len(x) == 1, (co, fam, cfg)
    return float(x[col].iloc[0])


def vp(co, fam, cfg):
    v = pd.read_csv(AN / f"{co}_vs_population.csv").set_index(["family", "config"])
    return v.loc[(fam, cfg)]


def paired(co, fam, a, b, lam=0.5):
    p = pd.read_csv(AN / f"{co}_paired.csv")
    x = p[(p.family == fam) & np.isclose(p.lam, lam) & (p.method == a) & (p.comparator == b)]
    assert len(x) == 1, (co, fam, a, b, lam)
    return x.iloc[0]


def fail_share(co, fam, cfg, pop_fam=None):
    x, p = cost(co, fam, cfg), cost(co, pop_fam or fam, "population")
    return float(np.mean(x > p + FAIL_MARGIN))


SRC_VP = "results/analysis/{co}_vs_population.csv (analyze.py: configuration vs population policy of the family; means over evaluation seeds)"
SRC_PAIRED = "results/analysis/{co}_paired.csv (analyze.py: paired comparisons, participant-level Wilcoxon, Holm within cohort, family and lambda)"
SRC_SUMM = "results/analysis/{co}_summary.csv (analyze.py: cohort median of per-patient means over evaluation seeds)"


# methods ------------------------------------------------------------------

def methods_values():
    ver = json.loads((RES / "model" / "verification.json").read_text())
    assert all(t["match_2sf"] for t in ver["table3"].values())
    src = "results/model/verification.json (model_verification.py)"
    put("VER_NCOLS", str(len(ver["table3"])), src + ": number of tabulated states")
    put("VER_MAXDEV", upper(100 * ver["table3_max_rel_dev"], 1), src + ": max relative deviation of firing rates, rounded up")
    cyc = ver["cycles"]
    put("VER_CYCLES", join(f1(cyc[k]["peak_hz"]) for k in sorted(cyc)), src + ": simulated limit-cycle peak frequencies")
    put("VER_CYCLES_PAPER", join(f"{cyc[k]['paper_hz']:g}" for k in sorted(cyc)), src + ": published frequencies")
    mv = load_script("model_verification")
    put("VER_RES", f2(mv.CYCLE_FS / mv.CYCLE_NPERSEG), "scripts/model_verification.py: CYCLE_FS / CYCLE_NPERSEG")
    sc = json.loads((RES / "model" / "step_check.json").read_text())
    s2 = "results/model/step_check.json (step_check.py)"
    put("STEP_DIFF", upper(100 * sc["max_abs_rel_diff"], 1), s2 + ": max |relative change| of 13-30 Hz power, rounded up")
    put("STEP_NSEV", WORDS[len(sc["severity"])], s2 + ": number of severities")
    put("STEP_NC", WORDS[len(sc["delay_scale"])], s2 + ": number of delay scales")
    put("STEP_NSEED", WORDS[len(sc["seeds"])], s2 + ": number of noise realizations")
    an = pd.read_csv(RES / "patients" / "anchor.csv")
    dus, mad = an[an.cohort == "dusseldorf"], an[an.cohort == "madrid"]
    sa = "results/patients/anchor.csv (anchor_patients.py)"
    put("N_DUS_HEMI", str(len(dus)), sa + ": Duesseldorf rows")
    put("N_DUS_ON", str(int(dus.s_on.notna().sum())), sa + ": Duesseldorf rows with s_on")
    put("N_MAD_HEMI", str(len(mad)), sa + ": Madrid rows")
    put("N_MAD_ON", str(int(mad.s_on.notna().sum())), sa + ": Madrid rows with s_on")
    put("N_DUS_PAT", str(dus.patient.nunique()), sa + ": Duesseldorf participants")
    put("N_MAD_PAT", str(mad.patient.nunique()), sa + ": Madrid participants")
    put("N_MAD_PAT_ON", str(mad.dropna(subset=["s_on"]).patient.nunique()), sa + ": Madrid participants with s_on")
    per_pat = mad.groupby("patient").size()
    assert set(per_pat) == {1, 2}
    put("N_MAD_ONEHEMI", str(int((per_pat == 1).sum())), sa + ": Madrid participants with one hemisphere")
    rf = pd.read_csv(RES / "patients" / "recording_features.csv")
    rest = rf[rf.cohort == "dusseldorf"].rest_s
    put("DUS_REST_MIN", f"{np.floor(rest.min()):.0f}", "results/patients/recording_features.csv: min rest_s (Duesseldorf), floor")
    put("DUS_REST_MAX", f"{np.ceil(rest.max()):.0f}", "results/patients/recording_features.csv: max rest_s (Duesseldorf), ceil")
    put("CHI", f2(json.loads((RES / "patients" / "anchor_background.json").read_text())["chi"]),
        "results/patients/anchor_background.json: chi")
    for co, key in (("dev", "N_DEV"), ("test", "N_TEST"), ("synth", "N_SYNTH"), ("stress", "N_STRESS")):
        put(key, str(len(pids(co))), f"results/{co}/patients.csv: rows")
    assert int(VALUES["N_SYNTH"]) == N_SYNTH["synth"] and int(VALUES["N_STRESS"]) == N_SYNTH["stress"]
    put("CAL_TOTAL_S", f"{2 * study.REST_T + study.PROBE_REST + study.PROBE_STEP * len(study.PROBE_U):.0f}",
        "twin/study.py: 2 REST_T + PROBE_REST + 3 PROBE_STEP")
    lib = dict(np.load(RES / "patients" / "model_library.npz"))
    crit = {c: lib["unstable_s"][np.isclose(lib["unstable_c"], c)].min() for c in np.unique(lib["c"])
            if np.isclose(lib["unstable_c"], c).any()}
    stable = [c for c in np.unique(lib["c"]) if c not in crit]
    assert max(stable) < min(crit) and np.isclose(lib["s"].max(), 1.1)
    sl = "results/patients/model_library.npz (model_library.py): lowest unstable severity per delay scale"
    put("S_CRIT_MIN", f"{min(crit.values()):g}", sl + ", minimum")
    put("S_CRIT_MAX", f"{max(crit.values()):g}", sl + ", maximum")
    put("C_STABLE_MAX", f"{max(stable):g}", sl + ", largest delay scale without instability")
    pers = load_script("personalize")
    for fam in FAMS:
        assert len(json.loads((RES / "dev" / f"policy_population_{fam}.json").read_text())["history"]) == pers.ITERS[fam]
    put("POP_ITERS", join(str(pers.ITERS[f]) for f in FAMS)
        + " evaluations for the continuous, single-threshold and dual-threshold families", "scripts/personalize.py: ITERS")
    put("MODEL_EVALS", ", ".join(str(pers.ITERS[f]) for f in FAMS[:2]) + f" or {pers.ITERS['dual']}",
        "scripts/personalize.py: ITERS")
    budgets = {f: sorted(set(pers.DIRECT[f]) | {pers.DIRECT_MAX[f]}) for f in FAMS}
    names = {"continuous": "continuous", "single": "single threshold", "dual": "dual threshold"}
    put("DIRECT_BUDGETS", ", ".join(f"{join(str(b) for b in budgets[f])} ({names[f]})" for f in FAMS[:2])
        + f" and {join(str(b) for b in budgets['dual'])} ({names['dual']})", "scripts/personalize.py: DIRECT, DIRECT_MAX")
    allb = [b for f in FAMS for b in budgets[f]]
    put("DIRECT_TRIALS_RANGE", f"{min(allb)} to {max(allb)}", "scripts/personalize.py: DIRECT, DIRECT_MAX")
    put("BO_NINIT_DUAL", str(study.N_INIT[study.POLICY_BOX["dual"].d]), "twin/study.py: N_INIT for 5 dimensions")
    pr = load_script("probe_rule")
    put("RULE_ITERS", f"{pr.ITERS['rule1']} evaluations for the probe-ratio rule and {pr.ITERS['rule2']} for the "
        "calibration-feature rule", "scripts/probe_rule.py: ITERS")
    cal = load_script("calibrate_twins")
    put("TWIN_ITERS", str(cal.TWIN_ITERS), "scripts/calibrate_twins.py: TWIN_ITERS")
    dr = load_script("drift")
    put("DRIFT", f"{dr.DRIFT:g}", "scripts/drift.py: DRIFT")
    put("DRIFT_ITERS", str(dr.DRIFT_ITERS), "scripts/drift.py: DRIFT_ITERS")
    capped = {}
    for co in ("dev", "test"):
        pt = pd.read_csv(RES / co / "patients.csv")
        capped[co] = int(((pt.s_off + dr.DRIFT > 1.1) | (pt.s_on + dr.DRIFT > 1.1)).sum())
    assert capped["test"] == 0
    put("DRIFT_NCAPPED", WORDS[capped["dev"]], "results/dev/patients.csv: patients with s + DRIFT > 1.1")
    put("FAIL_MARGIN", f"{FAIL_MARGIN:g}", "scripts/report_values.py: FAIL_MARGIN")
    asens = json.loads((AN / "anchor_sensitivity.json").read_text())
    sa2 = "results/analysis/anchor_sensitivity.json (anchor_sensitivity.py)"
    put("ANC_TEST_C_CHANGED", WORDS[asens["madrid"]["c_changed"]], sa2 + ": Madrid hemispheres with changed delay scale")
    assert asens["madrid"]["max_abs_dc"] <= 0.05 + 1e-9
    put("ANC_TEST_MAX_DS", f2(max(asens["madrid"]["max_abs_ds_off"], asens["madrid"]["max_abs_ds_on"])),
        sa2 + ": max |change| of Madrid s_off and s_on")
    put("ANC_TEST_MED_DS", f3(asens["madrid"]["median_abs_ds_off"]), sa2 + ": median |change| of Madrid s_off")
    ac = pd.read_csv(AN / "anchor_sensitivity.csv")
    ac = ac[ac.cohort == "madrid"]
    sa3 = "results/analysis/anchor_sensitivity.csv (Madrid rows)"
    put("ANC_TEST_NOFF_CHANGED", str(int((ac.s_off_dev - ac.s_off).abs().gt(1e-9).sum())),
        sa3 + ": hemispheres with changed s_off")
    on = ac.dropna(subset=["s_on"])
    put("ANC_TEST_N_ON", str(len(on)), sa3 + ": hemispheres with an on-medication recording")
    put("ANC_TEST_NON_CHANGED", str(int((on.s_on_dev - on.s_on).abs().gt(1e-9).sum())),
        sa3 + ": hemispheres with changed s_on")
    put("ANC_TEST_MED_DS_ON", f3(float((on.s_on_dev - on.s_on).abs().median())),
        sa3 + ": median |change| of s_on")
    put("CHI_DEV", f2(asens["chi_dev"]), sa2 + ": chi of Duesseldorf off-medication recordings")


def anchor_values():
    an = pd.read_csv(RES / "patients" / "anchor.csv")
    sa = "results/patients/anchor.csv"
    ok = an.peak_db_off >= 1.5
    put("N_PEAK15", str(int(ok.sum())), sa + ": hemispheres with off-medication peak >= 1.5 dB")
    put("N_HEMI", str(len(an)), sa + ": hemispheres")
    put("ANC_MAXHZ", f"{(an.model_peak_hz_off - an.peak_hz_off).abs()[ok].max():g}", sa + ": max |model - recorded| peak Hz")
    put("ANC_MAXDB", upper((an.model_peak_db_off - an.peak_db_off).abs()[ok].max(), 2),
        sa + ": max |model - recorded| peak dB, rounded up")
    pr = an.dropna(subset=["s_on"])
    put("N_SON_LOWER", str(int((pr.s_on < pr.s_off).sum())), sa + ": hemispheres with s_on < s_off")
    put("N_PAIRED", str(len(pr)), sa + ": hemispheres with s_on")
    d = pd.read_csv(RES / "patients" / "virtual_vs_recorded.csv")
    sv = "results/patients/virtual_vs_recorded.csv (fig_anchoring.py)"
    for co, key in (("dusseldorf", "DEV"), ("madrid", "TEST")):
        x = d[d.cohort == co]
        put(f"RHO_DB_{key}", f2(spearmanr(x.rec_db, x.sim_db)[0]), sv + f": Spearman rec_db vs sim_db ({co})")
        y = x.dropna(subset=["rec_db_on", "sim_db_on"])
        put(f"RHO_DB_ON_{key}", f2(spearmanr(y.rec_db_on, y.sim_db_on)[0]), sv + f": Spearman on medication ({co})")
        put(f"PCT_HZ_{key}", pct(np.mean((x.rec_hz - x.sim_hz).abs() <= 1)), sv + f": share |rec_hz - sim_hz| <= 1 ({co})")
    med = d.rec_db.median()
    dhz = (d.rec_hz - d.sim_hz).abs()
    big = dhz > 3
    assert (d.rec_db[big] < med).all()
    put("MED_REC_DB", f1(med), sv + ": median recorded peak height")
    put("N_HZ3", str(int(big.sum())), sv + ": hemispheres with |frequency difference| > 3 Hz")


def twin_values():
    acc = pd.read_csv(AN / "twin_accuracy.csv")
    ref = acc[acc.step == "refined"].set_index(["cohort", "param"])
    rst = acc[acc.step == "rest"].set_index(["cohort", "param"])
    st = "results/analysis/twin_accuracy.csv (twin_accuracy.py), step refined"
    sr = "results/analysis/twin_accuracy.csv (twin_accuracy.py), step rest"
    for k, name in (("c", "C"), ("s_off", "SOFF"), ("s_on", "SON"), ("g", "G")):
        put(f"TID_TEST_{name}", f2(ref.rho[("test", k)]), st + f": Spearman, test, {k}")
    put("TID_TEST_SOFF_REST", f2(rst.rho[("test", "s_off")]), sr + ": Spearman, test, s_off")
    assert abs(rst.rho[("test", "s_off")] - ref.rho[("test", "s_off")]) < 0.02
    for k, name in (("s_off", "SOFF"), ("s_on", "SON")):
        assert ref.mae[("test", k)] > rst.mae[("test", k)]
        put(f"TID_TEST_{name}_MAE_REST", f3(rst.mae[("test", k)]), sr + f": median |error|, test, {k}")
        put(f"TID_TEST_{name}_MAE", f3(ref.mae[("test", k)]), st + f": median |error|, test, {k}")
    tw, ini = pd.read_csv(RES / "test" / "twin.csv"), pd.read_csv(RES / "test" / "twin_initial.csv")
    put("DS_TEST_MED", sgn(float(np.median(tw.s_off - ini.s_off))), "results/test/twin.csv - twin_initial.csv: median severity correction")
    put("TID_STRESS_C", f2(ref.rho[("stress", "c")]), st + ": Spearman, stress, c")
    put("TID_STRESS_SOFF", f2(ref.rho[("stress", "s_off")]), st + ": Spearman, stress, s_off")
    put("TID_STRESS_GMAE", f2(ref.mae[("stress", "g")]), st + ": median |log g error|, stress")
    put("TID_TEST_GMAE", f2(ref.mae[("test", "g")]), st + ": median |log g error|, test")
    cohorts = ("dev", "test", "synth", "stress", "test_rest30", "test_rest120", "test_cal1", "test_cal2")
    lowest = {co: ref.rho.loc[co].idxmin() for co in cohorts}
    assert all(p == "g" for co, p in lowest.items() if co != "stress") and lowest["stress"] == "c"
    for k in ("c", "s_off", "s_on"):
        assert ref.rho[("stress", k)] == min(ref.rho[(co, k)] for co in ("dev", "test", "synth", "stress"))
    assert ref.mae[("stress", "g")] == max(ref.mae[(co, "g")] for co in cohorts)
    prior = {co: float(np.median(np.abs(np.log(pd.read_csv(RES / co / "patients.csv").g)))) for co in cohorts}
    assert all(prior[co] < ref.mae[(co, "g")] for co in cohorts)
    put("PRIOR_TEST_GMAE", f2(prior["test"]), "results/test/patients.csv: median |log g| (error of a fixed efficacy of 1)")
    g = tw.g.values
    lo, hi = study.TWIN_BOX.spec[1][1], study.TWIN_BOX.spec[1][2]
    put("TID_TEST_GBOUND_HI", pct(np.mean(g >= hi * 0.99)), "results/test/twin.csv: share of g within 1% of the upper bound")
    put("TID_TEST_GBOUND_LO", pct(np.mean(g <= lo * 1.01)), "results/test/twin.csv: share of g within 1% of the lower bound")
    rows = []
    for co in cohorts:
        r = ref.loc[co]
        rows.append(f"{COH_NAME[co]} & {int(r.n.iloc[0])} & " + " & ".join(f2(r.rho[k]) for k in ("c", "s_off", "s_on", "g"))
                    + f" & {f2(r.mae['g'])} & {f2(prior[co])} \\\\")
    put("TAB_TWINID", "\n".join(rows), st + "; prior from results/<cohort>/patients.csv")


# results --------------------------------------------------------------------

def adaptation_values():
    adapt, adapt_d, single = [], [], []
    for co in ALL4:
        _, m = seed_means(co)
        x = m[(m.family == "dual") & np.isclose(m.lam, 0.5)]
        for (meth, b), g in x.groupby(["method", "budget"]):
            if meth.startswith(("twin_opt", "twinrest")):
                continue
            share = 100 * np.mean(g.V * CL.R_MAX > ADAPT)
            (adapt_d if meth == "direct" else adapt).append(share)
        y = m[(m.family == "single") & (m.method == "twin") & np.isclose(m.lam, 0.5)]
        single.append(100 * np.mean(y.V * CL.R_MAX > ADAPT))
    sa = "results/<cohort>/evaluation.csv: share of patients with mean command change (V x R_MAX, mean over seeds) > 0.1 mV/s"
    put("DUAL_ADAPT_MAX", upper(max(adapt), 1), sa + "; population, model-tuned and verified dual threshold, max over cohorts")
    put("DUAL_ADAPT_DMAX", upper(max(adapt_d), 1), sa + "; direct dual threshold, max over cohorts and budgets")
    put("SINGLE_ADAPT_MIN", r0(min(single)), sa + "; model-tuned single threshold, min over cohorts")
    put("SINGLE_ADAPT_MAX", r0(max(single)), sa + "; model-tuned single threshold, max over cohorts")
    rho = {}
    for co in ALL4:
        twc = json.loads((RES / co / "policy_twin_continuous.json").read_text())["params"]["a"]
        twd = json.loads((RES / co / "policy_twin_dual.json").read_text())["params"]
        rho[co] = spearmanr(twc, np.array(twd["floor"]) * np.array(twd["a_max"]))[0]
    sp = "results/<cohort>/policy_twin_{continuous,dual}.json: Spearman of continuous amplitude vs floor x a_max"
    put("RHO_CONT_DUAL", f2(rho["test"]), sp + ", test")
    others = [rho[co] for co in ("dev", "synth", "stress")]
    put("RHO_CONT_DUAL_MIN", f2(min(others)), sp + ", min over dev, synth, stress")
    put("RHO_CONT_DUAL_MAX", f2(max(others)), sp + ", max over dev, synth, stress")
    for co, key in (("test", "DIRECT_FLOOR"), ("synth", "DIRECT_FLOOR_SYNTH"), ("stress", "DIRECT_FLOOR_STRESS")):
        d = json.loads((RES / co / "policy_direct_dual.json").read_text())["params_by_budget"]
        put(key, f2(np.median(d[max(d, key=int)]["floor"])), f"results/{co}/policy_direct_dual.json: median floor after the largest budget")
    put("LARGE_MED", f"{LARGE_MED:g}", "scripts/report_values.py: LARGE_MED")
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R")):
        pt = pd.read_csv(RES / co / "patients.csv").set_index("pid")
        big = pt.index[pt.s_off - pt.s_on >= LARGE_MED - 1e-9]
        _, m = seed_means(co)
        bmax = m[(m.family == "dual") & (m.method == "direct")].budget.max()
        x = m[(m.family == "dual") & (m.method == "direct") & (m.budget == bmax)].set_index("pid").reindex(big)
        assert x.V.notna().all() and len(x)
        put(f"LM_{C}", str(int((x.V * CL.R_MAX <= ADAPT).sum())),
            f"results/{co}: patients with s_off - s_on >= 1 whose direct-{bmax} dual policy changed by <= 0.1 mV/s")
        put(f"LM_{C}_N", str(len(x)), f"results/{co}/patients.csv: patients with s_off - s_on >= 1")


def example_values():
    tr = pd.read_csv(RES / "test" / "traces.csv")
    pid = tr.pid.iloc[0]
    x = pd.DataFrame({m: cost("test", "dual", m) for m in ("population", "twin")})
    gain = (x.population - x.twin).sort_values()
    assert gain.index[len(gain) // 2] == pid
    late = tr.t >= CL.BURN
    st = "results/test/traces.csv (fig_traces.py, first evaluation seed)"
    put("EX_U_TWD", f1(tr.loc[late, "Dual threshold, model-tuned|u"].median()), st + ": median amplitude, model-tuned dual")
    put("EX_U_POPD", f1(tr.loc[late, "Dual threshold, population|u"].median()), st + ": median amplitude, population dual")
    pop = json.loads((RES / "dev" / "policy_population_dual.json").read_text())["params"]
    lim = float(np.ravel(pop["floor"])[0] * np.ravel(pop["a_max"])[0])
    assert abs(tr.loc[late, "Dual threshold, population|u"] - lim).max() < 0.05
    us = tr.loc[late, "Single threshold, model-tuned|u"]
    assert us.max() - us.min() < 0.1
    put("EX_US", f1(us.median()), st + ": median amplitude, model-tuned single (range < 0.1 mV)")


def personalized_values():
    put("T_NONE", f3(smed("test", "none", "none")), SRC_SUMM.format(co="test") + ": no stimulation")
    put("T_DUAL_POP", f3(smed("test", "dual", "population")), SRC_SUMM.format(co="test") + ": population dual")
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
            r = paired(co, fam, "twin", "population")
            s = SRC_PAIRED.format(co=co) + f": {fam}, twin vs population"
            put(f"{C}_{F}_BETTER", pct(r.frac_better), s + ", frac_better")
            put(f"{C}_{F}_DIFF", sgn(r.median_diff), s + ", median_diff")
            put(f"{C}_{F}_PH", pfmt(r.p_holm), s + ", p_holm")
            if co == "test":
                put(f"{C}_{F}_CILO", sgn(r.ci_lo), s + ", ci_lo")
                put(f"{C}_{F}_CIHI", sgn(r.ci_hi), s + ", ci_hi")
                put(f"{C}_{F}_P", pfmt(r.p), s + ", participant-level p")
    for co in HELD:
        for fam in ("continuous", "dual"):
            assert paired(co, fam, "twin", "population").p_holm < 0.05, (co, fam)
    for fam in ("continuous", "dual"):
        assert paired("dev", fam, "twin", "population").p_holm >= 0.05
    shares = [paired(co, fam, "twin", "population").frac_better for co in HELD for fam in ("continuous", "dual")]
    s = "results/analysis/{test,synth,stress}_paired.csv: twin vs population, continuous and dual, frac_better"
    put("ABS_BETTER_MIN", pct(min(shares)), s + ", min")
    put("ABS_BETTER_MAX", pct(max(shares)), s + ", max")
    sm = SRC_SUMM.format(co="test")
    put("T_DUAL_U_TW", f3(smed("test", "dual", "twin", "U_median")), sm + ": U, model-tuned dual")
    put("T_DUAL_U_POP", f3(smed("test", "dual", "population", "U_median")), sm + ": U, population dual")
    put("T_DUAL_B_TW", f3(smed("test", "dual", "twin", "B_median")), sm + ": B, model-tuned dual")
    put("T_DUAL_B_POP", f3(smed("test", "dual", "population", "B_median")), sm + ": B, population dual")
    for co in ALL4:
        for fam in ("continuous", "dual"):
            assert smed(co, fam, "twin", "U_median") < smed(co, fam, "population", "U_median")
            assert smed(co, fam, "twin", "B_median") > smed(co, fam, "population", "B_median")
    fails = {(co, fam): fail_share(co, fam, "twin") for co in ALL4 for fam in ("continuous", "dual")}
    sf = "results/<cohort>/evaluation.csv: share of patients with model-tuned cost > population cost + 0.05 (seed means)"
    put("TW_FAIL_MIN", r0(100 * min(fails.values())), sf + ", min over cohorts and continuous/dual")
    put("TW_FAIL_MAX", r0(100 * max(fails.values())), sf + ", max over cohorts and continuous/dual")
    assert max(fails, key=fails.get)[0] == "stress"
    fixed_excess, fixed_largest = {}, {}
    for co in ALL4:
        x = pd.read_csv(RES / co / "fixed_amplitude.csv")
        x = x[x.seed.isin(EVAL_SEEDS)].groupby("pid").J.mean()
        pop = cost(co, "continuous", "population")
        excess = x.reindex(pop.index).values - pop.values
        fixed_excess[co], fixed_largest[co] = float(np.mean(excess > FAIL_MARGIN)), float(excess.max())
    cont = [fails[(co, "continuous")] for co in ALL4]
    assert all(fixed_excess[co] > fails[(co, "continuous")] for co in ALL4)
    put("TW_FAILC_MIN", pct(min(cont)), sf + ", continuous family, min over cohorts")
    put("TW_FAILC_MAX", pct(max(cont)), sf + ", continuous family, max over cohorts")
    sx = "results/<cohort>/fixed_amplitude.csv: share of patients with fixed-amplitude cost > population cost + 0.05 (seed means)"
    put("FX_FAIL_MIN", pct(min(fixed_excess.values())), sx + ", min over cohorts")
    put("FX_FAIL_MAX", pct(max(fixed_excess.values())), sx + ", max over cohorts")
    for co, K in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        put(f"FX_{K}_EXC", f2(fixed_largest[co]),
            f"results/{co}/fixed_amplitude.csv (seed means): max of (fixed amplitude - population)")
    se = "results/<cohort>/evaluation.csv (seed means): max over continuous and dual of "
    for co, K in (("test", "TEST"), ("dev", "DEV"), ("synth", "SYNTH"), ("stress", "STRESS")):
        d = [cost(co, fam, "twin") - cost(co, fam, "population") for fam in ("continuous", "dual")]
        put(f"EXC_{K}", f2(max(x.max() for x in d)), se + f"(model-tuned - population), {co}")
        put(f"EXCP_{K}", f2(max((-x).max() for x in d)), se + f"(population - model-tuned), {co}")
    for co, C in (("test", "T"), ("synth", "S")):
        r = paired(co, "single", "twin", "population")
        assert r.p_holm >= 0.05
        s = SRC_PAIRED.format(co=co) + ": single, twin vs population"
        put(f"{C}_SING_BETTER", pct(r.frac_better), s + ", frac_better")
        put(f"{C}_SING_DIFF", sgn(r.median_diff), s + ", median_diff")
        put(f"{C}_SING_PH", pfmt(r.p_holm), s + ", p_holm")


def noise_values():
    sds = []
    for co in ALL4:
        s = summary(co)
        sds += list(s[(s.family != "none")].J_sd_seed_median)
    put("NOISE_SD_MAX", upper(max(sds), 3), "results/analysis/<cohort>_summary.csv: J_sd_seed_median, max over stimulation configurations")
    dev_pct, dev_diff = {f: [] for f in FAMS}, {f: [] for f in FAMS}
    for co in ALL4:
        s = pd.read_csv(AN / f"{co}_seeds.csv")
        s = s[(s.comparator == "population") & s.method.isin(["twin", "checked_ind"])]
        for (fam, m), g in s.groupby(["family", "method"]):
            mean = vp(co, fam, m)
            dev_pct[fam].append(100 * (g.frac_better - mean.frac_better).abs().max())
            dev_diff[fam].append((g.median_diff - mean.median_diff).abs().max())
    ss = ("results/analysis/<cohort>_seeds.csv and <cohort>_vs_population.csv: largest deviation of a single cycle from the "
          "four-cycle mean, twin and verified vs population, ")
    two = ("continuous", "dual")
    put("SEED_RANGE_PCT", upper(max(max(dev_pct[f]) for f in two), 1), ss + "continuous and dual, frac_better (percentage points), rounded up")
    put("SEED_RANGE_DIFF", upper(max(max(dev_diff[f]) for f in two), 3), ss + "continuous and dual, median_diff, rounded up")
    put("SEED_RANGE_PCT_S", upper(max(dev_pct["single"]), 1), ss + "single, frac_better (percentage points), rounded up")
    var = pd.read_csv(AN / "variance.csv")
    t = var[var.cohort.isin(["dev", "test"])].icc_participant
    assert t.max() < 0.005
    put("ICC_TEST", f2(t.max()), "results/analysis/variance.csv (reliability.py): icc_participant, dev and test, max")
    sy = var[var.cohort == "synth"]
    put("ICC_SYNTH_PART", f2(sy.icc_participant.max()), "results/analysis/variance.csv: icc_participant, synth, max over families")
    put("ICC_SYNTH_SRC", f2(sy.icc_source.max()), "results/analysis/variance.csv: icc_source, synth, max over families")


def verified_values():
    share_kept, better, worse, fail, shared, gap = [], [], [], [], [], []
    for co in ALL4:
        for fam in FAMS:
            x, p = cost(co, fam, "checked_ind"), cost(co, fam, "population")
            share_kept.append(kept(co, fam, "checked_ind"))
            worse.append(np.mean(x > p))
            fail.append(np.mean(x > p + FAIL_MARGIN))
            rr = paired(co, fam, "checked_ind", "population")
            assert rr.p_holm < 0.05, (co, fam, rr.p_holm)
            xs = cost(co, fam, "checked")
            assert np.mean(xs < p) >= np.mean(x < p) and np.mean(xs > p) <= np.mean(x > p)
            shared.append(abs(np.mean(xs < p) - np.mean(x < p)))
            shared.append(abs(np.mean(xs > p) - np.mean(x > p)))
            if co in HELD and fam != "single":
                better.append(rr.frac_better)
                gap.append(abs(rr.median_diff - paired(co, fam, "twin", "population").median_diff))
    sv = "results/<cohort>/evaluation.csv: verified policy (checked_ind), means over seeds"
    sk = "results/<cohort>/check_trials.csv: share with a model-tuned trial cost not above the population trial cost"
    put("CHK_KEPT_MIN", r0(100 * min(share_kept)), sk + ", min over cohorts and families")
    put("CHK_KEPT_MAX", r0(100 * max(share_kept)), sk + ", max")
    put("CHK_BETTER_MIN", pct(min(better)), "results/analysis/{test,synth,stress}_paired.csv: checked_ind vs population, continuous and dual, frac_better, min")
    put("CHK_BETTER_MAX", pct(max(better)), "results/analysis/{test,synth,stress}_paired.csv: checked_ind vs population, frac_better, max")
    assert max(gap) < 0.0005
    put("CHK_WORSE_MAX", f"{np.ceil(100 * max(worse) - 1e-9) + 0.0:.0f}", sv + ": share with higher cost than population, max, rounded up")
    assert max(fail) == 0
    put("CHK_SHARED_DIFF", upper(100 * max(shared), 1), sv + ": max |difference| of better/worse shares between checked and checked_ind")
    for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
        r = paired("test", fam, "checked_ind", "population")
        s = SRC_PAIRED.format(co="test") + f": {fam}, checked_ind vs population"
        put(f"TC_{F}_DIFF", sgn(r.median_diff), s + ", median_diff")
        put(f"TC_{F}_PH", pfmt(r.p_holm), s + ", p_holm")


def budget_values():
    s = SRC_PAIRED.format(co="test")
    for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
        for t, T in (("titration_3", "T3"), ("titration_5", "T5")):
            r = paired("test", fam, "twin", t)
            assert r.ci_lo < 0 <= r.ci_hi and r.p_holm >= 0.05, (fam, t)
            put(f"TV_{T}_{F}", sgn(r.median_diff), s + f": {fam}, twin vs {t}, median_diff")
            put(f"TV_{T}_{F}_CILO", sgn(r.ci_lo), s + f": {fam}, twin vs {t}, ci_lo")
            put(f"TV_{T}_{F}_CIHI", sgn(r.ci_hi), s + f": {fam}, twin vs {t}, ci_hi")
            if T == "T5":
                put(f"TV_{T}_{F}_PH", pfmt(r.p_holm), s + f": {fam}, twin vs {t}, p_holm")
    for fam, b in (("continuous", "direct_5"), ("dual", "direct_10")):
        r = paired("test", fam, "twin", b)
        assert r.ci_lo < 0 < r.ci_hi and r.p_holm >= 0.05
    better = [paired("test", "continuous", "twin", f"direct_{b}") for b in (10, 20)] + \
             [paired("test", "dual", "twin", f"direct_{b}") for b in (20, 40, 60)]
    assert all(r.p_holm < 0.05 and r.median_diff < 0 for r in better)
    put("TV_DBETTER", rng(f3(min(-r.median_diff for r in better)), f3(max(-r.median_diff for r in better))),
        s + ": -median_diff of twin vs direct_10/20 (continuous) and direct_20/40/60 (dual), min to max")
    put("TV_DBETTER_PMAX", p_upper(max(r.p_holm for r in better)), s + ": same, p_holm max, rounded up")
    ss = SRC_PAIRED.format(co="synth")
    for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
        r = paired("synth", fam, "twin", "titration_3")
        assert r.median_diff > 0 and r.p_holm >= 0.05
        put(f"S_T3_{F}", sgn(r.median_diff), ss + f": {fam}, twin vs titration_3, median_diff")
        put(f"S_T3_{F}_PH", pfmt(r.p_holm), ss + f": {fam}, twin vs titration_3, p_holm")
    sm = SRC_PAIRED.format(co="stress")
    t3 = [paired("stress", fam, "twin", "titration_3") for fam in ("continuous", "dual")]
    assert all(r.median_diff < 0 and r.p_holm < 0.05 for r in t3)
    for r, F in zip(t3, ("CONT", "DUAL")):
        put(f"R_T3_{F}_NEG", f3(-r.median_diff), sm + f": {r.family}, -median_diff of twin vs titration_3")
    put("R_T3_PMAX", p_upper(max(r.p_holm for r in t3)), sm + ": twin vs titration_3, p_holm max, rounded up")
    put("R_T3_MEAN_MIN", f2(min(-r.mean_diff for r in t3)), sm + ": -mean_diff of twin vs titration_3, min")
    put("R_T3_MEAN_MAX", f2(max(-r.mean_diff for r in t3)), sm + ": same, max")
    sr = "results/analysis/{synth,stress}_paired.csv"
    t5 = [paired(co, fam, "twin", "titration_5") for co in ("synth", "stress") for fam in ("continuous", "dual")]
    assert all(r.median_diff < 0 and r.p_holm < 0.05 for r in t5)
    put("SR_T5_MIN", f3(min(-r.median_diff for r in t5)), sr + ": -median_diff of twin vs titration_5, continuous and dual, min")
    put("SR_T5_MAX", f3(max(-r.median_diff for r in t5)), sr + ": same, max")
    put("SR_T5_PMAX", p_upper(max(r.p_holm for r in t5)), sr + ": same, p_holm max, rounded up")
    ref = [paired(co, "dual", "twin", "direct_60") for co in ("synth", "stress")]
    assert all(r.median_diff < 0 and r.p_holm < 0.05 for r in ref)
    put("SR_REF_MIN", f3(min(-r.median_diff for r in ref)), sr + ": -median_diff of dual twin vs direct_60, min")
    put("SR_REF_MAX", f3(max(-r.median_diff for r in ref)), sr + ": same, max")
    put("SR_REF_PMAX", p_upper(max(r.p_holm for r in ref)), sr + ": same, p_holm max, rounded up")
    first = []
    for co in HELD:
        p = pd.read_csv(AN / f"{co}_paired.csv")
        x = p[np.isclose(p.lam, 0.5) & (p.family == "dual") & (p.method == "twin") & p.comparator.str.startswith("direct_")]
        ok = sorted(int(c.split("_")[1]) for c, d, ph in zip(x.comparator, x.median_diff, x.p_holm) if d < 0 and ph < 0.05)
        first.append(ok[0])
    put("DUAL_DB_MIN", str(min(first)), "results/analysis/{test,synth,stress}_paired.csv: smallest direct budget significantly better than the dual twin, min over cohorts")
    put("DUAL_DB_MAX", str(max(first)), "same, max over cohorts")
    rho = json.loads((RES / "dev" / "rule_rule1.json").read_text())["params"]["rho"]
    assert np.isclose(rho, rules.RULE_BOX["rule1"].spec[0][1])
    put("RULE1_TARGET", f"{rho:g}", "results/dev/rule_rule1.json: tuned target (lower bound of RULE_BOX)")
    a1 = np.asarray(json.loads((RES / "test" / "policy_rule1_continuous.json").read_text())["params"]["a"])
    put("RULE1_MAX_TEST", pct(np.mean(np.isclose(a1, CL.U_MAX))), "results/test/policy_rule1_continuous.json: share at 10 mV")
    put("RULE1_WORSE_TEST", pct(vp("test", "continuous", "rule1").frac_worse), SRC_VP.format(co="test") + ": rule1 frac_worse")
    w = [vp(co, "continuous", "rule1").frac_worse for co in ("dev", "synth", "stress")]
    put("RULE1_WORSE_MIN", pct(min(w)), "results/analysis/{dev,synth,stress}_vs_population.csv: rule1 frac_worse, min")
    put("RULE1_WORSE_MAX", pct(max(w)), "results/analysis/{dev,synth,stress}_vs_population.csv: rule1 frac_worse, max")
    v = vp("test", "continuous", "rule2")
    sv = SRC_VP.format(co="test") + ": rule2"
    put("T_RULE2_BETTER", pct(v.frac_better), sv + ", frac_better")
    put("T_RULE2_DIFF", sgn(v.median_diff), sv + ", median_diff")
    put("T_RULE2_CILO", sgn(v.ci_lo), sv + ", ci_lo")
    put("T_RULE2_CIHI", sgn(v.ci_hi), sv + ", ci_hi")
    w = [vp(co, "continuous", "rule2").frac_better for co in ("dev", "synth", "stress")]
    put("R2_POP_MIN", pct(min(w)), "results/analysis/{dev,synth,stress}_vs_population.csv: rule2 frac_better, min")
    put("R2_POP_MAX", pct(max(w)), "results/analysis/{dev,synth,stress}_vs_population.csv: rule2 frac_better, max")
    tb = []
    for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
        r = paired("test", fam, "twin", "rule2")
        assert r.median_diff > 0
        tb.append(r.frac_better)
        put(f"TV_R2_{F}", f3(r.median_diff), s + f": {fam}, twin vs rule2, median_diff")
    put("R2_TW_BETTER_MIN", pct(min(tb)), s + ": twin vs rule2, frac_better, min over continuous and dual")
    put("R2_TW_BETTER_MAX", pct(max(tb)), s + ": twin vs rule2, frac_better, max")
    ph = [paired(co, fam, "twin", "rule2").p_holm for co in ALL4 for fam in ("continuous", "dual")]
    assert min(ph) >= 0.05
    put("R2_PH_MIN", f3(min(ph)), "results/analysis/<cohort>_paired.csv: twin vs rule2 p_holm, min over cohorts, continuous and dual families")
    ps = [paired(co, "single", "twin", "rule2") for co in ("test", "synth", "stress")]
    assert all(r.p_holm < 0.05 and r.median_diff < 0 for r in ps)
    put("R2_SG_PMAX", p_upper(max(r.p_holm for r in ps)), "results/analysis/{test,synth,stress}_paired.csv: single-threshold twin vs rule2 p_holm, max, rounded up")


def lambda_values():
    lr = pd.read_csv(AN / "lambda_reweight.csv")
    cross = []
    for (co, fam), g in lr[(lr.method == "twin") & lr.family.isin(["continuous", "dual"])].groupby(["cohort", "family"]):
        g = g.sort_values("lam")
        x, y = g.lam.values, g.median_diff.values
        k = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
        assert len(k) == 1, (co, fam)
        k = k[0]
        cross.append(x[k] + (0 - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k]))
    sl = "results/analysis/lambda_reweight.csv (reliability.py): lambda at which the median paired difference twin vs population crosses zero (linear interpolation), continuous and dual, all cohorts"
    put("LAM_CROSS_MIN", lower(min(cross), 2), sl + ", min rounded down")
    put("LAM_CROSS_MAX", upper(max(cross), 2), sl + ", max rounded up")
    better, diff, chk = [], [], []
    s = SRC_PAIRED.format(co="test") + ": twin@lam vs population@lam"
    for lam, L in ((0.25, "025"), (1.0, "1")):
        for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
            r = paired("test", fam, f"twin@{lam:g}", f"population@{lam:g}", lam=lam)
            better.append(r.frac_better)
            diff.append(r.median_diff)
            put(f"LAM{L}_PH_{F}", pfmt(r.p_holm), s + f", {fam}, lam {lam:g}, p_holm")
            assert (r.p_holm < 0.05) == (lam == 1.0), (lam, fam, r.p_holm)
            med = [smed("test", fam, f"{cfg}@{lam:g}") for cfg in ("population", "twin")]
            assert (med[0] < med[1]) == (lam == 0.25), (lam, fam, med)
            for m, K in zip(med, ("POP", "TW")):
                put(f"LAM{L}_MED_{F}_{K}", f3(m), SRC_SUMM.format(co="test") + f": {fam}, lam {lam:g}, J_median")
            chk.append(paired("test", fam, f"checked_ind@{lam:g}", f"population@{lam:g}", lam=lam).p_holm)
    put("LAM_BETTER_MIN", pct(min(better)), s + ", lam 0.25 and 1, continuous and dual, frac_better min")
    put("LAM_BETTER_MAX", pct(max(better)), s + ", frac_better max")
    put("LAM_DIFF_MIN", f3(min(diff)), s + ", median_diff min")
    put("LAM_DIFF_MAX", f3(max(diff)), s + ", median_diff max")
    assert max(chk) < 0.05
    put("LAM_CHK_PMAX", p_upper(max(chk)), SRC_PAIRED.format(co="test") + ": checked_ind@lam vs population@lam, p_holm max, rounded up")


def identifiability_values():
    idf = pd.read_csv(AN / "identifiability.csv")
    g = idf[idf.quantity == "g"]
    si = "results/analysis/identifiability.csv (reliability.py)"
    put("IDG_RHO_MIN", f2(g.rho.min()), si + ": Spearman regret vs |log g error|, min over cohorts and families")
    put("IDG_RHO_MAX", f2(g.rho.max()), si + ": same, max")
    assert (g.rho > 0).all()
    s = idf[idf.quantity == "s_off"]
    put("IDS_RHO_MIN", f2(s.rho.min()), si + ": Spearman regret vs |s_off error|, min")
    put("IDS_RHO_MAX", f2(s.rho.max()), si + ": Spearman regret vs |s_off error|, max")
    assert (s.rho > 0).all()
    gi, sx = g.set_index(["cohort", "family"]).rho, s.set_index(["cohort", "family"]).rho
    for co in ("synth", "stress"):
        assert gi[(co, "dual")] > sx[(co, "dual")]
    put("IDG_RHO_SR", f"{f2(gi[('synth', 'dual')])} and {f2(gi[('stress', 'dual')])}", si + ": g, synth and stress, dual")
    put("IDS_RHO_SR", f"{f2(sx[('synth', 'dual')])} and {f2(sx[('stress', 'dual')])}", si + ": s_off, synth and stress, dual")
    put("IDG_RHO_T", f"{f2(gi[('test', 'continuous')])} and {f2(gi[('test', 'dual')])}", si + ": g, test, continuous and dual")
    put("IDS_RHO_T", f"{f2(sx[('test', 'continuous')])} and {f2(sx[('test', 'dual')])}", si + ": s_off, test, continuous and dual")
    c = idf[idf.quantity == "c"]
    put("IDC_RHO_MAX", upper(c.rho.abs().max(), 2), si + ": |Spearman| regret vs |c error|, max, rounded up")
    mm = idf[idf.quantity == "mismatch"]
    assert len(mm) == 1 and mm.p.iloc[0] > 0.05
    put("IDG_MISMATCH_RHO", f"{mm.rho.iloc[0]:.2f}", si + ": Spearman regret vs mismatch size, stress "
        "(used in math mode)")
    b = idf[idf.quantity == "bound"]
    put("IDG_BOUND_MIN", f3(b.median_regret.min()), si + ": median regret at an efficacy bound, min")
    put("IDG_BOUND_MAX", f3(b.median_regret.max()), si + ": same, max")
    put("IDG_OTHER_MIN", f3(b.median_regret_other.min()), si + ": median regret of the other patients, min")
    put("IDG_OTHER_MAX", f3(b.median_regret_other.max()), si + ": same, max")
    assert (b.median_regret > b.median_regret_other).all()


def replicate_values():
    s = SRC_VP.format(co="test")
    for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
        v = vp("test", fam, "twinrest")
        put(f"REST_{F}_BETTER", pct(v.frac_better), s + f": {fam} twinrest frac_better")
        put(f"REST_{F}_DIFF", sgn(v.median_diff), s + f": {fam} twinrest median_diff")
        r = paired("test", fam, "twinrest", "twin")
        put(f"REST_{F}_VS_TW", sgn(r.median_diff), SRC_PAIRED.format(co="test") + f": {fam}, twinrest vs twin, median_diff")
    x, p = cost("test", "dual", "twinrest"), cost("test", "dual", "population")
    over = (x - p)[x > p + FAIL_MARGIN]
    put("REST_DUAL_FAIL_N", WORDS[len(over)], "results/test/evaluation.csv: dual twinrest patients with cost > population + 0.05")
    put("REST_DUAL_FAIL_MAX", f2(over.max()), "results/test/evaluation.csv: max excess cost of those patients")
    put("REST_DUAL_JMEAN", f3(smed("test", "dual", "twinrest", "J_mean")), SRC_SUMM.format(co="test") + ": J_mean, dual twinrest")
    put("TW_DUAL_JMEAN", f3(smed("test", "dual", "twin", "J_mean")), SRC_SUMM.format(co="test") + ": J_mean, dual twin")
    rep = pd.read_csv(AN / "replicates.csv")
    sr = "results/analysis/replicates.csv (reliability.py)"
    o = rep[rep.replicate.str.startswith("optimizer")]
    put("OPT_DIFF_MIN", f3(o.median_diff.min()), sr + ": optimizer replicates, median_diff vs population, min")
    put("OPT_DIFF_MAX", f3(o.median_diff.max()), sr + ": same, max")
    c = rep[rep.replicate.str.startswith("calibration")]
    put("CAL_DIFF_MIN", f3(c.median_diff.min()), sr + ": calibration replicates, median_diff vs population, min")
    put("CAL_DIFF_MAX", f3(c.median_diff.max()), sr + ": same, max")
    put("CAL_BETTER_MIN", pct(c.frac_better.min()), sr + ": calibration replicates, frac_better, min")
    put("CAL_BETTER_MAX", pct(c.frac_better.max()), sr + ": same, max")
    put("CAL_P_MIN", pfmt(c.p.min()), sr + ": calibration replicates, participant-level p, min")
    put("CAL_P_MAX", pfmt(c.p.max()), sr + ": same, max")
    chk = [vp(f"test_cal{k}", fam, "checked_ind").p for k in (1, 2) for fam in ("continuous", "dual")]
    put("CAL_CHK_PMAX", p_upper(max(chk)), "results/analysis/test_cal{1,2}_vs_population.csv: checked_ind p, max, rounded up")
    for co, K in (("test", "TEST"), ("test_cal1", "CAL1"), ("test_cal2", "CAL2")):
        put(f"G_MED_{K}", f2(pd.read_csv(RES / co / "twin.csv").g.median()), f"results/{co}/twin.csv: median g")
    d60 = rep[(rep.family == "dual") & rep.replicate.isin(["original", "calibration 1", "calibration 2"])]
    assert len(d60) == 3
    put("CAL60_DIFF_MIN", f3(d60.median_diff.min()), sr + ": dual, original and calibration replicates, median_diff, min")
    put("CAL60_DIFF_MAX", f3(d60.median_diff.max()), sr + ": same, max")


def supplement_values():
    from twin.model import HEALTHY, PARKINSONIAN, BETA_20HZ
    rows_sev = [("vee", r"$\nu_{ee}$", "Intracortical excitation"), ("vei", r"$\nu_{ei}$", "Intracortical inhibition"),
                ("vd1e", r"$\nu_{d_1e}$", "Cortex to D1 striatum"), ("vd2e", r"$\nu_{d_2e}$", "Cortex to D2 striatum"),
                ("vp2d2", r"$\nu_{p_2d_2}$", "D2 striatum to GPe"), ("vp2p2", r"$\nu_{p_2p_2}$", "Intrapallidal (GPe)"),
                ("vsp1", r"$\nu_{tp_1}$", "GPi/SNr to relay nuclei"), ("tp2", r"$\theta_{p_2}$", "GPe threshold"),
                ("tz", r"$\theta_{\zeta}$", "STN threshold"), ("phin", r"$\phi_n$", "Brainstem input")]
    changed = [k for k in HEALTHY if not (HEALTHY[k] == PARKINSONIAN[k] == BETA_20HZ[k])]
    assert sorted(changed) == sorted(k for k, _, _ in rows_sev)
    put("TAB_SEVERITY", "\n".join(f"{sym} & {txt} & {sgn(HEALTHY[k], 2)} & {sgn(PARKINSONIAN[k], 2)} & "
                                  f"{sgn(BETA_20HZ[k], 2)} \\\\" for k, sym, txt in rows_sev),
        "twin/model.py: HEALTHY, PARKINSONIAN, BETA_20HZ")
    # table of the supplement: test cohort outcomes
    order = {"continuous": ["population", "twin", "checked_ind", "rule1", "rule2", "titration_3", "titration_5",
                            "direct_5", "direct_10", "direct_20", "twinrest", "twin_opt1", "twin_opt2"],
             "single": ["population", "twin", "checked_ind", "direct_10", "direct_20", "direct_40"],
             "dual": ["population", "twin", "checked_ind", "direct_10", "direct_20", "direct_40", "direct_60",
                      "twinrest", "twin_opt1", "twin_opt2"]}

    def name(cfg):
        if cfg in CFG_NAME:
            return CFG_NAME[cfg]
        m, b = cfg.rsplit("_", 1)
        return {"titration": f"Titration, {b} trials", "direct": f"Direct, {b} trials"}[m]

    def fixed_outcome(co):
        """Medians, mean cost, comparison with the population policy and share of
        failures of the fixed amplitude, which has its own result files."""
        x = pd.read_csv(RES / co / "fixed_amplitude.csv")
        x = x[x.seed.isin(EVAL_SEEDS)].groupby("pid")[["J", "B", "U"]].mean()
        c = pd.read_csv(AN / "fixed_amplitude.csv").set_index(["cohort", "method", "comparator"]).loc[(co, "fixed", "population")]
        pop = cost(co, "continuous", "population")
        fail = np.mean(x.J.reindex(pop.index).values > pop.values + FAIL_MARGIN)
        return x.median(), x.J.mean(), c, fail

    lines = [f"\\multicolumn{{2}}{{l}}{{No stimulation}} & {f3(smed('test', 'none', 'none'))} & "
             f"{f3(smed('test', 'none', 'none', 'J_mean'))} & {f3(smed('test', 'none', 'none', 'B_median'))} & 0.000 & & & \\\\"]
    for fam in FAMS:
        lines.append("\\midrule")
        for k, cfg in enumerate(order[fam]):
            head = FAM_NAME[fam] if k == 0 else ""
            if cfg == "population":
                tail = " & & & "
            else:
                v = vp("test", fam, cfg)
                tail = f" & {pct(v.frac_better)} & {pct(v.frac_worse)} & {r0(100 * fail_share('test', fam, cfg))}"
            lines.append(f"{head} & {name(cfg)} & {f3(smed('test', fam, cfg))} & {f3(smed('test', fam, cfg, 'J_mean'))} & "
                         f"{f3(smed('test', fam, cfg, 'B_median'))} & {f3(smed('test', fam, cfg, 'U_median'))}{tail} \\\\")
            if fam == "continuous" and cfg == "population":
                m, mean, c, fail = fixed_outcome("test")
                lines.append(f" & Fixed & {f3(m.J)} & {f3(mean)} & {f3(m.B)} & {f3(m.U)} & {pct(c.frac_better)} & "
                             f"{pct(c.frac_worse)} & {r0(100 * fail)} \\\\")
    put("TAB_OUT_TEST", "\n".join(lines), SRC_SUMM.format(co="test") + "; " + SRC_VP.format(co="test") + "; "
        "results/test/fixed_amplitude.csv and results/analysis/fixed_amplitude.csv")
    # table of the supplement: paired comparisons, test cohort
    p = pd.read_csv(AN / "test_paired.csv")
    p = p[np.isclose(p.lam, 0.5) & (p.set == "main")]
    lines = []
    m_ord = ["twin", "checked", "checked_ind"]
    c_ord = ["population", "rule1", "rule2", "titration_3", "titration_5", "direct_5", "direct_10", "direct_20",
             "direct_40", "direct_60", "checked", "checked_ind"]
    s3name = lambda c: "Verified (shared)" if c == "checked" else name(c)
    for fam in FAMS:
        lines.append("\\midrule" if lines else "")
        x = p[p.family == fam]
        x = x.assign(_m=x.method.map(m_ord.index), _c=x.comparator.map(c_ord.index)).sort_values(["_m", "_c"],
                                                                                                  kind="stable")
        for k, (_, r) in enumerate(x.iterrows()):
            head = FAM_NAME[fam] if k == 0 else ""
            lines.append(f"{head} & {s3name(r.method)} & {s3name(r.comparator)} & {sgn(r.median_diff)} & "
                         f"{sgn(r.ci_lo)} to {sgn(r.ci_hi)} & {pct(r.frac_better)} & {pfmt(r.p)} & {pfmt(r.p_holm)} & "
                         f"{sgn(r.r_rb, 2)} \\\\")
    put("TAB_PAIRED_TEST", "\n".join(l for l in lines if l), SRC_PAIRED.format(co="test") + ", set main, lambda 0.5")
    # table of the supplement: other cohorts
    lines = []
    for co in ("synth", "stress", "dev"):
        if lines:
            lines.append("\\midrule")
        first = True
        for fam in FAMS:
            cfgs = ["population", "twin", "checked_ind"]
            if fam == "continuous":
                cfgs += ["rule1", "rule2", "titration_3", "titration_5"]
            if fam == "dual" and co != "dev":
                cfgs += ["direct_10", "direct_20", "direct_40", "direct_60"]
            for k, cfg in enumerate(cfgs):
                hc = COH_NAME[co] if first else ""
                first = False
                hf = FAM_NAME[fam] if k == 0 else ""
                if cfg == "population":
                    tail = " & & & "
                else:
                    v = vp(co, fam, cfg)
                    ph = paired(co, fam, cfg, "population").p_holm if cfg in ("twin", "checked_ind") else np.nan
                    tail = (f" & {pct(v.frac_better)} & {sgn(v.median_diff)} & {sgn(v.ci_lo)} to {sgn(v.ci_hi)} & "
                            f"{pfmt(ph) if np.isfinite(ph) else ''}")
                lines.append(f"{hc} & {hf} & {name(cfg)} & {f3(smed(co, fam, cfg))} & "
                             f"{f3(smed(co, fam, cfg, 'J_mean'))}{tail} \\\\")
                if fam == "continuous" and cfg == "population":
                    m, mean, c, _ = fixed_outcome(co)
                    lines.append(f" & & Fixed & {f3(m.J)} & {f3(mean)} & {pct(c.frac_better)} & {sgn(c.median_diff)} & "
                                 f"{sgn(c.ci_lo)} to {sgn(c.ci_hi)} & \\\\")
    put("TAB_OTHER", "\n".join(lines), "results/analysis/{synth,stress,dev}_summary.csv, _vs_population.csv, _paired.csv, "
        "results/<cohort>/fixed_amplitude.csv, results/analysis/fixed_amplitude.csv")
    # table of the supplement: per-seed replication
    lines = []
    for co in ALL4:
        s = pd.read_csv(AN / f"{co}_seeds.csv")
        s = s[s.comparator == "population"]
        first = True
        for fam in ("continuous", "dual"):
            for k, meth in enumerate(("twin", "checked_ind")):
                g = s[(s.family == fam) & (s.method == meth)].sort_values("seed")
                sdv = f3(smed(co, fam, "twin", "J_sd_seed_median")) if meth == "twin" else ""
                lines.append(f"{COH_NAME[co] if first else ''} & {FAM_NAME[fam] if k == 0 else ''} & {CFG_NAME[meth]} & "
                             + " & ".join(pct(x) for x in g.frac_better) + " & "
                             + " & ".join(sgn(x) for x in g.median_diff) + f" & {sdv} \\\\")
                first = False
        lines.append("\\midrule")
    put("TAB_SEEDS", "\n".join(lines[:-1]), "results/analysis/<cohort>_seeds.csv; <cohort>_summary.csv J_sd_seed_median")
    # table of the supplement: shared versus independent verification noise
    lines = []
    for co in ALL4:
        first = True
        for fam in FAMS:
            cells = []
            for meth in ("checked_ind", "checked"):
                x, pp = cost(co, fam, meth), cost(co, fam, "population")
                r = paired(co, fam, meth, "population")
                cells += [pct(kept(co, fam, meth)), pct(np.mean(x < pp)), pct(np.mean(x > pp)), pfmt(r.p_holm)]
            lines.append(f"{COH_NAME[co] if first else ''} & {FAM_NAME[fam]} & " + " & ".join(cells) + " \\\\")
            first = False
    put("TAB_SHARED", "\n".join(lines), "results/<cohort>/check_trials.csv (kept); evaluation.csv (seed means); "
        "<cohort>_paired.csv p_holm")
    # table of the supplement: energy weight
    lines = []
    for lam in (0.25, 0.5, 1.0):
        for fam in ("continuous", "dual"):
            cfgs = ["population", "twin", "checked_ind"]
            if fam == "continuous":
                cfgs += ["rule1", "titration_5", "direct_20"]
            for k, cfg in enumerate(cfgs):
                lab = cfg if np.isclose(lam, 0.5) else f"{cfg}@{lam:g}"
                popl = "population" if np.isclose(lam, 0.5) else f"population@{lam:g}"
                jm = f3(smed("test", fam, lab))
                if cfg == "population":
                    tail = " & & & "
                else:
                    x = cost("test", fam, lab)
                    pp = cost("test", fam, popl)
                    groups = pd.read_csv(RES / "test" / "patients.csv").source.map(participant).values
                    r = clustered_compare(x.values, pp.values, groups)
                    ph = paired("test", fam, lab, popl, lam=lam).p_holm if cfg in ("twin", "checked_ind") else np.nan
                    tail = (f" & {pct(r['frac_better'])} & {sgn(r['median_diff'])} & {sgn(r['ci_lo'])} to "
                            f"{sgn(r['ci_hi'])} & {pfmt(ph) if np.isfinite(ph) else ''}")
                lines.append(f"{f'{lam:g}' if (fam == 'continuous' and k == 0) else ''} & "
                             f"{FAM_NAME[fam] if k == 0 else ''} & {name(cfg)} & {jm}{tail} \\\\")
        lines.append("\\midrule")
    put("TAB_LAMBDA", "\n".join(lines[:-1]), "results/test/evaluation.csv (lam column); test_summary.csv; test_paired.csv")
    # calibration length and progression
    for co, K in (("test_rest30", "30"), ("test", "60"), ("test_rest120", "120")):
        put(f"CL_TW_{K}", f3(smed(co, "dual", "twin")), SRC_SUMM.format(co=co) + ": dual twin")
    put("CL_POP", f3(smed("test", "dual", "population")), SRC_SUMM.format(co="test") + ": dual population")
    for co, K in (("test_rest30", "30"), ("test_rest120", "120")):
        v = vp(co, "dual", "twin")
        put(f"CL{K}_BETTER", pct(v.frac_better), SRC_VP.format(co=co) + ": dual twin frac_better")
        put(f"CL{K}_DIFF", sgn(v.median_diff), SRC_VP.format(co=co) + ": dual twin median_diff")
        put(f"CL{K}_CHK_BETTER", pct(vp(co, "dual", "checked_ind").frac_better), SRC_VP.format(co=co) + ": dual checked_ind frac_better")
    v = vp("test_rest120", "dual", "twin")
    put("CL120_CILO", sgn(v.ci_lo), SRC_VP.format(co="test_rest120") + ": ci_lo")
    put("CL120_CIHI", sgn(v.ci_hi), SRC_VP.format(co="test_rest120") + ": ci_hi")
    put("CL120_P", pfmt(v.p), SRC_VP.format(co="test_rest120") + ": participant-level p")
    assert max(vp(co, "dual", "checked_ind").frac_worse for co in ("test_rest30", "test_rest120")) == 0
    for co, K in (("dev", "D"), ("test", "T")):
        de = pd.read_csv(RES / co / "drift_evaluation.csv").groupby(["config", "pid"]).J.mean().unstack(0)
        groups = pd.read_csv(RES / co / "patients.csv").set_index("pid").source.map(participant).reindex(de.index).values
        sd = f"results/{co}/drift_evaluation.csv (seed means)"
        for cfg, C in (("none", "NONE"), ("stale", "STALE"), ("updated", "UPD"), ("population", "POP")):
            put(f"DR_{K}_{C}", f3(de[cfg].median()), sd + f": median {cfg}")
        assert np.isclose(de.stale.median(), de.stale_recalibrated.median(), atol=5e-4)
        comps = [("UPD_VS_STALE", "updated", "stale"), ("UPD_VS_POP", "updated", "population"),
                 ("STALE_VS_POP", "stale", "population")]
        res = [clustered_compare(de[a].values, de[b].values, groups) for _, a, b in comps]
        adj = holm(np.array([r["p"] for r in res]))
        for (C, _, _), r, pa in zip(comps, res, adj):
            if C == "STALE_VS_POP":
                continue
            put(f"DR_{K}_{C}", pct(r["frac_better"]), sd + f": {C} frac_better")
            put(f"DR_{K}_{C}_P", pfmt(pa), sd + f": {C} Holm-adjusted participant-level p (3 comparisons)")
            if C == "UPD_VS_POP":
                put(f"DR_{K}_{C}_DIFF", sgn(r["median_diff"]), sd + f": {C} median_diff")
    sr = pd.read_csv(RES / "model" / "single_ramp.csv")
    ratio = sr.B_single / sr.B_none
    fast, slow = sr.ramp == sr.ramp.max(), sr.ramp <= 3.0
    assert (ratio[fast] > 1).all()
    ss = "results/model/single_ramp.csv (fig_single_ramp.py)"
    put("RAMP_R40_MIN", f2(ratio[fast].min()), ss + ": B ratio at 40 mV/s, min")
    put("RAMP_R40_MAX", f2(ratio[fast].max()), ss + ": B ratio at 40 mV/s, max")
    put("RAMP_PEAK40", f1(sr.peak_envelope[fast].max()), ss + ": peak envelope at 40 mV/s, max")
    put("RAMP_R3_MAX", upper(ratio[slow].max(), 2), ss + ": B ratio at <= 3 mV/s, max, rounded up")


def mean_values():
    """Cohort means of the cost terms, which add up to the mean cost."""
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        s = SRC_SUMM.format(co=co)
        for fam, F in (("continuous", "CONT"), ("single", "SING"), ("dual", "DUAL")):
            for cfg, K in (("population", "POP"), ("twin", "TW"), ("checked_ind", "CHK")):
                put(f"MJ_{C}_{F}_{K}", f3(smed(co, fam, cfg, "J_mean")), s + f": J_mean, {fam} {cfg}")
        for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
            pop, tw = ({k: cost(co, fam, cfg, k) for k in ("B", "U")} for cfg in ("population", "twin"))
            for k in ("B", "U"):
                rel = 100 * (tw[k].mean() / pop[k].mean() - 1)
                se = f"results/{co}/evaluation.csv: {fam}, cohort mean of {k}"
                put(f"M{k}_{C}_{F}_POP", f3(pop[k].mean()), se + ", population")
                put(f"M{k}_{C}_{F}_TW", f3(tw[k].mean()), se + ", model-tuned")
                put(f"M{k}_{C}_{F}_PCT", r0(abs(rel)), se + ", |relative difference| model-tuned vs population (%)")
                put(f"M{k}_{C}_{F}_SIGN", "less" if rel < 0 else "more", se + ", direction")
            put(f"LESS_U_{C}_{F}", pct(np.mean(tw["U"] < pop["U"])),
                f"results/{co}/evaluation.csv: {fam}, share of patients with less energy under the model-tuned policy")
    d = pd.read_csv(AN / "mean_cost.csv").set_index(["cohort", "family", "method"])
    sm = "results/analysis/mean_cost.csv (mean_cost.py)"
    lines, held = [], []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for k, (fam, F) in enumerate((("continuous", "CONT"), ("single", "SING"), ("dual", "DUAL"))):
            row = [COH_NAME[co] if k == 0 else "", FAM_NAME[fam], f3(d.loc[(co, fam, "twin")].mean_population)]
            for cfg, K in (("twin", "TW"), ("checked_ind", "CHK")):
                r, sr = d.loc[(co, fam, cfg)], sm + f": {co}, {fam}, {cfg}"
                put(f"MD_{C}_{F}_{K}", sgn(r.mean_diff), sr + ", mean_diff")
                put(f"MD_{C}_{F}_{K}_LO", sgn(r.ci_lo), sr + ", ci_lo")
                put(f"MD_{C}_{F}_{K}_HI", sgn(r.ci_hi), sr + ", ci_hi")
                row += [f3(r.mean_config), f"{sgn(r.mean_diff)} ({sgn(r.ci_lo)}, {sgn(r.ci_hi)})", sgn(r.percent, 0),
                        sgn(r.mean_diff_without_largest)]
                if C != "D" and F != "SING":
                    held.append((cfg, r))
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\midrule")
    put("TAB_MEAN", "\n".join(lines[:-1]), sm)
    assert all(r.ci_lo > 0 for _, r in held), "a mean difference of the continuous or dual family does not exclude zero"
    assert all(r.mean_diff_without_largest > 0 for _, r in held), "a mean difference changes its sign without five patients"
    put("MD_SHRINK_MAX", r0(100 * max(1 - r.mean_diff_without_largest / r.mean_diff for _, r in held)),
        sm + ": 1 - mean_diff_without_largest / mean_diff, percent, continuous and dual, test, synth and stress, max")
    for cfg, K in (("twin", "TW"), ("checked_ind", "CHK")):
        x = [r.percent for c, r in held if c == cfg]
        put(f"MDP_{K}_MIN", r0(min(x)), sm + f": {cfg}, percent, continuous and dual, test, synth and stress, min")
        put(f"MDP_{K}_MAX", r0(max(x)), sm + f": {cfg}, percent, max")
    d = pd.read_csv(AN / "mean_cost_rule.csv").set_index(["cohort", "family"])
    sm = "results/analysis/mean_cost_rule.csv (mean_cost.py)"
    held = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
            r = d.loc[(co, fam)]
            put(f"MR_{C}_{F}", sgn(r.mean_diff), sm + f": {co}, {fam}, mean_diff")
            assert (r.mean_diff > 0) == (co in ("test", "synth")), (co, fam, r.mean_diff)
            held.append(r)
    assert all(r.ci_lo < 0 < r.ci_hi for r in held), "a mean difference between the rule and the model-tuned policy excludes zero"
    put("MR_MIN", sgn(min(r.mean_diff for r in held)), sm + ": mean_diff, continuous and dual, four cohorts, min")
    put("MR_MAX", sgn(max(r.mean_diff for r in held)), sm + ": mean_diff, continuous and dual, four cohorts, max")


CONTROL = (("fixed", "population", "POP"), ("twin", "fixed", "TW"), ("rule2", "fixed", "R2"),
           ("fixed_checked", "population", "CHK"), ("checked_ind", "fixed_checked", "VV"))
CONTROL_NAME = {"fixed": "Fixed", "population": "Population", "twin": "Model-tuned", "rule2": "Feature rule",
                "fixed_checked": "Fixed, verified", "checked_ind": "Verified"}


def control_values():
    """One lower amplitude for every patient."""
    grid = pd.read_csv(RES / "dev" / "fixed_amplitude_grid.csv")
    pol = json.loads((RES / "dev" / "policy_fixed_continuous.json").read_text())
    sg = "results/dev/fixed_amplitude_grid.csv (fixed_amplitude.py tune)"
    cost_grid = grid.groupby("amplitude").J.agg(["median", "mean"])
    a = pol["params"]["a"]
    assert a == cost_grid["median"].idxmin() and pol["amplitude_lowest_mean"] == cost_grid["mean"].idxmin()
    step = np.diff(cost_grid.index.values)
    assert np.allclose(step, step[0])
    put("FX_A", f"{a:g}", "results/dev/policy_fixed_continuous.json: amplitude with the lowest cohort median of J")
    put("FX_A_MEAN", f"{pol['amplitude_lowest_mean']:g}", "results/dev/policy_fixed_continuous.json: amplitude with the lowest cohort mean of J")
    put("FX_GRID", f"{cost_grid.index.min():g} to {cost_grid.index.max():g}", sg + ": range of the amplitudes")
    put("FX_GRID_STEP", f"{step[0]:g}", sg + ": step of the amplitudes")
    pop = float(np.ravel(json.loads((RES / "dev" / "policy_population_continuous.json").read_text())["params"]["a"])[0])
    put("POP_A", f1(pop), "results/dev/policy_population_continuous.json: amplitude")
    fx = pd.read_csv(AN / "fixed_amplitude.csv").set_index(["cohort", "method", "comparator"])
    s = "results/analysis/fixed_amplitude.csv (fixed_amplitude.py analyze)"
    lines = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for k, (m, c, K) in enumerate(CONTROL):
            r, sr = fx.loc[(co, m, c)], s + f": {co}, {m} vs {c}"
            put(f"FX_{C}_{K}_BETTER", pct(r.frac_better), sr + ", frac_better")
            put(f"FX_{C}_{K}_WORSE", pct(r.frac_worse), sr + ", frac_worse")
            put(f"FX_{C}_{K}_DIFF", sgn(r.median_diff), sr + ", median_diff")
            put(f"FX_{C}_{K}_CILO", sgn(r.ci_lo), sr + ", ci_lo")
            put(f"FX_{C}_{K}_CIHI", sgn(r.ci_hi), sr + ", ci_hi")
            put(f"FX_{C}_{K}_MEAN", sgn(r.mean_diff), sr + ", mean_diff")
            put(f"FX_{C}_{K}_TRIM", sgn(r.mean_diff_without_largest), sr + ", mean_diff_without_largest")
            put(f"FX_{C}_{K}_PH", pfmt(r.p_holm), sr + ", p_holm")
            lines.append(f"{COH_NAME[co] if k == 0 else ''} & {CONTROL_NAME[m]} & {CONTROL_NAME[c]} & {pct(r.frac_better)} & "
                         f"{pct(r.frac_worse)} & {sgn(r.median_diff)} ({sgn(r.ci_lo)}, {sgn(r.ci_hi)}) & "
                         f"{sgn(r.mean_diff)} ({sgn(r.mean_lo)}, {sgn(r.mean_hi)}) & {sgn(r.mean_diff_without_largest)} & "
                         f"{pfmt(r.p_holm)} & {sgn(r.r_rb, 2)} \\\\")
        lines.append("\\midrule")
    put("TAB_FIXED", "\n".join(lines[:-1]), s)
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        x = pd.read_csv(RES / co / "fixed_amplitude.csv")
        fixed = x[x.seed.isin(EVAL_SEEDS)].groupby("pid").J.mean().median()
        tuned = smed(co, "continuous", "twin")
        assert fixed < tuned, co
        put(f"FX_{C}_MED_FIX", f3(fixed), f"results/{co}/fixed_amplitude.csv: cohort median of the four-cycle mean of J")
        put(f"FX_{C}_MED_TW", f3(tuned), SRC_SUMM.format(co=co) + ": continuous twin, J_median")
    top = [fx.loc[(co, "twin", "fixed")].largest_in_top_quarter for co in ("test", "synth", "stress", "dev")]
    put("FX_TW_TOPQ", str(int(sum(top))), s + ": twin vs fixed, sum of largest_in_top_quarter over the four cohorts")
    put("FX_TW_TOPN", str(5 * len(top)), "five patients in each of the four cohorts")
    q = pd.read_csv(AN / "fixed_amplitude_severity.csv")
    s = "results/analysis/fixed_amplitude_severity.csv (fixed_amplitude.py analyze)"
    lines = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        x = q[q.cohort == co].sort_values("quarter")
        for k, r in enumerate(x.itertuples()):
            means = [f3(getattr(r, f"J_mean_{m}")) for m in ("population", "fixed", "twin", "rule2")]
            lines.append(f"{COH_NAME[co] if k == 0 else ''} & {r.quarter} & {r.n} & {sgn(r.s_off_min, 2)} to "
                         f"{sgn(r.s_off_max, 2)} & " + " & ".join(means)
                         + f" & {f1(r.amplitude_median_twin)} & {f1(r.amplitude_median_rule2)} & {r.n_above} \\\\")
            put(f"FQ_{C}_Q{r.quarter}_ABOVE", str(r.n_above), s + f": {co}, quarter {r.quarter}, n_above")
            put(f"FQ_{C}_Q{r.quarter}_N", str(r.n), s + f": {co}, quarter {r.quarter}, n")
            for m, K in (("population", "POP"), ("fixed", "FIX"), ("twin", "TW"), ("rule2", "R2")):
                put(f"FQ_{C}_Q{r.quarter}_{K}", f3(getattr(r, f"J_mean_{m}")), s + f": {co}, quarter {r.quarter}, J_mean_{m}")
            put(f"FQ_{C}_Q{r.quarter}_A", f1(r.amplitude_median_twin), s + f": {co}, quarter {r.quarter}, amplitude_median_twin")
            put(f"FQ_{C}_Q{r.quarter}_R2A", f1(r.amplitude_median_rule2), s + f": {co}, quarter {r.quarter}, amplitude_median_rule2")
        lines.append("\\midrule")
    put("TAB_FIXED_SEV", "\n".join(lines[:-1]), s)
    x = q[q.cohort == "synth"].set_index("quarter")
    for k in (2, 3):
        assert x.J_mean_fixed[k] < x.J_mean_twin[k] < x.J_mean_population[k], k
    x = q[q.quarter == 4].set_index("cohort")
    lower_rule = [co for co in ("test", "synth", "stress", "dev") if x.J_mean_rule2[co] < x.J_mean_twin[co]]
    assert lower_rule == ["synth", "stress", "dev"], lower_rule


AMP_NAME = {"population": "Population", "fixed": "Fixed", "twin": "Model-tuned", "checked_ind": "Verified",
            "rule2": "Calibration-feature rule", "titration_3": "Titration, 3 trials", "titration_5": "Titration, 5 trials"}


def amplitude_values():
    """Distance of the chosen amplitudes from those of direct optimization."""
    d = pd.read_csv(AN / "amplitude_accuracy.csv")
    x = pd.read_csv(AN / "amplitude_accuracy_patients.csv")
    s = "results/analysis/amplitude_accuracy.csv (amplitude_accuracy.py)"
    sp = "results/analysis/amplitude_accuracy_patients.csv"
    lines = []
    for (co, fam), g in d.groupby(["cohort", "family"], sort=False):
        C = {"test": "T", "synth": "S", "stress": "R"}[co] + "_" + {"continuous": "CONT", "dual": "DUAL"}[fam]
        for k, r in enumerate(g.itertuples()):
            K = {"population": "POP", "fixed": "FIX", "twin": "TW", "checked_ind": "CHK", "rule2": "R2",
                 "titration_3": "T3", "titration_5": "T5"}[r.config]
            sr = s + f": {co}, {fam}, {r.config}"
            put(f"AM_{C}_{K}_ERR", f2(r.error_median), sr + ", error_median")
            cells = ["", "", ""]
            if np.isfinite(r.rho):
                put(f"AM_{C}_{K}_RHO", f2(r.rho), sr + ", rho")
            if np.isfinite(r.p_holm):
                put(f"AM_{C}_{K}_CLOSER", pct(r.model_closer), sr + ", model_closer")
                put(f"AM_{C}_{K}_DIFF", sgn(r.error_diff_median, 2), sr + ", error_diff_median")
                put(f"AM_{C}_{K}_PH", pfmt(r.p_holm), sr + ", p_holm")
                cells = [pct(r.model_closer), f"{sgn(r.error_diff_median, 2)} ({sgn(r.ci_lo, 2)}, {sgn(r.ci_hi, 2)})",
                         pfmt(r.p_holm)]
            lead = [COH_NAME[co], {"continuous": "Continuous", "dual": "Dual threshold"}[fam]] if k == 0 else ["", ""]
            lines.append(" & ".join(lead + [AMP_NAME[r.config], f2(r.amplitude_median), f2(r.error_median),
                                            sgn(r.signed_mean, 2), sgn(r.rho, 2) if np.isfinite(r.rho) else ""] + cells)
                         + " \\\\")
        lines.append("\\midrule")
    put("TAB_AMP", "\n".join(lines[:-1]), s)
    t = x[(x.cohort == "test") & (x.family == "continuous")]
    put("AM_SOFF_TW", f2(spearmanr(t.s_off, t.twin)[0]), sp + ": Spearman s_off vs model-tuned amplitude, test, continuous")
    put("AM_SOFF_REF", f2(spearmanr(t.s_off, t.reference)[0]), sp + ": Spearman s_off vs amplitude of direct optimization")
    put("AM_ABOVE_TW", str(int((t.twin > t.population).sum())), sp + ": test, continuous, model-tuned amplitude above the population amplitude")
    put("AM_ABOVE_REF", str(int((t.reference > t.population).sum())), sp + ": same for direct optimization")
    put("AM_MED_REF", f1(t.reference.median()), sp + ": median amplitude of direct optimization")


def family_values():
    """Threshold policies against constant amplitudes."""
    d = pd.read_csv(AN / "family_comparison.csv")
    s = "results/analysis/family_comparison.csv (family_comparison.py)"
    assert not ((d.p_holm < 0.05) & (d.median_diff > 0)).any(), "a threshold policy is significantly better than a constant amplitude"
    order = {k: i for i, k in enumerate(("test", "synth", "stress", "dev", "single", "dual"))}
    d = d.assign(_c=d.cohort.map(order), _f=d.family.map(order)).sort_values(["_c", "_f"], kind="stable")
    name = lambda m, n: f"Direct, {n} trials" if m == "direct" else CONTROL_NAME[m]
    lines = []
    for co, block in d.groupby("_c", sort=True):
        for k, (_, r) in enumerate(block.iterrows()):
            first = k == 0 or block.family.iloc[k - 1] != r.family
            lines.append(f"{COH_NAME[r.cohort] if k == 0 else ''} & {FAM_NAME[r.family] if first else ''} & {name(r.method, r.trials)} & "
                         f"{name(r.comparator, r.trials_comparator)} & {pct(r.frac_better)} & {pct(r.frac_worse)} & "
                         f"{sgn(r.median_diff)} ({sgn(r.ci_lo)}, {sgn(r.ci_hi)}) & {sgn(r.mean_diff)} ({sgn(r.mean_lo)}, {sgn(r.mean_hi)}) & "
                         f"{pfmt(r.p_holm)} \\\\")
        lines.append("\\midrule")
    put("TAB_FAMILY", "\n".join(lines[:-1]), s)
    pick = lambda fam, m, c: d[(d.family == fam) & (d.method == m) & (d.comparator == c)]
    same = d[(d.family == "dual") & (d.method == d.comparator)]
    put("FC_DUAL_MED_MIN", sgn(same.median_diff.min()), s + ": dual threshold, median_diff, same way of obtaining both policies, min")
    put("FC_DUAL_MED_MAX", sgn(same.median_diff.max()), s + ": same, max")
    assert (same.mean_lo < 0).all() and (same.mean_hi > 0).all()
    x = pick("single", "population", "population")
    assert len(x) == 4 and (x.p_holm > 0.05).all() and (x.mean_diff < 0).all() and (x.median_diff > 0).all()
    assert (x.set_index("cohort").ci_lo > 0).to_dict() == {"test": False, "synth": True, "stress": True, "dev": True}
    sx = s + ": single threshold against the continuous population policy"
    put("FC_SPOP_BETTER_MIN", pct(x.frac_better.min()), sx + ", frac_better, min over cohorts")
    put("FC_SPOP_BETTER_MAX", pct(x.frac_better.max()), sx + ", frac_better, max over cohorts")
    put("FC_SPOP_MED_MIN", sgn(x.median_diff.min()), sx + ", median_diff, min over cohorts")
    put("FC_SPOP_MED_MAX", sgn(x.median_diff.max()), sx + ", median_diff, max over cohorts")
    put("FC_SPOP_MEAN_MIN", sgn(x.mean_diff.min()), sx + ", mean_diff, min over cohorts")
    put("FC_SPOP_MEAN_MAX", sgn(x.mean_diff.max()), sx + ", mean_diff, max over cohorts")
    put("FC_SPOP_P_LOW", lower(x.p_holm.min(), 3), sx + ", p_holm, min over cohorts, rounded down")
    x = pick("single", "population", "fixed")
    assert len(x) == 4 and (x.p_holm < 0.05).all() and (x.ci_hi < 0).all()
    sx = s + ": fixed amplitude against the single-threshold population policy"
    put("FC_SFIX_BETTER_MIN", pct(x.frac_worse.min()), sx + ", share of patients with a lower cost under the fixed amplitude, min over cohorts")
    put("FC_SFIX_BETTER_MAX", pct(x.frac_worse.max()), sx + ", same, max over cohorts")
    put("FC_SFIX_PMAX", p_upper(x.p_holm.max()), sx + ", p_holm, max over cohorts, rounded up")
    x = pick("single", "twin", "twin")
    assert len(x) == 4 and (x.p_holm < 0.05).all() and (x.ci_hi < 0).all() and (x.mean_hi < 0).all()
    sx = s + ": model-tuned constant amplitude against the model-tuned single-threshold policy"
    put("FC_STW_BETTER_MIN", pct(x.frac_worse.min()), sx + ", share of patients with a lower cost under the constant amplitude, min over cohorts")
    put("FC_STW_BETTER_MAX", pct(x.frac_worse.max()), sx + ", same, max over cohorts")
    put("FC_STW_PMAX", p_upper(x.p_holm.max()), sx + ", p_holm, max over cohorts, rounded up")
    a = float(np.ravel(json.loads((RES / "dev" / "policy_population_single.json").read_text())["params"]["a"])[0])
    put("FC_SPOP_A", f1(a), "results/dev/policy_population_single.json: largest amplitude")


def no_stimulation_values():
    """Failures of the single-threshold family and costs relative to no stimulation."""
    s = "results/<cohort>/evaluation.csv (seed means): single threshold, model-tuned - population, "
    shares = []
    for co, K in (("test", "TEST"), ("synth", "SYNTH"), ("stress", "STRESS"), ("dev", "DEV")):
        x = cost(co, "single", "twin") - cost(co, "single", "population")
        shares.append(float(np.mean(x > FAIL_MARGIN)))
        put(f"FAILS_{K}", pct(shares[-1]), s + f"share of patients above 0.05, {co}")
        put(f"EXCS_{K}", f2(x.max()), s + f"max, {co}")
    put("FAILS_MIN", pct(min(shares)), s + "share of patients above 0.05, min over cohorts")
    put("FAILS_MAX", pct(max(shares)), s + "same, max over cohorts")

    d = pd.read_csv(AN / "no_stimulation.csv")
    c = pd.read_csv(AN / "no_stimulation_cases.csv")
    s = "results/analysis/no_stimulation.csv (no_stimulation.py)"
    sc = "results/analysis/no_stimulation_cases.csv (no_stimulation.py)"
    name = lambda r: CFG_NAME.get(r.method) or {"fixed": "Fixed", "rule2_refined": "Refined rule", "titration": f"Titration, {r.trials} trials",
                                                "direct": f"Direct, {r.trials} trials"}[r.method]
    lines, last = [], None
    for r in d[d.cohort == "test"].itertuples():
        cells = []
        for co in ("test", "synth", "stress", "dev"):
            x = d[(d.cohort == co) & (d.family == r.family) & (d.method == r.method) & (d.trials == r.trials)]
            cells += [str(x.n_worse.iloc[0]), sgn(x.largest.iloc[0], 2)] if len(x) else ["", ""]
        if last not in (None, r.family):
            lines.append("\\midrule")
        lines.append(f"{FAM_NAME[r.family] if r.family != last else ''} & {name(r)} & " + " & ".join(cells) + " \\\\")
        last = r.family
    put("TAB_NONE", "\n".join(lines), s)

    n = d.set_index(["cohort", "family", "method", "trials"]).n_worse
    x = d[d.cohort.isin(("test", "dev")) & (d.n_worse > 0)]
    assert set(zip(x.cohort, x.family, x.method)) == {("test", "continuous", "rule1"), ("dev", "continuous", "rule1"),
                                                      ("test", "dual", "twinrest")}
    put("NS_REST_TEST", str(n[("test", "dual", "twinrest", 0)]), s + ": dual threshold, rest-only model, n_worse, test")
    for co, K in (("test", "TEST"), ("dev", "DEV")):
        put(f"NS_R1_{K}", str(n[(co, "continuous", "rule1", 0)]), s + f": probe-ratio rule, n_worse, {co}")
    for co, K in (("synth", "S"), ("stress", "R")):
        for m, M in (("population", "POP"), ("fixed", "FIX"), ("twin", "TW")):
            put(f"NS_{K}_{M}", str(n[(co, "continuous", m, 0)]), s + f": continuous, {m}, n_worse, {co}")

    raised = c.B - c.B_off > FAIL_MARGIN
    energy = c[~raised]
    put("NS_EN_MAX", upper(energy[energy.method != "rule1"].excess.max(), 2),
        sc + ": largest excess where the burden did not rise by more than 0.05, without the probe-ratio rule, rounded up")
    put("NS_EN_R1", upper(energy[energy.method == "rule1"].excess.max(), 2), sc + ": same for the probe-ratio rule")
    severe, others = c[raised & (c.s_off > 1)], c[raised & (c.s_off <= 1)]
    assert set(others.family) == {"single", "dual"} and (others.rate > ADAPT).all()
    for pid in severe.pid.unique():
        co = "synth" if pid.startswith("synth") else "stress"
        x = pd.read_csv(RES / co / "evaluation.csv")
        x = x[(x.pid == pid) & (x.family == "continuous") & np.isclose(x.lam, 0.5) & (x.U > 1 - 1e-9)]
        assert x.groupby(["method", "budget"]).B.mean().max() < severe[severe.pid == pid].B_off.iloc[0], pid
    put("NS_SEV_N", WORDS[severe.pid.nunique()], sc + ": patients with s_off > 1 and a burden raised by more than 0.05")
    k = others.pid.nunique()
    put("NS_LESS_N", WORDS.get(k, str(k)), sc + ": same with s_off <= 1")
    put("NS_LESS_SOFF", upper(others.s_off.max(), 1), sc + ": largest s_off of these, rounded up")
    put("NS_LESS_MAX", f2(others.excess.max()), sc + ": largest excess of these")
    put("NS_LESS_RATE_MIN", f1(others.rate.min()), sc + ": their mean rate of change of the amplitude (mV/s), min")
    put("NS_LESS_RATE_MAX", f1(others.rate.max()), sc + ": same, max")

    fixed = pd.read_csv(RES / "synth" / "fixed_amplitude.csv")
    pid = d[(d.cohort == "synth") & (d.family == "continuous") & (d.method == "fixed")].pid_largest.iloc[0]
    top = c[(c.pid == pid) & (c.family == "continuous")].set_index("method")
    assert np.isclose(fixed[fixed.seed.isin(EVAL_SEEDS) & (fixed.pid == pid)].B.mean(), top.B["fixed"])
    x = pd.read_csv(RES / "synth" / "evaluation.csv")
    x = x[(x.pid == pid) & (x.family == "continuous") & (x.method == "titration") & (x.budget == 5) & np.isclose(x.lam, 0.5)]
    assert (x.U > 1 - 1e-9).all()
    for key, v in (("OFF", top.B_off["fixed"]), ("FIX", top.B["fixed"]), ("POP", top.B["population"]), ("MAX", x.B.mean())):
        put(f"NS_EX_{key}", f1(v), sc + f": beta burden of {pid}, no stimulation, 5.5, 6.9 and 10 mV ({key})")

    v = c[(c.method == "checked_ind") & c.cohort.isin(HELD)]
    assert v.pid.nunique() == 1 and set(v.family) == {"continuous", "single", "dual"} and v.cohort.iloc[0] == "stress"
    x = c[c.pid == v.pid.iloc[0]].set_index(["family", "method"])
    assert all((fam, m) in x.index for fam in ("continuous", "single", "dual") for m in ("population", "twin"))
    e = pd.read_csv(RES / "stress" / "evaluation.csv")
    e = e[(e.pid == v.pid.iloc[0]) & (e.family == "continuous") & np.isclose(e.lam, 0.5)].groupby(["method", "budget"])[["J", "U"]].mean()
    assert np.isclose(e.J[("rule2", 0)], e.J[("titration", 5)]) and e.U[("rule2", 0)] > 1 - 1e-9
    for key, value in (("OFF", x.J_off.iloc[0]), ("POP", x.J[("continuous", "population")]), ("TW", x.J[("continuous", "twin")]),
                       ("RULE", e.J[("rule2", 0)])):
        put(f"NS_P_{key}", f1(value), sc + f": cost of {v.pid.iloc[0]}, no stimulation, population, model-tuned and rule ({key})")


REFINED = (("refined", "population", "POP"), ("refined", "rule2", "R2"), ("refined", "fixed", "FIX"), ("twin", "refined", "TW"),
           ("twin_dual", "refined", "TWD"), ("refined_checked", "population", "CHK"), ("checked_ind", "refined_checked", "VV"),
           ("checked_ind_dual", "refined_checked", "VVD"))
REFINED_NAME = {"refined": "Refined rule", "rule2": "Feature rule", "fixed": "Fixed", "population": "Population",
                "twin": "Model-tuned", "twin_dual": "Model-tuned, dual", "refined_checked": "Refined, verified",
                "checked_ind": "Verified", "checked_ind_dual": "Verified, dual"}


def refined_values():
    """Calibration-feature rule with refined coefficients."""
    first = json.loads((RES / "dev" / "rule_rule2.json").read_text())
    ref = json.loads((RES / "dev" / "rule_rule2_refined.json").read_text())
    assert first["standardization"] == ref["standardization"]
    sf, sr = "results/dev/rule_rule2.json (probe_rule.py)", "results/dev/rule_rule2_refined.json (refined_rule.py tune)"
    for k in ("a0", "a1", "a2", "a3"):
        put(f"R2_{k.upper()}", f2(first["params"][k]), sf + f": params, {k}")
        put(f"RR_{k.upper()}", f2(ref["params"][k]), sr + f": params, {k}")
    put("RR_DEVJ", f3(ref["mean_cost"]), sr + ": mean_cost, interpolated mean cost of the development cohort")
    put("R2_DEVJ", f3(ref["mean_cost_first"]), sr + ": mean_cost_first, same for the first version of the rule")
    best = [i + 1 for i in np.argsort(first["history"])[:3]]
    put("R2_N_EVAL", str(len(first["history"])), sf + ": length of history")
    put("R2_BEST", join(str(i) for i in sorted(best)), sf + ": evaluations with the three lowest costs")

    d = pd.read_csv(AN / "refined_rule.csv").set_index(["cohort", "method", "comparator"])
    s = "results/analysis/refined_rule.csv (refined_rule.py analyze)"
    lines = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for k, (m, c, K) in enumerate(REFINED):
            r, src = d.loc[(co, m, c)], s + f": {co}, {m} vs {c}"
            for key, value, col in (("BETTER", pct(r.frac_better), "frac_better"), ("WORSE", pct(r.frac_worse), "frac_worse"),
                                    ("DIFF", sgn(r.median_diff), "median_diff"), ("CILO", sgn(r.ci_lo), "ci_lo"),
                                    ("CIHI", sgn(r.ci_hi), "ci_hi"), ("MEAN", sgn(r.mean_diff), "mean_diff"),
                                    ("MEANLO", sgn(r.mean_lo), "mean_lo"), ("MEANHI", sgn(r.mean_hi), "mean_hi"),
                                    ("TRIM", sgn(r.mean_diff_without_largest), "mean_diff_without_largest"),
                                    ("PH", pfmt(r.p_holm), "p_holm")):
                put(f"RR_{C}_{K}_{key}", value, src + ", " + col)
            lines.append(f"{COH_NAME[co] if k == 0 else ''} & {REFINED_NAME[m]} & {REFINED_NAME[c]} & {pct(r.frac_better)} & "
                         f"{pct(r.frac_worse)} & {sgn(r.median_diff)} ({sgn(r.ci_lo)}, {sgn(r.ci_hi)}) & "
                         f"{sgn(r.mean_diff)} ({sgn(r.mean_lo)}, {sgn(r.mean_hi)}) & {sgn(r.mean_diff_without_largest)} & "
                         f"{pfmt(r.p_holm)} & {sgn(r.r_rb, 2)} \\\\")
        lines.append("\\midrule")
    put("TAB_REFINED", "\n".join(lines[:-1]), s)
    x = pd.read_csv(AN / "refined_rule_summary.csv").set_index(["cohort", "config"])
    s = "results/analysis/refined_rule_summary.csv (refined_rule.py analyze)"
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for cfg, K in (("refined", "RR"), ("rule2", "R2"), ("refined_checked", "RV")):
            r, src = x.loc[(co, cfg)], s + f": {co}, {cfg}"
            for key, value, col in (("JMED", f3(r.J_median), "J_median"), ("JMEAN", f3(r.J_mean), "J_mean"),
                                    ("A", f1(r.amplitude_median), "amplitude_median"), ("FAIL", pct(r.frac_failed), "frac_failed"),
                                    ("EXC", f2(r.excess_max), "excess_max"), ("N0", str(int(r.n_zero)), "n_zero"),
                                    ("N10", str(int(r.n_max)), "n_max")):
                put(f"{K}_{C}_{key}", value, src + ", " + col)
        for fam, F in (("continuous", "CONT"), ("dual", "DUAL")):
            v = x.loc[(co, "refined")][f"amplitude_error_{fam}"]
            if np.isfinite(v):
                put(f"RR_{C}_AMPERR_{F}", f2(v), s + f": {co}, refined, amplitude_error_{fam}")
    for co in ALL4:
        for col in ("J_mean", "J_median") if co in HELD else ("J_mean",):
            assert x.loc[(co, "refined")][col] < min(x.loc[(co, c)][col] for c in ("twin", "twin_dual")), (co, col)
    ref = x.xs("refined", level="config").loc[list(HELD)]
    v = [ref.amplitude_error_continuous["test"], *ref.amplitude_error_dual]
    put("RR_AMPERR_MIN", f2(min(v)), s + ": refined, amplitude_error_continuous (test) and _dual (test, synth, stress), min")
    put("RR_AMPERR_MAX", f2(max(v)), s + ": same, max")
    v = [x.loc[(co, "rule2")].frac_failed for co in HELD]
    put("R2_FAIL_MIN", pct(min(v)), s + ": rule2, frac_failed, test, synth and stress, min")
    put("R2_FAIL_MAX", pct(max(v)), s + ": same, max")
    s = "results/analysis/refined_rule.csv (refined_rule.py analyze): "
    twin = [d.loc[(co, m, "refined")] for co in HELD for m in ("twin", "twin_dual")]
    put("RR_TW_MED_MAX", f3(max(abs(r.median_diff) for r in twin)),
        s + "twin and twin_dual vs refined, test, synth and stress, largest absolute median_diff")
    v = [d.loc[("synth", m, "refined")] for m in ("twin", "twin_dual")]
    assert all(r.median_diff < 0 for r in v)
    put("RR_S_PMAX", p_upper(max(r.p_holm for r in v)), s + "synth, twin and twin_dual vs refined, p_holm, max, rounded up")
    v = [d.loc[(co, "refined", "fixed")] for co in HELD]
    assert all(r.median_diff > 0 for r in v)
    put("RR_FIX_PMAX", p_upper(max(r.p_holm for r in v)), s + "refined vs fixed, test, synth and stress, p_holm, max, rounded up")
    for co, C in (("synth", "S"), ("stress", "R"), ("dev", "D")):
        put(f"{C}_RULE2_BETTER", pct(vp(co, "continuous", "rule2").frac_better), SRC_VP.format(co=co) + ": rule2, frac_better")


def participant_values():
    """Mean differences with and without the most severely affected participant."""
    d = pd.read_csv(AN / "severe_participant.csv").set_index(["cohort", "method", "comparator"])
    s = "results/analysis/severe_participant.csv (severe_participant.py)"
    pairs = (("fixed", "population", "FP", "Fixed", "Population"), ("twin", "population", "TW", "Model-tuned", "Population"),
             ("twin_dual", "population_dual", "TWD", "Model-tuned, dual", "Population, dual"),
             ("twin", "fixed", "TF", "Model-tuned", "Fixed"), ("twin", "rule2", "TR", "Model-tuned", "Feature rule"),
             ("twin", "refined", "TRR", "Model-tuned", "Refined rule"))
    lines = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        for k, (m, c, K, a, b) in enumerate(pairs):
            r, src = d.loc[(co, m, c)], s + f": {co}, {m} vs {c}"
            for lab, L in (("all", "ALL"), ("without", "WO")):
                put(f"SP_{C}_{K}_{L}", sgn(r[f"mean_diff_{lab}"]), src + f", mean_diff_{lab}")
                put(f"SP_{C}_{K}_{L}_PCT", sgn(r[f"percent_{lab}"], 0), src + f", percent_{lab}")
            n = f"{int(r.n_excluded)} of {int(r.n)}"
            lines.append(f"{COH_NAME[co] if k == 0 else ''} & {n if k == 0 else ''} & {a} & {b} & "
                         + " & ".join(f"{sgn(r[f'mean_diff_{x}'])} ({sgn(r[f'lo_{x}'])}, {sgn(r[f'hi_{x}'])}) & {sgn(r[f'percent_{x}'], 0)}"
                                      for x in ("all", "without")) + " \\\\")
        lines.append("\\midrule")
        put(f"SP_{C}_N", str(int(r.n_excluded)), s + f": {co}, n_excluded")
        put(f"SP_{C}_SMIN", f2(r.s_off_excluded_min), s + f": {co}, s_off_excluded_min")
        put(f"SP_{C}_SOTHER", f2(r.s_off_others_max), s + f": {co}, s_off_others_max")
    put("TAB_PERSON", "\n".join(lines[:-1]), s)
    low = {co: d.loc[(co, "twin", "fixed")].lo_without for co in ("test", "synth", "stress", "dev")}
    assert low["stress"] > 0 and all(v < 0 for co, v in low.items() if co != "stress")
    derived = d.loc[["dev", "synth", "stress"]]
    put("SP_SMIN", f2(derived.s_off_excluded_min.min()), s + ": s_off_excluded_min, min over dev, synth and stress")
    put("SP_SOTHER", f2(derived.s_off_others_max.max()), s + ": s_off_others_max, max over dev, synth and stress")
    put("SP_D_N_WORD", WORDS[int(d.loc[("dev", "twin", "population")].n_excluded)], s + ": dev, n_excluded")
    x = [d.loc[(co, m, c)].percent_without for co in HELD for m, c in (("twin", "population"), ("twin_dual", "population_dual"))]
    put("SP_PCT_MIN", r0(min(x)), s + ": percent_without, model-tuned vs population, continuous and dual, test, synth and stress, min")
    put("SP_PCT_MAX", r0(max(x)), s + ": same, max")
    g = pd.read_csv(AN / "severe_participant_grid.csv")
    s = "results/analysis/severe_participant_grid.csv (severe_participant.py)"
    for lab, L in (("all", "ALL"), ("without", "WO")):
        x = g[g.patients == lab].set_index("amplitude")
        put(f"SP_A_{L}", f"{x.J_mean.idxmin():g}", s + f": amplitude with the lowest J_mean, {lab}")
        put(f"SP_AMED_{L}", f"{x.J_median.idxmin():g}", s + f": amplitude with the lowest J_median, {lab}")


def detail_values():
    """Further details of the outcomes: burden, gains and failures by severity,
    single patients that dominate a mean, trials against the verified policy,
    probe responses and the tuned population policies."""
    two = ("continuous", "dual")
    s = "results/<cohort>/evaluation.csv (seed means), test, synth and stress, continuous and dual: "
    more = [np.mean(cost(co, f, "twin", "B") > cost(co, f, "population", "B")) for co in HELD for f in two]
    put("MOREB_MIN", pct(min(more)), s + "share of patients with a higher beta burden under the model-tuned policy, min")
    put("MOREB_MAX", pct(max(more)), s + "same, max")
    gain = [np.mean(cost(co, f, "population") - cost(co, f, "twin") > FAIL_MARGIN) for co in HELD for f in two]
    put("GAIN_MIN", pct(min(gain)), s + "share of patients whose cost under the model-tuned policy is lower by more than 0.05, min")
    put("GAIN_MAX", pct(max(gain)), s + "same, max")
    worse = [np.mean(cost(co, f, "checked_ind") > cost(co, f, "population")) for co in HELD for f in two]
    put("CHK_WORSEH_MAX", f"{np.ceil(100 * max(worse) - 1e-9) + 0.0:.0f}", s + "verified policy, share with a higher cost than population, max, rounded up")

    s = "results/<cohort>/evaluation.csv (seed means), quarter with the highest s_off, continuous: "
    better, failed = [], []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        so = pd.read_csv(RES / co / "patients.csv").set_index("pid").s_off
        q4 = (np.ceil(so.rank(method="first") / len(so) * 4) == 4).values
        diff = (cost(co, "continuous", "twin") - cost(co, "continuous", "population")).values[q4]
        put(f"Q4_{C}_BETTER", pct(np.mean(diff < 0)), s + f"share better under the model-tuned policy, {co}")
        put(f"Q4_{C}_FAIL_N", str(int(np.sum(diff > FAIL_MARGIN))), s + f"model-tuned cost higher by more than 0.05, number, {co}")
        put(f"Q4_{C}_N", str(int(q4.sum())), s + f"number of patients, {co}")
        if co in HELD:
            better.append(np.mean(diff < 0))
            failed.append(np.mean(diff > FAIL_MARGIN))
    put("Q4_BETTER_MIN", pct(min(better)), s + "share better, min over test, synth and stress")
    put("Q4_BETTER_MAX", pct(max(better)), s + "same, max")
    put("Q4_FAIL_MIN", pct(min(failed)), s + "share of failures, min over test, synth and stress")
    put("Q4_FAIL_MAX", pct(max(failed)), s + "same, max")

    n = {k: int(np.sum(cost("test", "continuous", k) > cost("test", "continuous", "population") + FAIL_MARGIN)) for k in ("twinrest", "twin")}
    s = "results/test/evaluation.csv (seed means), continuous: patients with cost > population + 0.05, "
    put("REST_CONT_FAIL_N", {0: "none"}.get(n["twinrest"], WORDS[n["twinrest"]]), s + "rest-only model")
    put("T_CONT_FAIL_N", WORDS[n["twin"]], s + "model-tuned policy")

    d = pd.read_csv(AN / "no_stimulation.csv")
    d = d[(d.method == "twin") & d.cohort.isin(HELD)].groupby("family").n_worse.sum()
    s = "results/analysis/no_stimulation.csv: model-tuned policy, n_worse, sum over test, synth and stress, "
    for f, F in (("continuous", "CONT"), ("single", "SING"), ("dual", "DUAL")):
        put(f"NS_TW_{F}", WORDS.get(int(d[f]), str(int(d[f]))), s + f)
    put("N_HELD", str(sum(len(pids(co)) for co in HELD)), "results/<cohort>/patients.csv: patients of test, synth and stress")

    # five and three titration trials
    t5 = [paired(co, f, "checked_ind", "titration_5") for co in ("synth", "stress") for f in two]
    assert all(r.median_diff < 0 and r.p_holm < 0.05 for r in t5)
    s = "results/analysis/{synth,stress}_paired.csv: checked_ind vs titration_5, continuous and dual, "
    put("VR_T5_MIN", f3(min(-r.median_diff for r in t5)), s + "-median_diff, min")
    put("VR_T5_MAX", f3(max(-r.median_diff for r in t5)), s + "-median_diff, max")
    put("VR_T5_PMAX", p_upper(max(r.p_holm for r in t5)), s + "p_holm, max, rounded up")
    for co, C in (("synth", "S"), ("stress", "R")):
        r = paired(co, "single", "twin", "titration_5")
        assert r.median_diff < 0 and r.p_holm < 0.05
        put(f"SR_T5_SING_{C}", f3(-r.median_diff), SRC_PAIRED.format(co=co) + ": single, -median_diff of twin vs titration_5")
    t3 = {f: paired("stress", f, "checked_ind", "titration_3") for f in FAMS}
    assert [f for f in FAMS if t3[f].p_holm < 0.05] == ["single", "dual"] and all(r.median_diff < 0 for r in t3.values())
    assert all(paired("stress", f, "twin", "titration_3").p_holm < 0.05 for f in FAMS)
    s = SRC_PAIRED.format(co="stress") + ": checked_ind vs titration_3, "
    put("VR_T3_R_SING", f3(-t3["single"].median_diff), s + "single, -median_diff")
    put("VR_T3_R_DUAL", f3(-t3["dual"].median_diff), s + "dual, -median_diff")
    put("VR_T3_PMAX", p_upper(max(t3[f].p_holm for f in ("single", "dual"))), s + "single and dual, p_holm, max, rounded up")
    top = set()
    for f in two:
        x = cost("stress", f, "twin") - cost("stress", "continuous", "titration_3")
        top.add(x.idxmax())
        assert x.max() / x.sum() > 0.5 and np.isclose(x.mean(), -paired("stress", f, "twin", "titration_3").mean_diff)
    assert len(top) == 1
    pid = top.pop()
    assert pd.read_csv(RES / "stress" / "patients.csv").set_index("pid").s_off[pid] > 1

    # the calibration-feature rule at 0 mV
    a = pd.Series(json.loads((RES / "stress" / "policy_rule2_continuous.json").read_text())["params"]["a"], index=pids("stress"))
    zero = a.index[a <= 0]
    assert len(zero) == 1
    for K, cfg in (("R2", "rule2"), ("POP", "population"), ("TW", "twin")):
        put(f"R2Z_{K}", f1(cost("stress", "continuous", cfg)[zero[0]]) if K == "R2" else f2(cost("stress", "continuous", cfg)[zero[0]]),
            f"results/stress/evaluation.csv (seed means): {cfg}, patient with a rule amplitude of 0 mV")
    rr = pd.read_csv(RES / "stress" / "refined_rule.csv")
    rr = rr[rr.seed.isin(EVAL_SEEDS)].groupby("pid")[["J", "U"]].mean()
    assert rr.index[rr.U < 1e-9].tolist() == [zero[0]]
    assert (cost("stress", "continuous", "twin") - rr.J).idxmax() == pid
    s = "results/stress/refined_rule.csv (seed means): "
    put("R2Z_RR", f1(rr.J[zero[0]]), s + "refined rule, patient with an amplitude of 0 mV")
    put("NS_P_RR", f1(rr.J[pid]), s + "refined rule, patient with the largest cost under the model-tuned policy")

    # responses to the probe steps
    s = "results/<cohort>/calibration.csv: patients with a probe ratio r0, r1 or r2 above "
    peak = []
    for co, C in (("test", "T"), ("synth", "S"), ("stress", "R"), ("dev", "D")):
        r = pd.read_csv(RES / co / "calibration.csv")[["r0", "r1", "r2"]].max(axis=1)
        put(f"PRB_{C}_N", str(int((r > 1).sum())), s + f"1, {co}")
        put(f"PRB_{C}_N2", str(int((r > 2).sum())), s + f"2, {co}")
        peak.append(r.max())
    put("PRB_MAX", f1(max(peak)), "results/<cohort>/calibration.csv: largest probe ratio")

    # failures after a simulated disease progression, dual-threshold family
    for co, C in (("dev", "D"), ("test", "T")):
        m = pd.read_csv(RES / co / "drift_evaluation.csv").groupby(["config", "pid"]).J.mean()
        for cfg, K in (("stale", "STALE"), ("updated", "UPD")):
            put(f"DR_{C}_{K}_FAIL", str(int((m[cfg] - m["population"] > FAIL_MARGIN).sum())),
                f"results/{co}/drift_evaluation.csv: {cfg}, patients with cost > population + 0.05")
        x = cost(co, "dual", "twin") - cost(co, "dual", "population")
        put(f"DR_{C}_BEFORE_FAIL", str(int((x > FAIL_MARGIN).sum())), f"results/{co}/evaluation.csv: dual twin, cost > population + 0.05")

    # threshold policies significantly worse than the constant amplitude obtained in the same way
    d = pd.read_csv(AN / "family_comparison.csv")
    same = d[(d.family == "dual") & (d.method == d.comparator)]
    bad = same[(same.p_holm < 0.05) & (same.median_diff < 0)]
    assert set(zip(bad.cohort, bad.method)) == {("stress", "twin"), ("dev", "population")}
    put("FC_DUAL_N", WORDS.get(len(same), str(len(same))), "results/analysis/family_comparison.csv: dual threshold against the constant amplitude obtained in the same way, comparisons")
    put("FC_DUAL_BAD_N", WORDS[len(bad)], "same, p_holm < 0.05 in favor of the constant amplitude")

    # population policies
    par = {f: {k: float(np.ravel(v)[0]) for k, v in json.loads((RES / "dev" / f"policy_population_{f}.json").read_text())["params"].items()}
           for f in FAMS}
    assert np.isclose(par["single"]["thr"], 0.3) and np.isclose(par["single"]["ramp"], 0.5) and np.isclose(par["dual"]["a_max"], CL.U_MAX)
    s = "results/dev/policy_population_{f}.json: "
    for f, k, K, fmt in (("single", "thr", "PP_S_THR", f2), ("single", "a", "PP_S_A", f1), ("single", "ramp", "PP_S_RAMP", f1),
                         ("dual", "lo", "PP_D_LO", f2), ("dual", "gap", "PP_D_GAP", f2), ("dual", "floor", "PP_D_RATIO", f2),
                         ("dual", "a_max", "PP_D_MAX", lambda v: f"{v:g}"), ("dual", "ramp", "PP_D_RAMP", f1)):
        put(K, fmt(par[f][k]), s.format(f=f) + k)

    # replicate calibrations: cohort medians of the continuous family
    med = {(k, m): seed_means(f"test_cal{k}")[1].query("family == 'continuous' and config == @m").J.median() for k in (1, 2) for m in ("twin", "population")}
    assert med[(1, "twin")] > med[(1, "population")] and med[(2, "twin")] < med[(2, "population")]
    for m, K in (("twin", "TW"), ("population", "POP")):
        put(f"CAL1_MED_{K}", f3(med[(1, m)]), f"results/test_cal1/evaluation.csv (seed means): cohort median of J, continuous {m}")


def compute_all():
    VALUES.clear()
    SOURCES.clear()
    _CACHE.clear()
    for part in (methods_values, anchor_values, twin_values, adaptation_values, example_values, personalized_values,
                 noise_values, verified_values, budget_values, lambda_values, identifiability_values,
                 replicate_values, supplement_values, mean_values, control_values, amplitude_values, family_values,
                 no_stimulation_values, refined_values, participant_values, detail_values):
        part()
    return dict(VALUES), dict(SOURCES)


def main():
    vals, srcs = compute_all()
    (AN / "reported_values.json").write_text(json.dumps(vals, indent=1, sort_keys=True), newline="\n")
    (AN / "reported_values_sources.json").write_text(json.dumps(srcs, indent=1, sort_keys=True), newline="\n")
    print(f"{len(vals)} values")


if __name__ == "__main__":
    main()
