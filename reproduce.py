"""Reproduce the results, statistics, reported values and figures.

    python reproduce.py            fast path: statistics, reported values and
                                   figures from the shipped result files
    python reproduce.py --full     full path: download the recordings, run
                                   every simulation and optimization, then the
                                   fast path (see README for the run time)
    python reproduce.py --check    after either path, compare every file with
                                   the checksums in SHA256SUMS

Both paths run the stages below in order; steps within one stage are
independent and run concurrently (--workers steps at a time; deployment steps
start their own worker processes, --deploy-workers each). The last stage of
the full path simulates the example runs shown in three figures, which the
fast path reads from the shipped files."""
import argparse
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
FAMILIES = ("continuous", "single", "dual")
LAMS = ("0.25", "1")
EVAL_SEEDS = ("777", "7771", "7772", "7773")
DEPLOY_COHORTS = ("dev", "test", "synth", "stress", "test_rest30", "test_rest120", "test_cal1", "test_cal2")


def p(*a):
    return ["personalize.py", *a]


FULL = [
    [["download_data.py"]],
    [["model_verification.py"], ["step_check.py"], ["model_library.py"]],
    [["anchor_patients.py"]],
    [["calibrate_twins.py", c] for c in ("dev", "test", "synth", "stress")]
    + [["calibrate_twins.py", "test", "16", r] for r in ("30", "120")]
    + [["calibrate_twins.py", "test", "--rep", k] for k in ("1", "2")],
    [p("dev", "population", f) for f in FAMILIES]
    + [p("dev", "population", f, lam) for f in ("continuous", "dual") for lam in LAMS]
    + [p(c, "twin", f) for c in ("dev", "test", "synth", "stress") for f in FAMILIES]
    + [p("test", "direct", f) for f in FAMILIES] + [p(c, "direct", "dual") for c in ("synth", "stress")]
    + [p(c, "twin", "dual") for c in ("test_rest30", "test_rest120")]
    + [p(f"test_cal{k}", "twin", f) for k in ("1", "2") for f in ("continuous", "dual")]
    + [p("test", "twin", f, "--opt", k) for k in ("1", "2") for f in ("continuous", "dual")]
    + [p("test", "twinrest", f) for f in ("continuous", "dual")]
    + [p("test", "twin", f, lam) for f in ("continuous", "dual") for lam in LAMS]
    + [p("test", "direct", "continuous", lam) for lam in LAMS]
    + [["probe_rule.py", "tune", r] for r in ("rule1", "rule2")]
    + [["probe_rule.py", "tune", "rule1", lam] for lam in LAMS]
    + [["titrate.py", c, "trials"] for c in ("dev", "test", "synth", "stress")]
    + [["fixed_amplitude.py", "tune"]],
    [["titrate.py", c, "select"] for c in ("dev", "test", "synth", "stress")]
    + [["titrate.py", "test", "select", lam] for lam in LAMS]
    + [["probe_rule.py", "apply", c] for c in ("dev", "test", "synth", "stress")]
    + [["probe_rule.py", "apply", "test", lam] for lam in LAMS],
    [["evaluate.py", c, "trials"] for c in DEPLOY_COHORTS] + [["drift.py", c] for c in ("dev", "test")]
    + [["fixed_amplitude.py", "deploy", c] for c in ("dev", "test", "synth", "stress")],
]
DEPLOY = [[["evaluate.py", c, "deploy", s] for c in DEPLOY_COHORTS for s in EVAL_SEEDS]]
MERGE = [[["evaluate.py", c, "merge"] for c in DEPLOY_COHORTS]]
REFINED = [[["refined_rule.py", "tune"]],
           [["refined_rule.py", "deploy", c] for c in ("dev", "test", "synth", "stress")]]

EXAMPLES = [[["fig_states.py", "--simulate"], ["fig_traces.py", "--simulate"], ["fig_single_ramp.py", "--simulate"]]]

FAST = [
    [["analyze.py", c] for c in DEPLOY_COHORTS]
    + [["twin_accuracy.py"], ["reliability.py"], ["fixed_amplitude.py", "analyze"], ["amplitude_accuracy.py"],
       ["refined_rule.py", "analyze"], ["mean_cost.py"], ["severe_participant.py"], ["family_comparison.py"],
       ["no_stimulation.py"], ["anchor_sensitivity.py"]],
    [["correlation_ci.py"]],
    [["fig_overview.py"], ["fig_model.py"], ["fig_states.py"], ["fig_anchoring.py"], ["fig_identification.py"],
     ["fig_traces.py"], ["fig_outcomes.py"], ["fig_tradeoff.py"], ["fig_reliability.py"],
     ["fig_single_ramp.py"], ["fig_sensitivity.py"]],
    [["report_values.py"]],
]


def run(args, log_dir):
    name = "_".join(a.replace(".py", "").replace("--", "") for a in args)
    t0 = time.time()
    with open(log_dir / f"{name}.txt", "w") as fh:
        r = subprocess.run([PY, "-u", str(ROOT / "scripts" / args[0])] + args[1:], cwd=ROOT, stdout=fh,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{' '.join(args)} failed, see {log_dir / (name + '.txt')}")
    print(f"{' '.join(args)}: {time.time() - t0:.0f} s", flush=True)


def check():
    """Compare the files with SHA256SUMS. Figure PDFs embed fonts of the
    machine and are reported separately; any other difference fails."""
    differ, pdf, missing, n = [], [], [], 0
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        f = ROOT / name
        n += 1
        if not f.exists():
            missing.append(name)
        elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            (pdf if name.endswith(".pdf") else differ).append(name)
    print(f"{n - len(differ) - len(pdf) - len(missing)} of {n} files identical to SHA256SUMS")
    for title, names in (("figure PDFs that differ", pdf), ("files that differ", differ), ("missing files", missing)):
        if names:
            print(f"{title}: {', '.join(names)}")
    return not (differ or missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deploy-workers", type=int, default=2)
    a = ap.parse_args()
    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stages = []
    if a.full:
        deploy = [[s + [str(a.deploy_workers)] for s in DEPLOY[0]]]
        stages = FULL + deploy + MERGE + REFINED + EXAMPLES
    for stage in stages + FAST:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda s: run(s, log_dir), stage))
    if a.check and not check():
        sys.exit(1)


if __name__ == "__main__":
    main()
