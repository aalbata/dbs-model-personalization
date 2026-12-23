"""Sensitivity of the anchoring to the aperiodic exponent of the recording
background: every hemisphere is re-anchored with the exponent computed from
the off-medication recordings of the development dataset (Duesseldorf) alone
instead of both datasets, and the anchored delay scale and severities are
compared with those used in the study.
Usage: python scripts/anchor_sensitivity.py
Writes results/analysis/anchor_sensitivity.csv (one row per hemisphere) and
anchor_sensitivity.json (summary)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin.anchor import feature_table, fit_features  # noqa: E402

RES = ROOT / "results"


def main():
    rf = pd.read_csv(RES / "patients" / "recording_features.csv")
    an = pd.read_csv(RES / "patients" / "anchor.csv")
    lib = dict(np.load(RES / "patients" / "model_library.npz"))
    off = rf[rf.med == "OFF"]
    chi_all = float(np.median(off.exponent))
    chi_dev = float(np.median(off[off.cohort == "dusseldorf"].exponent))
    stored = json.loads((RES / "patients" / "anchor_background.json").read_text())["chi"]
    assert np.isclose(chi_all, stored)
    table = feature_table(lib, chi_dev)
    rows = []
    for _, a in an.iterrows():
        r = rf[(rf.cohort == a.cohort) & (rf.patient == a.patient) & (rf.hemisphere == a.hemisphere)]
        ro = r[r.med == "OFF"].iloc[0]
        fo = fit_features(ro.peak_hz, ro.peak_db, lib, table)
        s_on = np.nan
        if (r.med == "ON").any() and np.isfinite(a.s_on):
            rn = r[r.med == "ON"].iloc[0]
            s_on = fit_features(rn.peak_hz, rn.peak_db, lib, table, c_fixed=fo["c"])["s"]
        rows.append(dict(cohort=a.cohort, patient=a.patient, hemisphere=a.hemisphere, c=a.c, s_off=a.s_off,
                         s_on=a.s_on, c_dev=fo["c"], s_off_dev=fo["s"], s_on_dev=s_on))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "analysis" / "anchor_sensitivity.csv", index=False, lineterminator="\n")
    summ = dict(chi_all=chi_all, chi_dev=chi_dev)
    for co, g in df.groupby("cohort"):
        same = (np.isclose(g.c, g.c_dev) & np.isclose(g.s_off, g.s_off_dev)
                & (np.isclose(g.s_on, g.s_on_dev) | (g.s_on.isna() & g.s_on_dev.isna())))
        summ[co] = dict(n=len(g), unchanged=int(same.sum()),
                        c_changed=int((~np.isclose(g.c, g.c_dev)).sum()),
                        max_abs_dc=float((g.c - g.c_dev).abs().max()),
                        max_abs_ds_off=float((g.s_off - g.s_off_dev).abs().max()),
                        median_abs_ds_off=float((g.s_off - g.s_off_dev).abs().median()),
                        max_abs_ds_on=float((g.s_on - g.s_on_dev).abs().max()))
    (RES / "analysis" / "anchor_sensitivity.json").write_text(json.dumps(summ, indent=1), newline="\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
