"""Calibrate the simulation's observation profile to the eICU cohort.

The simulation should reproduce the shape of the real data, not its noise: the length-of-stay
distribution, the per-variable sampling rate, and how strongly the sampling rate tracks
severity. All three are estimated here and written to ``params_eicu.json``, which
``dgp.Params`` reads when it is present.

Severity is proxied by the frozen model's logit at the last observed hour. The proxy matters:
if the score is a poor severity measure the informativeness estimate is diluted toward zero,
so 0.08 is a lower bound on the true dependence rather than a point estimate.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data", "eicu")

LABS = [
    "creatinine", "bun", "sodium", "potassium", "chloride", "calcium", "glucose",
    "bicarbonate", "albumin", "magnesium", "phosphate", "wbc_x_1000", "hgb", "hct",
    "platelets_x_1000", "rdw", "mcv", "mch", "mchc", "lactate", "total_bilirubin",
    "alt_sgpt", "ast_sgot", "alkaline_phos", "ph", "pt_inr", "ptt", "fibrinogen",
    "anion_gap", "direct_bilirubin",
]
VITALS = ["heartrate", "respiratory_rate", "spo2"]


def main():
    coh = pd.read_csv(os.path.join(DATA, "eicu_cohort.csv"))
    vit = pd.read_csv(os.path.join(DATA, "eicu_vitals_hourly.csv"))
    lab = pd.read_csv(os.path.join(DATA, "eicu_labs_hourly.csv"))
    scores = pd.read_parquet(os.path.join(DATA, "eicu_scores.parquet"))

    los = (coh.los_min / 60.0).to_numpy()
    med = float(np.median(los))
    shape = float(np.std(np.log(los), ddof=1))

    h = vit.merge(lab, on=["stay_id", "hr"], how="outer")
    cols = VITALS + LABS
    rates = {c: float(h[c].notna().mean()) for c in cols}

    per_stay = h[cols].notna().mean(axis=1).groupby(h.stay_id).mean()
    last = scores.sort_values("hr").groupby("stay_id").tail(1).set_index("stay_id").score
    j = pd.DataFrame({"rate": per_stay, "score": last}).dropna()
    sev = np.log(j.score / (1 - j.score))
    sev = (sev - sev.mean()) / sev.std()
    slope = float(np.polyfit(sev, np.log(j.rate.clip(1e-4)), 1)[0])
    corr = float(np.corrcoef(np.log(j.rate.clip(1e-4)),
                            np.log(j.score / (1 - j.score)))[0, 1])

    out = {
        "T": 48.0,
        "p": len(cols),
        "stay_median": med,
        "stay_shape": shape,
        "base_rate": [rates[c] for c in cols],
        "informativeness": slope,
        "note": f"LOSt median {med:.1f} h, sd(log) {shape:.3f}; "
                f"mean hourly observation rate {np.mean(list(rates.values())):.3f}; "
                f"rate-severity slope {slope:.3f} (corr {corr:.3f})",
    }
    path = os.path.join(HERE, "params_eicu.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(out["note"])
    print("wrote", path)


if __name__ == "__main__":
    main()
