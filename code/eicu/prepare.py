"""Build the hourly panel for the eICU real-data arm.

The panel has one row per (stay, hour) for hours 0 to min(length of stay, 48), the same shape
the sepsis arm used, with missing where a variable was not measured in that hour. The
preprocessing is the paper's: forward fill within the stay, then the median of the reference
cohort. Nothing is standardised here; the kernel standardises on the pooled cohort as it
always does.

Writes ``data/eicu/eicu_hourly.parquet``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data", "eicu")
WINDOW = 48

VITALS = ["heartrate", "respiratory_rate", "spo2"]
LABS = [
    "creatinine", "bun", "sodium", "potassium", "chloride", "calcium", "glucose",
    "bicarbonate", "albumin", "magnesium", "phosphate", "wbc_x_1000", "hgb", "hct",
    "platelets_x_1000", "rdw", "mcv", "mch", "mchc", "lactate", "total_bilirubin",
    "alt_sgpt", "ast_sgot", "alkaline_phos", "ph", "pt_inr", "ptt", "fibrinogen",
    "anion_gap", "direct_bilirubin",
]
COLUMNS = VITALS + LABS


def _grid(cohort):
    """one row per (stay, hour) from 0 to the earlier of discharge and the window"""
    rows = []
    for sid, los in zip(cohort.stay_id.to_numpy(), cohort.los_min.to_numpy()):
        n = int(min(np.ceil(los / 60.0), WINDOW))
        rows.append(pd.DataFrame({"stay_id": sid, "hr": np.arange(n, dtype=np.int16)}))
    return pd.concat(rows, ignore_index=True)


def build(verbose=True):
    coh = pd.read_csv(os.path.join(DATA, "eicu_cohort.csv"))
    vit = pd.read_csv(os.path.join(DATA, "eicu_vitals_hourly.csv"))
    lab = pd.read_csv(os.path.join(DATA, "eicu_labs_hourly.csv"))
    for d in (vit, lab):
        d["hr"] = d["hr"].clip(0, WINDOW - 1).astype("int16")

    if verbose:
        print(f"gridding {len(coh)} stays ...", flush=True)
    grid = _grid(coh)
    panel = (grid
             .merge(vit, on=["stay_id", "hr"], how="left")
             .merge(lab, on=["stay_id", "hr"], how="left")
             .merge(coh[["stay_id", "site", "year", "died"]], on="stay_id", how="left"))
    if verbose:
        print(f"  {len(panel)} stay-hours", flush=True)

    # forward fill within the stay, then the reference median
    panel = panel.sort_values(["stay_id", "hr"], kind="stable")
    ffill = panel.groupby("stay_id", sort=False)[COLUMNS].ffill()
    ref_med = ffill[panel.site != 188].median()
    panel[COLUMNS] = ffill.fillna(ref_med).astype("float32")

    panel.to_parquet(os.path.join(DATA, "eicu_hourly.parquet"), index=False)
    if verbose:
        print("wrote eicu_hourly.parquet", panel.shape, flush=True)
        print("  coverage at hour 40+:",
              round(float((panel.hr >= 40).mean()), 3), flush=True)
    return panel


if __name__ == "__main__":
    build()
