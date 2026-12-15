"""The 2x2 design on the eICU arm: site x period.

Two axes are crossed. Period is the calendar year, 2014 or 2015 --- eICU carries the
discharge year but no finer date, so the year is the finest period the database
supports. Site is the ten training hospitals against the held-out hospital 188.

    cell            reference           target             what it is
    null            sites A, 2015       sites A, 2015      the same distribution
    temporal        sites A, 2014       sites A, 2015      same sites, next year
    site            sites A, 2015       site 188, 2015     another hospital, same year
    both            sites A, 2014       site 188, 2015     another hospital, next year

The reference and the shadow of every cell are drawn from the year the reference is in,
so the threshold is calibrated on the same null as the comparison it is used for. The
shadow is disjoint from both the reference and the target pool, which is what keeps the
limit honest.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data", "eicu")

from prepare import COLUMNS  # noqa: E402

HELD_OUT = 188
N_REF = 400
N_SHADOW = 1000
BATCH = 100
LOOKS = 10


def load():
    panel = pd.read_parquet(os.path.join(DATA, "eicu_hourly.parquet"))
    scores = pd.read_parquet(os.path.join(DATA, "eicu_scores.parquet"))
    m = panel.merge(scores[["stay_id", "hr", "score"]], on=["stay_id", "hr"], how="left")
    return m.sort_values(["stay_id", "hr"], kind="stable")


def splits(panel, seed=7):
    """named frames for the four cells; see the module docstring"""
    rng = np.random.default_rng(seed)
    A = panel[panel.site != HELD_OUT]
    B = panel[panel.site == HELD_OUT]

    out = {}
    ref_ids = {}
    for year in (2014, 2015):
        ids = A[A.year == year].stay_id.unique().copy()
        rng.shuffle(ids)
        ref = set(ids[:N_REF])
        shadow = set(ids[N_REF:N_REF + N_SHADOW])
        pool = set(ids[N_REF + N_SHADOW:])
        ref_ids[year] = ref
        out[f"A{year}_ref"] = A[A.stay_id.isin(ref)]
        out[f"A{year}_shadow"] = A[A.stay_id.isin(shadow)]
        out[f"A{year}_pool"] = A[A.stay_id.isin(pool)]

    out["B2014_pool"] = B[B.year == 2014]
    out["B2015_pool"] = B[B.year == 2015]

    cells = {
        "control":  ("A2015_ref", "A2015_shadow", "A2015_pool"),
        "temporal": ("A2014_ref", "A2014_shadow", "A2015_pool"),
        "site":     ("A2015_ref", "A2015_shadow", "B2015_pool"),
        "both":     ("A2014_ref", "A2014_shadow", "B2015_pool"),
    }
    return out, cells


def _half(ids, rng):
    ids = np.asarray(ids).copy()
    rng.shuffle(ids)
    return set(ids[: len(ids) // 2])


def to_patients(frame, cols, tag="p"):
    """(hr, Z) per stay, as the paper's Patients container expects"""
    from analysis import data as D
    seqs = {sid: (g.hr.to_numpy(np.float64), g[cols].to_numpy("float32"))
            for sid, g in frame.groupby("stay_id", sort=False)}
    subj = {sid: f"{tag}{sid}" for sid in seqs}
    return D.patients(seqs, subj, cols, min_len=2)


CHANNELS = {"dynamic": COLUMNS, "output": ["score"]}
