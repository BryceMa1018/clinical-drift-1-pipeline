"""Loading the temporal_pre6 delivery and building the five monitoring channels."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = REPO
DELIV = os.path.join(REPO, "data", "sepsis")
MODEL = os.path.join(REPO, "data", "model")
sys.path.insert(0, ROOT)

from mmd_ts import Patients  # noqa: E402

HOURS_FILE = os.path.join(DELIV, "hourly_features_labels.csv")
MANIFEST = os.path.join(DELIV, "patient_stay_manifest.csv")
METRICS = os.path.join(DELIV, "model_metrics.csv")

ROLES = ["control", "test1", "test2"]
ROLE_LABEL = {"control": "2014-2016", "test1": "2017-2019", "test2": "2020-2022"}
LAB = "y_true"

_SCHEMA = None


def schema():
    global _SCHEMA
    if _SCHEMA is None:
        with open(os.path.join(MODEL, "final_input_schema.json"), encoding="utf-8-sig") as f:
            _SCHEMA = json.load(f)
    return _SCHEMA


def dynamic_columns():
    return list(schema()["dynamic"])


CORE = ["subject_id", "hadm_id", "stay_id", "hr", "anchor_year_group", "role",
        "evaluation_eligible", "y_true", "raw_logit", "y_pred"]

# the 12 static clinical fields the frozen preprocessing needs
STATIC_RAW = ["age", "height_cm", "weight_kg", "bmi", "diabetes", "hypertension",
              "chronic_kidney_disease", "coronary_heart_disease", "copd",
              "liver_cirrhosis", "gender", "icu_admission_type"]


def load_hourly(path=HOURS_FILE, columns=None):
    cols = list(CORE) + dynamic_columns() + STATIC_RAW
    if columns is not None:
        cols = list(dict.fromkeys(list(columns) + list(CORE) + STATIC_RAW))
    df = pd.read_csv(path, usecols=cols, float_precision="round_trip")
    df["evaluation_eligible"] = df["evaluation_eligible"].astype(bool)
    return df


def split_roles(df):
    return {r: df[df.role == r].copy() for r in ROLES}


def stays_of(df):
    return df.stay_id.unique()


def sample_stays(df, n, rng):
    ids = df.stay_id.unique()
    if n is None or n >= len(ids):
        return df
    pick = rng.choice(ids, size=n, replace=False)
    return df[df.stay_id.isin(set(pick))]


def prepare(df, cols, medians=None):
    """label-blind imputation: forward-fill inside a stay, then the control median.

    The model's own preprocessing zeroes out missing dynamic values after
    standardisation; a monitor that sees raw units cannot do that, so we mirror the
    clinical convention instead (carry the last observation, then the cohort median).
    Returns (frame, medians).
    """
    d = df.sort_values(["stay_id", "hr"], kind="stable").copy()
    v = d.groupby("stay_id", sort=False)[cols].ffill()
    if medians is None:
        medians = v.median(numeric_only=True)
    v = v.fillna(medians).fillna(0.0)
    d[cols] = v.to_numpy(np.float32)
    return d, medians


def missing_rates(df, cols):
    return df.groupby("role")[cols].apply(lambda g: g.isna().mean())


def sequences(df, cols, window=48.0):
    """dict stay_id -> (hr, Z) restricted to hr < window (records only)"""
    d = df[df.hr < window].sort_values(["stay_id", "hr"], kind="stable")
    return {sid: (g.hr.to_numpy(np.float64), g[cols].to_numpy(np.float32))
            for sid, g in d.groupby("stay_id", sort=False)}


def patients(seqs, subj, cols, min_len=2):
    keep = [(k, t, z) for k, (t, z) in seqs.items() if len(t) >= min_len]
    if not keep:
        raise ValueError("no admissions long enough")
    p = Patients([(t, z) for _, t, z in keep], list(cols))
    p.entities = np.array([subj[k] for k, _, _ in keep], dtype=object)
    p.admissions = np.array([k for k, _, _ in keep], dtype=object)
    return p


def static_vectors(df, cols, window=24.0):
    """per-stay mean / min / max of the dynamic columns over the first `window` hours"""
    d = df[df.hr < window].sort_values(["stay_id", "hr"], kind="stable")
    rows, ids = [], []
    for sid, g in d.groupby("stay_id", sort=False):
        z = g[cols].to_numpy(np.float32)
        rows.append(np.concatenate([z.mean(0), z.min(0), z.max(0)]))
        ids.append(sid)
    names = [f"{c}_{s}" for s in ("mean", "min", "max") for c in cols]
    return rows, names, ids


def static_patients(df, cols, subj, window=24.0):
    rows, names, ids = static_vectors(df, cols, window)
    p = Patients([(np.array([0.0]), r.reshape(1, -1)) for r in rows], names)
    p.entities = np.array([subj[s] for s in ids], dtype=object)
    p.admissions = np.array(list(ids), dtype=object)
    return p


def subject_map(df):
    return dict(zip(df.stay_id, df.subject_id))


def manifest():
    return pd.read_csv(MANIFEST)


def delivered_metrics():
    return pd.read_csv(METRICS)
