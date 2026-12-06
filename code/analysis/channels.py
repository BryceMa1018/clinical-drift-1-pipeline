"""Channel builders and the shared MMD test wrapper."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mmd_ts import DriftTester

from . import data as D
from . import scoring

WINDOW = 24.0
N_PERM = 400
CHANNELS = ("static", "dynamic", "hidden", "output")


def build(role_frames, hidden_frames=None, window=WINDOW, want=CHANNELS, medians=None):
    """role_frames: {role: hourly df}. Returns ({role: {channel: Patients}}, medians)."""
    out = {}
    dyn = D.dynamic_columns()
    for role, df in role_frames.items():
        dfp, medians = D.prepare(df, dyn, medians)
        subj = D.subject_map(dfp)
        seqs = D.sequences(dfp, dyn, window=window)
        ch = {}
        if "static" in want:
            ch["static"] = D.static_patients(dfp, dyn, subj, window=window)
        if "dynamic" in want:
            ch["dynamic"] = D.patients(seqs, subj, dyn)
        if "output" in want:
            seqs_o = D.sequences(dfp, ["y_pred"], window=window)
            ch["output"] = D.patients(seqs_o, subj, ["y_pred"])
        if "hidden" in want:
            if hidden_frames is None or role not in hidden_frames:
                raise ValueError(f"hidden representation missing for role {role}")
            hf = hidden_frames[role]
            hf = hf[hf.stay_id.isin(set(dfp.stay_id.unique()))]
            hcols = [c for c in hf.columns if c.startswith("h")]
            seqs_h = D.sequences(hf, hcols, window=window)
            ch["hidden"] = D.patients(seqs_h, subj, hcols)
        out[role] = ch
    return out, medians


def hidden_table(df, cache=None):
    """hidden representation for a raw frame, with a simple in-memory cache"""
    if cache is not None and "hidden" in cache:
        return cache["hidden"]
    h = scoring.hidden_for(df)
    if cache is not None:
        cache["hidden"] = h
    return h


def mmd(ref, tgt, window=WINDOW, n_perm=N_PERM, coverage_power=None, seed=0,
        feature_map="linear"):
    if coverage_power is None:
        single = (all(len(t) == 1 for t, _ in ref.patients)
                  and all(len(t) == 1 for t, _ in tgt.patients))
        coverage_power = 0.0 if single else 4.0
    t = DriftTester(kernel="l2", window=window, n_perm=n_perm, seed=seed,
                    coverage_power=coverage_power, feature_map=feature_map)
    return t.compare(ref, tgt)


def tester(window=WINDOW, n_perm=N_PERM, coverage_power=4.0, seed=0):
    return DriftTester(kernel="l2", window=window, n_perm=n_perm, seed=seed,
                       coverage_power=coverage_power)
