"""Smoke test: does the synthetic cohort flow through the paper's own pipeline?

Generates a null pair and a drifted pair, runs the same preprocessing the real analysis
uses, and reports the two statistics the paper cares about: the observed MMD^2 and the
permutation p-value, for the functional representation and for the padding baseline.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))

from analysis import data as D          # noqa: E402
from mmd_ts.test import DriftTester      # noqa: E402
import dgp                               # noqa: E402


def build(frame, offset=0):
    """the paper's preprocessing, unchanged; the offset keeps the two cohorts disjoint"""
    cols = dgp.feature_names(int(frame.filter(like="x").shape[1]))
    filled, _ = D.prepare(frame, cols)
    seqs = D.sequences(filled, cols, window=48.0)
    subj = {k: k + offset for k in seqs}
    return D.patients(seqs, subj, cols), cols


def run(n=200, kind="none", strength=0.0, seed=0, n_perm=200):
    rng = np.random.default_rng(seed)
    params = dgp.Params()
    a = dgp.generate(n, params, dgp.Drift(), rng)
    b = dgp.generate(n, params, dgp.Drift(kind=kind, strength=strength), rng)
    ref, cols = build(a, 0)
    tgt, _ = build(b, 10 ** 6)
    out = {"n_ref": len(ref), "n_tgt": len(tgt),
           "cov_ref": float(np.mean([len(t) for t, _ in ref.patients])),
           "cov_tgt": float(np.mean([len(t) for t, _ in tgt.patients]))}
    for name, kw in (("l2", dict(kernel="l2")),
                     ("padded", dict(kernel="flat", pad_to_max=True))):
        r = DriftTester(n_perm=n_perm, seed=seed, **kw).compare(ref, tgt)
        out[name] = (round(float(r.statistic), 5), round(float(r.p_value), 3))
    return out


if __name__ == "__main__":
    t0 = time.time()
    for kind, strength in (("none", 0.0), ("location", 0.30), ("stay", 0.40)):
        o = run(kind=kind, strength=strength)
        print(f"{kind:10s} str={strength:.2f}  n={o['n_ref']}/{o['n_tgt']}  "
              f"mean_len={o['cov_ref']:.1f}/{o['cov_tgt']:.1f}  "
              f"l2={o['l2']}  padded={o['padded']}")
    print(f"total {time.time()-t0:.1f}s")
