"""The three statistics compared in the simulation.

    functional   coverage-weighted kernel on the trajectory      the paper's method
    padded       interpolate to a common grid, flatten, RBF      the standard recipe
    row          every hourly observation as an independent draw the naive unit

The first two go through the paper's own ``mmd_ts`` tester, so what is being studied is
the estimator that produced the published numbers, not a reimplementation. The third is
built here because the package deliberately offers no row-level permutation: the whole
point of its design is that rows are not exchangeable. The row-level test is therefore
written as the naive practice --- one row, one sample, labels permuted across rows ---
which is what a deployment does when it flattens the data.

Every comparison freezes the imputation on the reference cohort. That is not a detail:
standardising or imputing each cohort on itself puts the shift back into the comparison,
and in our first run it moved the size of the test from 0.05 to 0.80.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))

from analysis import data as D                                    # noqa: E402
from mmd_ts.test import DriftTester, mmd2_from_gram, permutation_labels  # noqa: E402
import dgp                                                        # noqa: E402

WINDOW = 48.0


def build(frame, medians=None, tag="a"):
    """the paper's preprocessing: forward fill within the stay, then the frozen median"""
    cols = dgp.feature_names(int(frame.filter(like="x").shape[1]))
    filled, med = D.prepare(frame, cols, medians)
    seqs = D.sequences(filled, cols, WINDOW)
    subj = {k: f"{tag}{k}" for k in seqs}
    return D.patients(seqs, subj, cols), med


def pair(params, drift, n_ref, n_tgt, rng):
    """one reference cohort and one batch, sharing the world and the imputation"""
    a, med = build(dgp.generate(n_ref, params, dgp.Drift(), rng), None, "a")
    b, _ = build(dgp.generate(n_tgt, params, drift, rng), med, "b")
    return a, b


def functional(a, b, n_perm=200, seed=0, window=WINDOW, **kw):
    return DriftTester(kernel="l2", n_perm=n_perm, seed=seed,
                       window=window, **kw).compare(a, b)


def padded(a, b, n_perm=200, seed=0, window=WINDOW, **kw):
    return DriftTester(kernel="flat", pad_to_max=True, n_perm=n_perm, seed=seed,
                       window=window, **kw).compare(a, b)


def _rbf(X, Y, sigma):
    xx = (X * X).sum(1)[:, None]
    yy = (Y * Y).sum(1)[None, :]
    sq = np.maximum(xx + yy - 2.0 * X @ Y.T, 0.0)
    return np.exp(-sq / sigma)


def row_level(a, b, n_perm=200, seed=0, max_rows=4000):
    """the naive unit: every observed hour is an independent sample.

    The naive test builds a Gram over *rows*, so its memory grows with the square of the
    number of observations: at 500 admissions of ~28 hours that is a 14,000 x 14,000
    matrix. Rows are subsampled to ``max_rows``, which leaves the test's logic intact ---
    it still treats each hour as exchangeable --- and keeps the experiment runnable.
    """
    ra, rb = list(a.patients), list(b.patients)
    n_a0 = sum(len(z) for _, z in ra)
    n_b0 = sum(len(z) for _, z in rb)
    if n_a0 + n_b0 > max_rows:
        rng = np.random.default_rng(seed)
        keep = max_rows / (n_a0 + n_b0)
        ra = rng.choice(len(ra), max(2, int(len(ra) * keep)), replace=False)
        rb = rng.choice(len(rb), max(2, int(len(rb) * keep)), replace=False)
        ra = [a.patients[i] for i in ra]
        rb = [b.patients[i] for i in rb]
    X = np.vstack([z for _, z in ra] + [z for _, z in rb])
    n_a = sum(len(z) for _, z in ra)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Xs = (X - mu) / sd
    sq = np.maximum((Xs * Xs).sum(1)[:, None] + (Xs * Xs).sum(1)[None, :]
                    - 2.0 * Xs @ Xs.T, 0.0)
    med = float(np.median(sq))
    K = np.exp(-sq / max(med, 1e-12))
    labels = np.zeros(len(X), dtype=bool)
    labels[:n_a] = True
    Z = permutation_labels(np.arange(len(X)), labels.astype(int), n_perm, seed)
    stats = mmd2_from_gram(K, Z)
    p = (1.0 + float(np.sum(stats[1:] >= stats[0]))) / (n_perm + 1.0)
    return float(stats[0]), p
