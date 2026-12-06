"""Localisation: which variables drifted, and when.

Both scanners reuse the *same* patient-level permutations as the global test, then apply
a Westfall-Young step-down correction across the family. The two families (variables,
time windows) are corrected separately: they answer different questions and should be
reported separately.

A significant variable is one whose *whole trajectory law* changed, not merely its mean:
the test compares one-dimensional curves, so a variance change or a change in timing is
detected as well.
"""

from __future__ import annotations

import numpy as np

from .data import Patients
from .gram import median_heuristic, sqdist_blocked
from .multiple import max_t_adjust
from .preprocess import build_weights, design_matrix, pooled_standardize, resolve_window
from .test import mmd2_from_gram, permutation_labels

__all__ = ["localize_variables", "localize_windows"]


def _slice_feature(patients: Patients, j: int) -> Patients:
    return Patients(
        [(t, z[:, [j]]) for t, z in patients.patients],
        [patients.feature_names[j]],
        patients.entities,
        patients.admissions,
    )


def localize_variables(tester, ref: Patients, tgt: Patients, features=None):
    """Per-variable MMD with family-wise error control.

    Returns a DataFrame with columns: feature, statistic, p_value, p_adjusted, rank.
    """
    import pandas as pd

    pooled, entity_index, ent_labels = tester._design(ref, tgt)
    Z = permutation_labels(entity_index, ent_labels, tester.n_perm, tester.seed)

    idx = range(pooled.n_features) if features is None else [
        pooled.feature_names.index(f) for f in features
    ]
    stats = np.empty((tester.n_perm + 1, len(list(idx))))
    names = []
    for col, j in enumerate(idx):
        one = _slice_feature(pooled, j)
        K, _ = tester._gram(one)
        stats[:, col] = mmd2_from_gram(K, Z, unbiased=tester.unbiased)
        names.append(pooled.feature_names[j])

    observed = stats[0]
    permuted = stats[1:]
    p_adj, p_global = max_t_adjust(observed, permuted)
    p_raw = (1.0 + np.sum(permuted >= observed[None, :], axis=0)) / (tester.n_perm + 1.0)

    order = np.argsort(-observed)
    rank = np.empty(len(names), dtype=int)
    rank[order] = np.arange(1, len(names) + 1)

    df = pd.DataFrame({
        "feature": names,
        "statistic": observed,
        "p_value": p_raw,
        "p_adjusted": p_adj,
        "rank": rank,
    }).sort_values("rank").reset_index(drop=True)
    df.attrs["p_global"] = p_global
    df.attrs["n_perm"] = tester.n_perm
    return df


def localize_windows(tester, ref: Patients, tgt: Patients, edges=None):
    """Test the same curves restricted to sub-intervals of ``[0, T*]``.

    Only implemented for ``kernel="l2"``: the statistic for a window is the MMD induced by
    the same weighted L2 inner product restricted to that sub-interval, which is obtained
    by slicing the columns of the design matrix that correspond to those hours. Patients
    discharged before the window contribute their held-last value, exactly as in the
    global test.

    Returns a DataFrame with columns: t_start, t_end, statistic, p_value, p_adjusted.
    """
    import pandas as pd

    if tester.kernel != "l2":
        raise NotImplementedError("window localisation is only defined for kernel='l2'")

    pooled, entity_index, ent_labels = tester._design(ref, tgt)
    pooled, _, _ = pooled_standardize(pooled)

    kw = tester.kernel_kwargs
    window, _ = resolve_window(pooled, kw.get("window"))
    step = float(kw.get("step", 0.5))
    coverage_power = float(kw.get("coverage_power", 4.0))

    grid = np.arange(0.0, window + 1e-9, step)
    last = np.array([t[-1] for t, _ in pooled.patients])
    w, _ = build_weights(grid, step, last, coverage_power)
    A = design_matrix(pooled, grid, w)
    n, d = len(pooled), pooled.n_features
    A3 = A.reshape(n, grid.size, d)

    if edges is None:
        edges = [0.0, 6.0, 12.0, 24.0, window]
    edges = [float(e) for e in edges]
    if edges[0] != 0.0 or edges[-1] != window:
        raise ValueError("edges must start at 0 and end at the comparison window")

    Z = permutation_labels(entity_index, ent_labels, tester.n_perm, tester.seed)
    stats = np.empty((tester.n_perm + 1, len(edges) - 1))
    rows = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        cols = (grid >= a) & (grid < b)
        if cols.sum() < 2:
            raise ValueError(f"window [{a}, {b}) contains fewer than 2 quadrature nodes")
        As = np.ascontiguousarray(A3[:, cols, :].reshape(n, -1))
        D = sqdist_blocked(As)
        sigma = median_heuristic(D)
        K = np.exp(-D / (2.0 * sigma ** 2))
        np.fill_diagonal(K, 1.0)
        stats[:, i] = mmd2_from_gram(K, Z, unbiased=tester.unbiased)
        rows.append({"t_start": a, "t_end": b})

    observed = stats[0]
    permuted = stats[1:]
    p_adj, p_global = max_t_adjust(observed, permuted)
    p_raw = (1.0 + np.sum(permuted >= observed[None, :], axis=0)) / (tester.n_perm + 1.0)

    df = pd.DataFrame(rows)
    df["statistic"] = observed
    df["p_value"] = p_raw
    df["p_adjusted"] = p_adj
    df.attrs["p_global"] = p_global
    df.attrs["n_perm"] = tester.n_perm
    return df
