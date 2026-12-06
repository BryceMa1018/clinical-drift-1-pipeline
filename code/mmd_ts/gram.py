"""Numerically stable pairwise quantities shared by all kernels."""

from __future__ import annotations

import numpy as np

__all__ = ["sqdist_blocked", "median_heuristic", "trapezoid_weights"]


def sqdist_blocked(A: np.ndarray, block: int = 512) -> np.ndarray:
    """Pairwise squared Euclidean distances, computed in row blocks.

    ``A`` is (n, p). The result is (n, n) float64. Blocking keeps the peak memory at
    ``block * n`` instead of ``n * n`` intermediate values, which matters once n is in
    the thousands.
    """
    A = np.ascontiguousarray(A, dtype=np.float64)
    n = A.shape[0]
    sq = np.einsum("ij,ij->i", A, A)
    D = np.empty((n, n), dtype=np.float64)
    for a0 in range(0, n, block):
        a1 = min(a0 + block, n)
        d2 = sq[a0:a1, None] + sq[None, :] - 2.0 * (A[a0:a1] @ A.T)
        np.maximum(d2, 0.0, out=d2)
        D[a0:a1] = d2
    return D


def median_heuristic(D: np.ndarray, max_pairs: int = 2_000_000, seed: int = 0) -> float:
    """Median of the off-diagonal distances in a squared-distance matrix.

    The full upper triangle needs O(n^2) memory, which is 200 MB of indices alone for
    n = 5000, so above ``max_pairs`` we evaluate the median on a random subset of
    pairs. The subsampling only needs to be label-blind, which it is (it depends on
    no group information), so the permutation test stays exact.
    """
    n = D.shape[0]
    if n < 2:
        raise ValueError("need at least 2 samples to estimate a bandwidth")
    total = n * (n - 1) // 2
    if total <= max_pairs:
        iu = np.triu_indices(n, 1)
        vals = np.sqrt(np.maximum(D[iu], 0.0))
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        keep = i != j
        vals = np.sqrt(np.maximum(D[i[keep], j[keep]], 0.0))
    s = float(np.median(vals))
    return s if s > 1e-12 else 1.0


def trapezoid_weights(n: int, step: float) -> np.ndarray:
    """Trapezoidal quadrature weights for a uniform grid of ``n`` nodes."""
    w = np.ones(n)
    if n > 1:
        w[0] = w[-1] = 0.5
    return w * step
