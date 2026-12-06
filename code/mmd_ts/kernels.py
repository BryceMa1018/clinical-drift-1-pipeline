"""Kernels on ragged trajectories.

Every kernel returns a Gram matrix ``K`` with ``K[i, j] = k(admission_i, admission_j)``,
plus a dict of diagnostics. Correlations across admissions of the same patient are
ignored at this level and handled by permuting at the patient level in
:mod:`mmd_ts.test`.

Three kernels are provided:

``l2`` (default)
    The squared-exponential kernel on the Hilbert space ``L2_w([0, T*]; R^d)``,
    ``k(f, g) = exp(-||f - g||^2_w / (2 sigma^2))``. It is characteristic on a
    separable Hilbert space, so the induced MMD test is consistent. The ambient
    dimension never enters the formula.

``bag`` (control)
    ``k(i, j) = mean_{s,u} k0(z_is, z_ju)``, the inner product of the within-admission
    empirical measures. Needs no window and no interpolation, and is insensitive to how
    long an admission was observed -- but it ignores the temporal order, so it only sees
    changes in the distribution of hourly states, not in trajectory shape.

``flat`` (baseline, not recommended)
    Interpolate onto a common grid, flatten, RBF. Reproduced so that papers can report
    it as a baseline. On a fixed window it coincides numerically with ``l2``; padded to
    the longest stay it inflates the type-I error, which is exactly why it is a baseline
    and not the default.
"""

from __future__ import annotations

import numpy as np

from .data import Patients
from .gram import median_heuristic, sqdist_blocked
from .preprocess import (
    build_weights,
    coverage_curve,
    design_matrix,
    pooled_standardize,
    resolve_window,
)

__all__ = ["l2_kernel", "bag_kernel", "flat_kernel"]


def l2_kernel(
    patients: Patients,
    window: float | None = None,
    step: float = 0.5,
    sigma: float | str | None = "median",
    coverage_power: float = 4.0,
    channel_weights: np.ndarray | None = None,
    standardize: bool = True,
    window_rule: str = "median",
    feature_map: str = "linear",
    dtype=np.float64,
) -> tuple[np.ndarray, dict]:
    """Squared-exponential kernel on ``L2_w([0, T*])``.

    Parameters
    ----------
    window : comparison window in hours. Inferred (with a warning) if None.
    step : quadrature step. 0.5 h is exact for piecewise-linear curves on an hourly
        grid; it is a numerical device only.
    sigma : bandwidth of the squared-exponential kernel. ``"median"`` uses the median
        inter-admission distance of the pooled cohort, which is label-blind and
        therefore permutation-safe. Pass a float to freeze it across calls.
    coverage_power : exponent of the coverage weight. 0 disables the weighting.
    channel_weights : optional per-feature multipliers inside the inner product.
    feature_map : which admissible map ``T`` to apply before taking the L2 norm.

        ``"linear"``      T(f) = f. Compares first-order structure: level, trend,
                          within-channel shape. **This map is blind to a change that
                          preserves every channel's marginal law and only alters the
                          cross-channel dependence**, because the L2 norm sums over
                          channels and the change cancels in the sum.
        ``"quadratic"``   T(f) = ( f_c f_d )_{c <= d}. Compares second-order structure,
                          so the cross-channel covariance over time becomes part of the
                          distance; this is what detects physiological decoupling.
        ``"both"``        concatenation of the two.

        Any continuous injective ``T`` gives a characteristic kernel (Wynne & Duncan
        2020, Theorem 4), so all three are valid; they test different features of the
        law. Report them as separate views rather than assuming one dominates.
    """
    if feature_map not in ("linear", "quadratic", "both"):
        raise ValueError(f"unknown feature_map {feature_map!r}")
    if standardize:
        patients, _, _ = pooled_standardize(patients)

    window, diag = resolve_window(patients, window, rule=window_rule)
    grid = np.arange(0.0, window + 1e-9, step)
    last = np.array([t[-1] for t, _ in patients.patients])
    weights, cov = build_weights(grid, step, last, coverage_power)

    A = design_matrix(patients, grid, weights, channel_weights, dtype=dtype)
    if feature_map != "linear":
        n, d = len(patients), patients.n_features
        A3 = A.reshape(n, grid.size, d)
        iu = np.triu_indices(d)
        Q = A3[:, :, iu[0]] * A3[:, :, iu[1]]
        A = Q.reshape(n, -1) if feature_map == "quadratic" else np.hstack(
            [A, Q.reshape(n, -1)]
        )
    D = sqdist_blocked(A)

    if sigma is None or sigma == "median":
        sigma = median_heuristic(D)
    else:
        sigma = float(sigma)

    K = np.exp(-D / (2.0 * sigma ** 2))
    np.fill_diagonal(K, 1.0)
    info = {
        "kernel": "l2",
        "sigma": float(sigma),
        "window": window,
        "grid_points": int(grid.size),
        "quadrature_step": float(step),
        "dim_design": int(A.shape[1]),
        "feature_map": feature_map,
        **diag,
    }
    if cov is not None:
        info["coverage_min"] = float(cov.min())
        info["coverage_at_window"] = float(cov[-1]) if cov.size else float("nan")
    return K, info


def bag_kernel(
    patients: Patients,
    sigma: float | str | None = "median",
    max_points: int = 8000,
    chunk: int = 1024,
    standardize: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Kernel over the within-admission empirical measures of the hourly states.

    Computing it costs O(N^2) in the total number of hourly points ``N``, so above
    ``max_points`` each admission keeps an evenly spaced, deterministic subset of its
    hours. Subsampling is label-blind and keeps the kernel positive definite (it is the
    same construction on a subsampled empirical measure); it does change the estimand
    slightly, which is reported in the diagnostics.
    """
    if standardize:
        patients, _, _ = pooled_standardize(patients)

    Zs = [z for _, z in patients.patients]
    originals = np.array([len(z) for z in Zs])
    n = len(Zs)
    total = int(originals.sum())
    if total > max_points:
        per = max(2, max_points // n)
        Zs = [z[np.linspace(0, len(z) - 1, min(per, len(z))).round().astype(int)]
              for z in Zs]

    Z = np.vstack(Zs)
    lens = np.array([len(z) for z in Zs])
    N = Z.shape[0]

    if sigma is None or sigma == "median":
        rng = np.random.default_rng(seed)
        k = min(N, 1500)
        idx = rng.choice(N, size=k, replace=False)
        sub = Z[idx]
        d2 = sqdist_blocked(sub)
        sigma = median_heuristic(d2)
    else:
        sigma = float(sigma)

    W = np.zeros((n, N))
    s = 0
    for i, L in enumerate(lens):
        W[i, s:s + L] = 1.0 / L
        s += L

    acc = np.zeros((n, N))
    z2 = np.einsum("ij,ij->i", Z, Z)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        d2 = z2[a:b, None] + z2[None, :] - 2.0 * (Z[a:b] @ Z.T)
        np.maximum(d2, 0.0, out=d2)
        acc += W[:, a:b] @ np.exp(-d2 / (2.0 * sigma ** 2))
    K = acc @ W.T
    K = 0.5 * (K + K.T)

    info = {
        "kernel": "bag",
        "sigma": float(sigma),
        "n_hourly": int(N),
        "n_hourly_before_subsampling": total,
        "subsampled": bool(total > N),
        "points_per_admission": int(lens.min()),
    }
    return K, info


def flat_kernel(
    patients: Patients,
    window: float | None = None,
    step: float = 1.0,
    sigma: float | str | None = "median",
    pad_to_max: bool = False,
    standardize: bool = True,
    window_rule: str = "median",
) -> tuple[np.ndarray, dict]:
    """Baseline: interpolate onto a common grid, flatten, RBF.

    ``pad_to_max=True`` reproduces the common but biased practice of extending every
    admission to the longest stay in the cohort. It has no theoretical justification and
    inflates the type-I error whenever the two cohorts differ in length of stay and the
    features have a systematic time trend. It is here to be reported as a baseline.
    """
    if standardize:
        patients, _, _ = pooled_standardize(patients)

    if window is None:
        last = np.array([t[-1] for t, _ in patients.patients])
        if pad_to_max:
            window = float(last.max())
            diag = {"window": window, "window_inferred": True, "padded_to_max": True,
                    "coverage_at_window": float(np.mean(last >= window)),
                    "n_clamped": int(np.sum(last < window)), "n_total": int(last.size)}
        else:
            window, diag = resolve_window(patients, None, rule=window_rule)
    else:
        window = float(window)
        last = np.array([t[-1] for t, _ in patients.patients])
        diag = {"window": window, "window_inferred": False,
                "coverage_at_window": float(np.mean(last >= window)),
                "n_clamped": int(np.sum(last < window)), "n_total": int(last.size)}

    grid = np.arange(0.0, window + 1e-9, step)
    weights = np.ones(grid.size)
    A = design_matrix(patients, grid, weights)
    D = sqdist_blocked(A)
    sigma = median_heuristic(D) if (sigma is None or sigma == "median") else float(sigma)
    K = np.exp(-D / (2.0 * sigma ** 2))
    info = {"kernel": "flat", "sigma": float(sigma), "grid_points": int(grid.size),
            "dim_design": int(A.shape[1]), **diag}
    return K, info
