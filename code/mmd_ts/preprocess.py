"""Preprocessing shared by every kernel: scaling, the comparison window, quadrature.

Two rules make the permutation test exact, and both are enforced here:

1. Every quantity used to build the kernel (feature scaling, the window, the quadrature
   grid, the coverage weights, the bandwidth) must be computed from the *pooled* cohort
   and must not depend on the group labels. Pooled statistics are invariant under a
   relabelling of the patients, so the permutation null is untouched.
2. The comparison window must be an explicit decision. If it is inferred, the inference
   is reported as a warning and as a diagnostic, never applied silently.
"""

from __future__ import annotations

import warnings

import numpy as np

from .data import Patients
from .gram import trapezoid_weights

__all__ = [
    "pooled_standardize",
    "resolve_window",
    "coverage_curve",
    "build_weights",
    "design_matrix",
]


def pooled_standardize(patients: Patients) -> tuple[Patients, np.ndarray, np.ndarray]:
    """z-score every feature over all hourly points of the pooled cohort.

    Constant features get unit scale instead of a division by zero.
    """
    allz = np.vstack([z for _, z in patients.patients])
    mu = allz.mean(axis=0)
    sd = allz.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    scaled = [(t, (z - mu) / sd) for t, z in patients.patients]
    return Patients(scaled, list(patients.feature_names), patients.entities,
                    patients.admissions), mu, sd


def resolve_window(
    patients: Patients,
    window: float | None = None,
    rule: str = "median",
    quantile: float = 0.5,
    min_coverage: float = 0.5,
) -> tuple[float, dict]:
    """Decide the comparison window ``T*`` and report what it costs.

    ``T*`` is the interval on which every trajectory is compared. It must be a single
    number for the pooled cohort, otherwise the inner product is undefined. Choosing it
    is a modelling decision, so an inferred window always warns.

    Returns
    -------
    (window, diagnostics)
    """
    last = np.array([t[-1] for t, _ in patients.patients])
    inferred = window is None
    if inferred:
        if rule == "median":
            window = float(np.median(last))
        elif rule == "min":
            window = float(last.min())
        elif rule == "quantile":
            window = float(np.quantile(last, quantile))
        else:
            raise ValueError(f"unknown window rule {rule!r}")
        warnings.warn(
            f"comparison window inferred from the data as {window:g} h "
            f"(rule={rule!r}); pass window=<hours> to control it explicitly",
            stacklevel=3,
        )
    window = float(window)
    coverage = float(np.mean(last >= window))
    diag = {
        "window": window,
        "window_inferred": bool(inferred),
        "coverage_at_window": coverage,
        "n_clamped": int(np.sum(last < window)),
        "n_total": int(last.size),
    }
    if coverage < min_coverage:
        warnings.warn(
            f"only {coverage:.0%} of admissions are observed out to {window:g} h; the "
            f"rest are held at their last observed value beyond their discharge",
            stacklevel=3,
        )
    return window, diag


def coverage_curve(last_times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Fraction of admissions still observed at each grid point."""
    return np.mean(last_times[:, None] >= grid[None, :], axis=0)


def build_weights(
    grid: np.ndarray,
    step: float,
    last_times: np.ndarray,
    coverage_power: float = 4.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Quadrature weights, optionally down-weighting the sparse tail.

    ``w(t) = trapezoid(t) * coverage(t) ** coverage_power``. The coverage factor is a
    fixed, label-blind function of t, so the weighted inner product stays a genuine
    inner product (hence the kernel stays positive definite), while the fabricated
    hold-last segment beyond a patient's discharge stops dominating the distance.
    """
    w = trapezoid_weights(grid.size, step)
    if not coverage_power:
        return w, None
    cov = coverage_curve(last_times, grid)
    w = w * cov ** float(coverage_power)
    return w, cov


def design_matrix(
    patients: Patients,
    grid: np.ndarray,
    weights: np.ndarray,
    channel_weights: np.ndarray | None = None,
    dtype=np.float64,
) -> np.ndarray:
    """Curves sampled on ``grid`` with each time slice scaled by ``sqrt(w)``.

    The returned (n, G*d) matrix is built so that a plain Euclidean inner product equals
    the weighted L2 inner product of the underlying curves. Building it is the only
    place where the trajectories are ever put on a common grid, and the grid is a
    quadrature device -- refining it improves the integral, it does not change the
    estimand.
    """
    d = patients.n_features
    sw = np.sqrt(np.maximum(weights, 0.0))
    A = np.empty((len(patients), grid.size * d), dtype=dtype)
    for i, (t, z) in enumerate(patients.patients):
        comp = np.empty((grid.size, d), dtype=dtype)
        for j in range(d):
            # np.interp clamps outside the observed range, i.e. hold-first / hold-last
            comp[:, j] = np.interp(grid, t, z[:, j]).astype(dtype)
        if channel_weights is not None:
            comp *= np.asarray(channel_weights, dtype=dtype)[None, :]
        comp *= sw[:, None]
        A[i] = comp.ravel()
    return A
