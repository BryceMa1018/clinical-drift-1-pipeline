"""Multiple testing across a family of related hypotheses.

Localising drift means testing many hypotheses at once: one per variable, or one per
time window. Reporting "every variable with p < 0.05" from 62 tests manufactures false
positives, so the family needs a correction.

The correction used here is the Westfall-Young step-down max-T procedure. It is
appropriate because the hypotheses are strongly dependent (the same patients, the same
permutations) and because it reuses the permutation null that is already being computed,
which makes it both exact and much more powerful than Bonferroni.
"""

from __future__ import annotations

import numpy as np

__all__ = ["max_t_adjust"]


def max_t_adjust(observed: np.ndarray, permuted: np.ndarray) -> tuple[np.ndarray, float]:
    """Westfall-Young step-down adjusted p-values.

    Parameters
    ----------
    observed : (k,) observed statistic for each hypothesis.
    permuted : (n_perm, k) statistic under each permutation. The *same* permutation must
        index every column, which is what makes the procedure valid under dependence.

    Returns
    -------
    (p_adjusted, p_global)
        ``p_adjusted`` controls the family-wise error rate across the k hypotheses;
        ``p_global`` tests the intersection hypothesis "no hypothesis drifted".

    Notes
    -----
    Step down: sort the hypotheses by decreasing observed statistic. For the j-th one,
    compare it with the permutation distribution of the maximum over hypotheses j..k,
    then enforce monotonicity so that a weaker hypothesis never looks more significant
    than a stronger one.
    """
    observed = np.asarray(observed, dtype=np.float64).ravel()
    permuted = np.asarray(permuted, dtype=np.float64)
    if permuted.ndim != 2 or permuted.shape[1] != observed.size:
        raise ValueError("permuted must have shape (n_perm, len(observed))")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(permuted)):
        raise ValueError("statistics must be finite")
    B = permuted.shape[0]

    order = np.argsort(-observed)
    P = permuted[:, order]                                    # columns in descending obs
    suffix_max = np.maximum.accumulate(P[:, ::-1], axis=1)[:, ::-1]
    p_sorted = (1.0 + np.sum(suffix_max >= observed[order][None, :], axis=0)) / (B + 1.0)
    p_sorted = np.maximum.accumulate(p_sorted)                # monotone in the ordering

    p_adjusted = np.empty_like(p_sorted)
    p_adjusted[order] = p_sorted

    p_global = (1.0 + float(np.sum(permuted.max(axis=1) >= observed.max()))) / (B + 1.0)
    return p_adjusted, p_global
