"""The MMD two-sample test and its permutation null.

The Gram matrix is built once, then the statistic for any labelling is a quadratic form
in the 0/1 label vector, so a whole batch of permutations is evaluated with one matrix
product per block:

    Z : (B, n)  indicator matrix, row 0 is the observed labelling
    n1, n2      per-row group sizes (they need not be constant: when permutations are
                done at the patient level, one patient contributes several admissions)

    s11 = sum((Z K) * Z)          s22 = sum(((1-Z) K) * (1-Z)
    s12 = sum((Z K) * (1-Z))

    unbiased : (s11 - diag1) / (n1 (n1-1)) + (s22 - diag2) / (n2 (n2-1)) - 2 s12/(n1 n2)
    biased   :  s11 / n1^2 + s22 / n2^2 - 2 s12/(n1 n2)

Permuting at the patient level, rather than the admission level, keeps the within-patient
dependence intact; that is what makes the test exact for clustered data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Patients
from .kernels import bag_kernel, flat_kernel, l2_kernel

__all__ = ["DriftResult", "DriftTester", "mmd2_from_gram", "permutation_labels"]

_KERNELS = {"l2": l2_kernel, "bag": bag_kernel, "flat": flat_kernel}


def mmd2_from_gram(K: np.ndarray, Z: np.ndarray, unbiased: bool = True,
                   block: int = 1024) -> np.ndarray:
    """MMD^2 for a batch of labellings.

    Parameters
    ----------
    K : (n, n) Gram matrix over all admissions.
    Z : (B, n) 0/1 (or boolean) indicator; entry 1 means "belongs to the reference
        cohort". Rows may have different numbers of ones.

    Returns
    -------
    (B,) array of MMD^2 values. With ``unbiased=True`` these can be slightly negative.
    """
    K = np.asarray(K, dtype=np.float64)
    Z = np.asarray(Z)
    if Z.ndim == 1:
        Z = Z[None, :]
    n = K.shape[0]
    if Z.shape[1] != n:
        raise ValueError("K and Z disagree on the number of admissions")

    out = np.empty(Z.shape[0], dtype=np.float64)
    dg = np.diag(K)
    for a in range(0, Z.shape[0], block):
        b = min(a + block, Z.shape[0])
        Zb = Z[a:b].astype(np.float64)
        n1 = Zb.sum(axis=1)
        n2 = n - n1
        if np.any(n1 < 2) or np.any(n2 < 2):
            raise ValueError("each cohort needs at least 2 admissions in every labelling")

        P = Zb @ K
        Q = (1.0 - Zb) @ K
        s11 = np.einsum("ij,ij->i", P, Zb)
        s22 = np.einsum("ij,ij->i", Q, 1.0 - Zb)
        s12 = np.einsum("ij,ij->i", P, 1.0 - Zb)

        if unbiased:
            diag1 = Zb @ dg
            diag2 = (1.0 - Zb) @ dg
            m11 = (s11 - diag1) / (n1 * (n1 - 1.0))
            m22 = (s22 - diag2) / (n2 * (n2 - 1.0))
        else:
            m11 = s11 / n1 ** 2
            m22 = s22 / n2 ** 2
        out[a:b] = m11 + m22 - 2.0 * s12 / (n1 * n2)
    return out


def permutation_labels(
    entity_index: np.ndarray,
    labels: np.ndarray,
    n_perm: int,
    seed: int = 0,
) -> np.ndarray:
    """Permute labels at the patient level and expand them to admissions.

    ``entity_index`` maps admission -> patient index, ``labels`` gives the (0/1) group of
    every patient. Returns a boolean (n_perm + 1, n_admissions) matrix whose row 0 is the
    observed labelling.
    """
    entity_index = np.asarray(entity_index)
    labels = np.asarray(labels).astype(bool)
    rng = np.random.default_rng(seed)
    B = rng.permuted(np.tile(labels, (n_perm, 1)), axis=1)   # (n_perm, n_entities)
    Z = np.empty((n_perm + 1, entity_index.size), dtype=bool)
    Z[0] = labels[entity_index]
    Z[1:] = B[:, entity_index]
    return Z


@dataclass
class DriftResult:
    """Outcome of one two-sample drift test."""

    statistic: float
    p_value: float
    n_ref: int
    n_target: int
    kernel: str
    n_perm: int
    info: dict = field(default_factory=dict)
    null: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        return self.p_value <= self.diagnostics.get("alpha", 0.05)

    def summary(self) -> dict:
        d = {
            "statistic": self.statistic,
            "p_value": self.p_value,
            "n_ref": self.n_ref,
            "n_target": self.n_target,
            "kernel": self.kernel,
            "n_perm": self.n_perm,
        }
        d.update(self.info)
        d.update(self.diagnostics)
        return d

    def __repr__(self) -> str:
        return (f"DriftResult(kernel={self.kernel!r}, statistic={self.statistic:.6g}, "
                f"p={self.p_value:.4g}, n_ref={self.n_ref}, n_target={self.n_target})")


class DriftTester:
    """Configured two-sample drift test on ragged trajectories.

    Example
    -------
    >>> tester = DriftTester(kernel="l2", window=48.0, n_perm=10000, seed=0)
    >>> result = tester.compare(reference, target)
    >>> result.p_value
    """

    def __init__(
        self,
        kernel: str = "l2",
        n_perm: int = 10_000,
        seed: int = 0,
        unbiased: bool = True,
        alpha: float = 0.05,
        **kernel_kwargs,
    ):
        if kernel not in _KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}; choose from {sorted(_KERNELS)}")
        self.kernel = kernel
        self.n_perm = int(n_perm)
        self.seed = int(seed)
        self.unbiased = bool(unbiased)
        self.alpha = float(alpha)
        self.kernel_kwargs = kernel_kwargs

    # -- internal ---------------------------------------------------------------
    def _gram(self, pooled: Patients, **overrides) -> tuple[np.ndarray, dict]:
        kw = {**self.kernel_kwargs, **overrides}
        return _KERNELS[self.kernel](pooled, **kw)

    def _design(self, ref: Patients, tgt: Patients):
        """Pool the two cohorts and derive the patient-level labelling.

        Permuting whole patients (rather than admissions) keeps the within-patient
        dependence intact, which is what makes the permutation null exact when a patient
        contributes several admissions.
        """
        pooled = ref + tgt
        ent = np.concatenate([ref.entities, tgt.entities])
        uniq, entity_index = np.unique(ent, return_inverse=True)

        ref_pos = np.unique(entity_index[: len(ref)])
        tgt_pos = np.unique(entity_index[len(ref):])
        overlap = np.intersect1d(ref_pos, tgt_pos)
        if overlap.size:
            raise ValueError(
                f"{overlap.size} patient(s) appear in both cohorts "
                f"(e.g. {uniq[overlap[0]]!r}); the two cohorts must be disjoint"
            )
        ent_labels = np.zeros(uniq.size, dtype=bool)
        ent_labels[ref_pos] = True
        return pooled, entity_index, ent_labels

    # -- public -----------------------------------------------------------------
    def compare(self, ref: Patients, tgt: Patients, return_null: bool = False,
                **kernel_kwargs) -> DriftResult:
        """Test whether the two cohorts have the same trajectory law."""
        if len(ref) < 2 or len(tgt) < 2:
            raise ValueError("each cohort needs at least 2 admissions")
        pooled, entity_index, ent_labels = self._design(ref, tgt)
        if ent_labels.sum() < 2 or (~ent_labels).sum() < 2:
            raise ValueError("each cohort needs at least 2 distinct patients")

        K, info = self._gram(pooled, **kernel_kwargs)
        Z = permutation_labels(entity_index, ent_labels, self.n_perm, self.seed)
        stats = mmd2_from_gram(K, Z, unbiased=self.unbiased)

        obs = float(stats[0])
        null = stats[1:]
        if not np.isfinite(obs) or not np.all(np.isfinite(null)):
            raise FloatingPointError(
                "non-finite test statistic; check the inputs for constant features "
                "and degenerate trajectories"
            )
        p = (1.0 + float(np.sum(null >= obs))) / (self.n_perm + 1.0)

        return DriftResult(
            statistic=obs,
            p_value=p,
            n_ref=len(ref),
            n_target=len(tgt),
            kernel=self.kernel,
            n_perm=self.n_perm,
            info=info,
            null=null if return_null else None,
            diagnostics={
                "alpha": self.alpha,
                "n_entities": int(ent_labels.size),
                "n_entities_ref": int(ent_labels.sum()),
                "n_entities_target": int((~ent_labels).sum()),
                "unbiased": self.unbiased,
                "seed": self.seed,
            },
        )
