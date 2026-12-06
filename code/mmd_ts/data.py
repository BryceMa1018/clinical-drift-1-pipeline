"""Ingestion and validation of ragged longitudinal data.

The canonical on-disk format is a *long table*: one row per (admission, hour), with a
patient identifier, a stay identifier, an integer hour, and one column per feature.
One row per patient is not supported on purpose: it forces a fixed window and hides
the hour-level data that has to be audited.

In memory a cohort is a :class:`Patients` object holding, for every admission, a pair

    (t_i, Z_i)   with t_i in R^{T_i} strictly increasing and Z_i in R^{T_i x d}

where ``T_i`` may differ from admission to admission. Nothing downstream ever assumes
``T_i`` is the same.

Every failure that would otherwise produce a silently wrong p-value is raised here:
non-finite values, duplicated timestamps, empty or too-short trajectories, and
inconsistent feature counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

__all__ = ["Patients", "from_long_frame", "from_arrays"]


@dataclass
class Patients:
    """A cohort of ragged trajectories."""

    patients: list[tuple[np.ndarray, np.ndarray]]
    feature_names: list[str]
    entities: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))
    admissions: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))

    def __len__(self) -> int:
        return len(self.patients)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def subset(self, idx: Sequence[int] | np.ndarray) -> "Patients":
        idx = np.asarray(idx)
        return Patients(
            patients=[self.patients[i] for i in idx],
            feature_names=list(self.feature_names),
            entities=self.entities[idx] if self.entities.size else self.entities,
            admissions=self.admissions[idx] if self.admissions.size else self.admissions,
        )

    def __add__(self, other: "Patients") -> "Patients":
        if self.feature_names != other.feature_names:
            raise ValueError("cannot concatenate cohorts with different feature sets")
        return Patients(
            patients=self.patients + other.patients,
            feature_names=list(self.feature_names),
            entities=np.concatenate([self.entities, other.entities]),
            admissions=np.concatenate([self.admissions, other.admissions]),
        )

    def length_summary(self) -> dict:
        lengths = np.array([len(t) for t, _ in self.patients])
        last = np.array([t[-1] for t, _ in self.patients])
        return {
            "n": int(lengths.size),
            "n_points": int(lengths.sum()),
            "len_min": float(lengths.min()),
            "len_median": float(np.median(lengths)),
            "len_max": float(lengths.max()),
            "last_min": float(last.min()),
            "last_median": float(np.median(last)),
            "last_max": float(last.max()),
        }


def _validate(patients: list[tuple[np.ndarray, np.ndarray]], d: int, min_len: int) -> None:
    if not patients:
        raise ValueError("empty cohort")
    for i, (t, z) in enumerate(patients):
        if t.ndim != 1 or z.ndim != 2:
            raise ValueError(f"admission {i}: expected t of shape (T,) and Z of shape (T,d)")
        if z.shape[0] != t.shape[0]:
            raise ValueError(f"admission {i}: {t.shape[0]} timestamps but {z.shape[0]} rows")
        if z.shape[1] != d:
            raise ValueError(f"admission {i}: {z.shape[1]} features, expected {d}")
        if t.size < min_len:
            raise ValueError(
                f"admission {i}: only {t.size} observations, min_len is {min_len}"
            )
        if not np.all(np.isfinite(t)):
            raise ValueError(f"admission {i}: non-finite timestamps")
        if not np.all(np.isfinite(z)):
            n_bad = int((~np.isfinite(z)).sum())
            raise ValueError(
                f"admission {i}: {n_bad} non-finite feature values. Fill or drop them "
                f"before calling; a NaN silently turns the statistic into NaN and the "
                f"permutation p-value into 1/(n_perm+1)."
            )
        if np.any(np.diff(t) <= 0):
            raise ValueError(
                f"admission {i}: timestamps must be strictly increasing "
                f"(duplicates are not orderable, and np.interp is undefined on them)"
            )


def from_arrays(
    arrays: Iterable[tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
    min_len: int = 3,
) -> Patients:
    """Build a cohort from an iterable of (t, Z) pairs."""
    feature_names = list(feature_names)
    d = len(feature_names)
    patients = []
    for t, z in arrays:
        t = np.asarray(t, dtype=np.float64).ravel()
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            z = z[:, None]
        order = np.argsort(t, kind="stable")
        patients.append((t[order], z[order]))
    _validate(patients, d, min_len)
    n = len(patients)
    return Patients(
        patients=patients,
        feature_names=feature_names,
        entities=np.arange(n, dtype=object),
        admissions=np.arange(n, dtype=object),
    )


def from_long_frame(
    df,
    value_cols: Sequence[str],
    entity_col: str = "subject_id",
    admission_col: str | None = None,
    time_col: str = "hour",
    min_len: int = 3,
) -> Patients:
    """Convert a long table (one row per admission-hour) into a cohort.

    Parameters
    ----------
    df : pandas.DataFrame
    value_cols : columns holding the features, in a fixed order (same for both cohorts)
    entity_col : the unit of permutation, e.g. ``subject_id``
    admission_col : one trajectory, e.g. ``stay_id``. Defaults to ``entity_col``.
    time_col : integer hours since ICU admission, starting at 0
    min_len : reject admissions with fewer observations than this

    Returns
    -------
    Patients
    """
    import pandas as pd  # local import keeps the core numpy-only

    admission_col = admission_col or entity_col
    value_cols = list(value_cols)
    missing = [c for c in [entity_col, admission_col, time_col, *value_cols] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found in frame: {missing}")

    if not pd.api.types.is_numeric_dtype(df[time_col]):
        raise TypeError(f"{time_col!r} must be numeric hours, not {df[time_col].dtype}")

    patients, ents, adms = [], [], []
    for (ent, adm), g in df.groupby([entity_col, admission_col], sort=False):
        g = g.sort_values(time_col, kind="stable")
        t = g[time_col].to_numpy(dtype=np.float64)
        z = g[value_cols].to_numpy(dtype=np.float64)
        # Check before the validator, so the error message can name the admission.
        bad = ~np.isfinite(z)
        if bad.any():
            cols = [value_cols[j] for j in np.where(bad.any(0))[0]]
            raise ValueError(
                f"admission {adm!r}: non-finite values in {cols}. "
                f"Fill or drop them upstream."
            )
        if np.any(np.diff(t) <= 0):
            dup = t[np.diff(t) <= 0]
            raise ValueError(
                f"admission {adm!r}: duplicated or non-increasing {time_col} {dup[:3]}"
            )
        if t.size < min_len:
            raise ValueError(f"admission {adm!r}: only {t.size} hours, min_len is {min_len}")
        patients.append((t, z))
        ents.append(ent)
        adms.append(adm)

    _validate(patients, len(value_cols), min_len)
    return Patients(
        patients=patients,
        feature_names=value_cols,
        entities=np.asarray(ents, dtype=object),
        admissions=np.asarray(adms, dtype=object),
    )
