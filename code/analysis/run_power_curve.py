"""G3: the power curve, on real trajectories with a shift of known size.

The batch is the reference era with a controlled perturbation: a fixed number of dynamic features
is displaced by delta standard deviations at every observed hour. Because the perturbation is
applied to real trajectories, the base distribution is the clinical one rather than a Gaussian
stand-in, and delta is interpretable in the units the monitor actually sees.

The Gram is built once per delta over 400 reference and 400 displaced admissions; every draw only
slices it and permutes labels. That keeps the cost at five Gram matrices rather than one per cell.

Output: results/tables/power_curve.csv
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
P2 = os.path.join(os.path.dirname(REPO), "paper2_drift_not_harm", "code")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, P2)
sys.path.insert(0, os.path.join(P2, "analysis"))
warnings.filterwarnings("ignore")

from mmd_ts.test import mmd2_from_gram  # noqa: E402
from mmd_ts.kernels import l2_kernel  # noqa: E402

from analysis import data as D  # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
ROLE = "control"
N_SIDE = 400
SIZES = (50, 100, 200, 400)
DELTAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
N_FEATURES_SHIFTED = 10
DRAWS = 100
PERM = 200
ALPHA = 0.05
SEED = 20260403


def build_patients(frame, cols):
    """one Patient object over the given stays, hourly grid"""
    from mmd_ts import Patients
    pts = []
    for _, g in frame.sort_values(["stay_id", "hr"]).groupby("stay_id", sort=False):
        t = g.hr.to_numpy(np.float64)
        z = g[cols].to_numpy(np.float32)
        if len(t) >= 2:
            pts.append((t, z))
    return Patients(pts, list(cols))


def draw_lengths_mask(frame, rng, n):
    ids = frame.stay_id.unique()
    pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
    return frame[frame.stay_id.isin(set(pick))]


def main():
    t0 = time.time()
    torch_free = True
    df = D.load_hourly()
    cols = D.dynamic_columns()
    # the monitor's own imputation: forward fill inside the stay, then the cohort median
    prepared, _ = D.prepare(df[df.role == ROLE].copy(), cols)
    frame = prepared[prepared.evaluation_eligible].copy()
    bad = frame[cols].isna().to_numpy().any()
    print(f"base: {frame.stay_id.nunique()} stays, {len(cols)} dynamic columns, "
          f"NaN remaining: {bad}", flush=True)
    assert not bad, "imputation left NaNs; the kernel would be poisoned"

    rng = np.random.default_rng(SEED)
    ids = frame.stay_id.unique().copy()
    rng.shuffle(ids)
    ref_ids = set(ids[:N_SIDE])
    src_ids = set(ids[N_SIDE:2 * N_SIDE])
    ref = frame[frame.stay_id.isin(ref_ids)].copy()
    src = frame[frame.stay_id.isin(src_ids)].copy()

    shift_cols = cols[:N_FEATURES_SHIFTED]
    # standardise with the reference so delta is in standard deviations
    mu = ref[shift_cols].mean()
    sd = ref[shift_cols].std().replace(0, 1.0)
    ref_z = ref.copy()
    ref_z[shift_cols] = (ref_z[shift_cols] - mu) / sd
    src_z = src.copy()
    src_z[shift_cols] = (src_z[shift_cols] - mu) / sd

    ref_p = build_patients(ref_z, cols)
    rows = []
    for delta in DELTAS:
        bat_z = src_z.copy()
        bat_z[shift_cols] = bat_z[shift_cols] + delta
        bat_p = build_patients(bat_z, cols)
        pooled = type(ref_p)(ref_p.patients + bat_p.patients, ref_p.feature_names)
        K, _ = l2_kernel(pooled, coverage_power=4.0)
        if not np.isfinite(K).all():
            raise RuntimeError(f"non-finite Gram at delta={delta}")
        n_ref = len(ref_p)
        print(f"  delta {delta:.1f}: gram {K.shape} [{time.time()-t0:.0f}s]", flush=True)

        for n in SIZES:
            if n > n_ref:
                continue
            hits = 0
            for _ in range(DRAWS):
                a = rng.choice(n_ref, size=n, replace=False)
                b = rng.choice(len(bat_p), size=n, replace=False) + n_ref
                idx = np.concatenate([a, b])
                sub = K[np.ix_(idx, idx)]
                Z = np.zeros((PERM + 1, len(idx)), dtype=bool)
                Z[0, :n] = True
                for i in range(1, PERM + 1):
                    z = Z[0].copy()
                    rng.shuffle(z)
                    Z[i] = z
                st = mmd2_from_gram(sub, Z)
                hits += (1.0 + np.sum(st[1:] >= st[0])) / (PERM + 1.0) <= ALPHA
            rows.append({"delta": delta, "n_side": n, "draws": DRAWS,
                         "detect": hits / DRAWS})
            print(f"    delta {delta:.1f} n {n:3d}: {hits/DRAWS:.2f}", flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "power_curve.csv"), index=False)
    print("\n" + out.pivot(index="delta", columns="n_side", values="detect").round(2).to_string())
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
