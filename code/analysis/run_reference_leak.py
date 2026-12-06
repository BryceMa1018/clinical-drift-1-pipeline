"""G5: how much narrower is the null when it is drawn from the reference split itself?

The calibration stream has to be disjoint from the reference set. The reason usually given is
contamination; the reason that actually bites here is narrower: a window drawn from inside the
reference looks *closer* to it than an incoming batch does, so the spread of the batch statistic is
smaller and the threshold set from it is too low.

This quantifies the gap on the sepsis cohort: draw windows from the reference half and from the
monitoring half, compute MMD^2 against the same fixed reference each time, and compare the spreads.

Output: results/tables/reference_leak.csv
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

from analysis import channels as C  # noqa: E402
from analysis import data as D  # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
ROLE = "control"
N_REF = 300
N_WIN = 150
N_DRAW = 400
CHANNEL = "dynamic"
SEED = 20260404


def mmd2_block(K, ia, ib):
    A = K[np.ix_(ia, ia)]
    B = K[np.ix_(ib, ib)]
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    return ((A.sum() - np.trace(A)) / (n1 * (n1 - 1))
            + (B.sum() - np.trace(B)) / (n2 * (n2 - 1))
            - 2 * AB.sum() / (n1 * n2))


def gram(P):
    from mmd_ts.kernels import l2_kernel
    K, _ = l2_kernel(P, coverage_power=4.0)
    return K


def main():
    t0 = time.time()
    df = D.load_hourly()
    era = df[df.role == ROLE].copy()
    ids = era.subject_id.unique().copy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    ref_ids = set(ids[:N_REF])
    mon_ids = set(ids[N_REF:N_REF + 400])

    ref = era[era.subject_id.isin(ref_ids)]
    mon = era[era.subject_id.isin(mon_ids)]
    ch, _ = C.build({"ref": ref, "mon": mon}, want=(CHANNEL,))
    Pr, Pm = ch["ref"][CHANNEL], ch["mon"][CHANNEL]
    pooled = type(Pr)(Pr.patients + Pm.patients, Pr.feature_names)
    K = gram(pooled)
    nr = len(Pr)
    print(f"ref {nr} | pool {len(Pm)} | gram {K.shape} [{time.time()-t0:.0f}s]", flush=True)

    ia = np.arange(nr)
    rows = []
    for tag, pool, base in (("inside the reference", ia, 0),
                            ("outside, same era", np.arange(nr, K.shape[0]), nr)):
        vals = []
        for _ in range(N_DRAW):
            b = rng.choice(pool, size=N_WIN, replace=False)
            vals.append(mmd2_block(K, ia, b))
        vals = np.array(vals)
        rows.append({"source": tag, "n": N_DRAW, "mean": vals.mean(), "sd": vals.std(ddof=1),
                     "p05": np.quantile(vals, 0.05), "p95": np.quantile(vals, 0.95),
                     "p99": np.quantile(vals, 0.99)})
        print(f"  {tag:22s} mean {vals.mean():.6f}  sd {vals.std(ddof=1):.6f}"
              f"  p99 {np.quantile(vals,0.99):.6f}", flush=True)

    out = pd.DataFrame(rows)
    ratio = out.sd.iloc[0] / out.sd.iloc[1]
    out["sd_ratio_vs_outside"] = ratio
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "reference_leak.csv"), index=False)
    print(f"\nspread ratio inside/outside = {ratio:.3f}"
          f"  ({(ratio-1)*100:+.1f}% narrower inside)")
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
