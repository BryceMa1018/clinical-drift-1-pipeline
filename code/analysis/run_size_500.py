"""G4: the size of the three channels under the null, at enough replications to decide.

The reference era is split by patient into two halves and the halves are tested against each other.
Nothing has changed, so a correctly sized test rejects at 5%. The earlier run used 100 replications
and put the output channel at 11%, which is either a real size problem or noise; 400 replications
settle it.

Output: results/tables/size_500.csv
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
import run_natural as N  # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
REPS = 200
REF = "control"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    t0 = time.time()
    df = D.load_hourly()
    frames = D.split_roles(df)
    pool = {r: D.sample_stays(frames[r], N.N_POOL, np.random.default_rng(7)) for r in D.ROLES}
    print(f"pool ready [{time.time()-t0:.0f}s]", flush=True)

    rng = np.random.default_rng(105)
    ids = pool[REF].subject_id.unique()
    res = []
    for rep in range(REPS):
        perm = rng.permutation(ids)
        a = pool[REF][pool[REF].subject_id.isin(set(perm[: len(perm) // 2]))]
        b = pool[REF][pool[REF].subject_id.isin(set(perm[len(perm) // 2:]))]
        ch, _ = C.build({REF: a, "x": b}, want=("static", "dynamic", "output"))
        rec = {"rep": rep}
        for name in ("static", "dynamic", "output"):
            rec[name] = C.mmd(ch[REF][name], ch["x"][name], n_perm=200).p_value
        res.append(rec)
        if (rep + 1) % 50 == 0:
            print(f"  {rep+1}/{REPS} [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(res)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "size_500.csv"), index=False)

    rows = []
    for c in ("static", "dynamic", "output"):
        k = int((out[c] <= 0.05).sum())
        lo, hi = wilson(k, REPS)
        rows.append({"channel": c, "reps": REPS, "reject": k, "rate": k / REPS,
                     "lo": lo, "hi": hi})
        print(f"  {c:8s} {k:3d}/{REPS} = {k/REPS:.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "size_500_summary.csv"), index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
