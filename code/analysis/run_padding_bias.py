"""G1: the padding bias, rebuilt from scratch.

A monitor is supposed to detect a change in the process that generates the trajectories. A change
in *how long* patients are observed is a nuisance: the same process, a shorter observation window.
A representation that carries the length into the statistic will alarm on it.

Every trajectory is drawn from the same generator, independent of its length, so there is **no
covariate drift by construction**. The only thing that differs between the reference set and the
batch is the length distribution.

Three representations of the same data:

    uniform    the kernel on L2_w with coverage_power = 0: the hold-last tail carries full weight,
               which is what padding to a common grid amounts to here
    coverage   the same kernel with coverage_power = 4, the default
    flat       interpolate to a common grid, flatten, RBF on the Euclidean distance

Each replication draws a fresh reference set and a fresh batch and computes one permutation
p-value per representation. The reported quantity is therefore a genuine rejection rate over
independent datasets, not Monte Carlo jitter of a single test.

Output: results/tables/padding_bias.csv
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))

from mmd_ts import Patients  # noqa: E402
from mmd_ts.kernels import flat_kernel, l2_kernel  # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
T_STAR = 48.0
D = 6
N = 80
REPS = 200
PERM = 200
ALPHA = 0.05
SEED = 20260402
STEP = 2.0


def generator(t, rng, scale=1.0):
    z = np.zeros((len(t), D))
    for k in range(1, 4):
        a = rng.normal(0.0, scale / np.sqrt(k), size=(1, D))
        z += a * np.sin(2 * np.pi * k * t / T_STAR)[:, None]
    return z + rng.normal(0.0, 0.05, size=z.shape)


def cohort(n, lengths, rng, scale=1.0):
    return Patients([(np.arange(0.0, L + 1e-9, 1.0), generator(np.arange(0.0, L + 1e-9, 1.0), rng, scale))
                     for L in lengths], [f"x{j}" for j in range(D)])


def draw_lengths(n, rng, median, sigma, cap=T_STAR):
    L = median * np.exp(rng.normal(0.0, sigma, size=n))
    return np.clip(np.round(L), 4, cap)


def mmd2(K, ia, ib):
    A = K[np.ix_(ia, ia)]
    B = K[np.ix_(ib, ib)]
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    return ((A.sum() - np.trace(A)) / (n1 * (n1 - 1))
            + (B.sum() - np.trace(B)) / (n2 * (n2 - 1))
            - 2 * AB.sum() / (n1 * n2))


def permutation_p(K, n1, rng, perms=PERM):
    pooled = np.arange(K.shape[0])
    obs = mmd2(K, pooled[:n1], pooled[n1:])
    cnt = 0
    for _ in range(perms):
        p = rng.permutation(pooled)
        cnt += mmd2(K, p[:n1], p[n1:]) >= obs
    return (cnt + 1) / (perms + 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def cell(name, truth, ref_len, bat_len, ref_scale, bat_scale, rng, reps=REPS):
    hits = {"uniform": 0, "coverage": 0, "flat": 0}
    for _ in range(reps):
        ref = cohort(N, draw_lengths(N, rng, *ref_len), rng, ref_scale)
        bat = cohort(N, draw_lengths(N, rng, *bat_len), rng, bat_scale)
        pooled = Patients(ref.patients + bat.patients, ref.feature_names)
        p = {}
        p["uniform"] = permutation_p(
            l2_kernel(pooled, window=T_STAR, step=STEP, coverage_power=0.0)[0], N, rng)
        p["coverage"] = permutation_p(
            l2_kernel(pooled, window=T_STAR, step=STEP, coverage_power=4.0)[0], N, rng)
        p["flat"] = permutation_p(flat_kernel(pooled, window=T_STAR, step=STEP)[0], N, rng)
        for k, v in p.items():
            hits[k] += v <= ALPHA
    out = []
    for k, h in hits.items():
        lo, hi = wilson(h, reps)
        out.append(dict(scenario=name, truth=truth, representation=k,
                        rate=h / reps, lo=lo, hi=hi, reps=reps))
        print(f"  {name:18s} {k:9s} {h/reps:.3f} [{lo:.2f},{hi:.2f}]", flush=True)
    return out


def main():
    """sweep the length shift; both controls run beside it"""
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []

    # the sweep: the process is identical, only the observation window shrinks
    for ratio in (1.0, 0.8, 0.6, 0.4, 0.25):
        rows += cell(f"length ratio {ratio:g}", "no covariate drift",
                     (30.0, 0.6), (30.0 * ratio, 0.6), 1.0, 1.0, rng)
        print(f"    [{time.time()-t0:.0f}s]", flush=True)

    # controls
    rows += cell("no change", "nothing changed", (30.0, 0.6), (30.0, 0.6), 1.0, 1.0, rng)
    rows += cell("covariate shift", "real drift", (30.0, 0.6), (30.0, 0.6), 1.0, 1.6, rng)
    print(f"    [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "padding_bias.csv"), index=False)
    print("\nrejection rate by representation")
    print(out.pivot(index="scenario", columns="representation", values="rate").round(3).to_string())
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
