"""G2: the analytic CUSUM limit against the bootstrap quantile, on the sepsis arm.

Two ways to set the decision limit for a CUSUM on batch MMD statistics.

    bootstrap   simulate streams, take the empirical quantile of the running maximum
    analytic    solve the stationary integral equation for the run-length distribution and
                invert at the target tail probability

They answer the same question and should agree when the level convention is matched. Getting that
matching right is the whole point: the per-observation tail probability alpha and the per-stream
alarm probability are related by 1 - (1 - alpha)^B only under independence, and the recursion is
built on the per-observation one.

The integral equation implemented here is the fixed point

    P(u) = 1 - F(u + k) + int_0^u P(u - x) f(x + k) dx

solved on a grid by iteration, with f a Gaussian KDE of the standardised null statistics and F its
empirical CDF. P is decreasing in u; inverting P(u) = alpha gives the limit.

Because the recursion's fixed point is scaled by 1 - F(k), inverting at alpha selects a slightly
conservative level. That is stated rather than corrected, and the realised rates show the direction.

Output: results/tables/cusum_limits.csv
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
N_REF, N_POOL, N_BATCH = 200, 600, 100
N_SHADOW = 2000
N_STREAM = 5000
N_EVAL = 2000
B_STREAM = 10
K_ALLOW = 0.5
TARGET = 0.01          # per-stream alarm probability
SEED = 20260405


def mmd2_block(K, ia, ib):
    A = K[np.ix_(ia, ia)]
    B = K[np.ix_(ib, ib)]
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    return ((A.sum() - np.trace(A)) / (n1 * (n1 - 1))
            + (B.sum() - np.trace(B)) / (n2 * (n2 - 1))
            - 2 * AB.sum() / (n1 * n2))


def cusum_max(z, k=K_ALLOW):
    s, m = 0.0, 0.0
    for v in z:
        s = max(0.0, s + v - k)
        m = max(m, s)
    return m


def analytic_limit(z, k, alpha, n_grid=1200, u_max=15.0, tol=1e-6, iters=500):
    """fixed point of the stationary integral equation, then invert"""
    from scipy import stats
    kde = stats.gaussian_kde(z)
    xs = np.linspace(-u_max - k, u_max + k, 2000)
    ys = kde.evaluate(xs)
    f = lambda v: np.interp(v, xs, ys, left=ys[0], right=ys[-1])
    zs = np.sort(z)
    F = lambda v: np.searchsorted(zs, v, side="right") / len(zs)

    u = np.linspace(0.0, u_max, n_grid)
    du = u[1] - u[0]
    F_grid = F(u + k)
    ker = f(u + k)
    P = 1.0 - F_grid
    for it in range(iters):
        conv = np.convolve(P, ker, mode="full")[:n_grid] * du
        Pn = 1.0 - F_grid + conv
        if np.max(np.abs(Pn - P)) < tol:
            P = Pn
            break
        P = Pn
    order = np.argsort(P)
    h = float(np.interp(alpha, P[order], u[order], left=u[order][0], right=u[order][-1]))
    return max(h, 0.0), it + 1


def main():
    t0 = time.time()
    df = D.load_hourly()
    era = df[df.role == ROLE].copy()
    ids = era.subject_id.unique().copy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    ref = era[era.subject_id.isin(set(ids[:N_REF]))]
    pool = era[era.subject_id.isin(set(ids[N_REF:N_REF + N_POOL]))]
    ch, _ = C.build({"ref": ref, "pool": pool}, want=("dynamic",))
    Pr, Pp = ch["ref"]["dynamic"], ch["pool"]["dynamic"]
    pooled = type(Pr)(Pr.patients + Pp.patients, Pr.feature_names)
    from mmd_ts.kernels import l2_kernel
    K, _ = l2_kernel(pooled, coverage_power=4.0)
    ia = np.arange(len(Pr))
    ip = np.arange(len(Pr), K.shape[0])
    print(f"ref {len(Pr)} | pool {len(Pp)} | gram {K.shape} [{time.time()-t0:.0f}s]", flush=True)

    t = np.array([mmd2_block(K, ia, rng.choice(ip, N_BATCH, replace=False))
                  for _ in range(N_SHADOW)])
    mu, sd = float(t.mean()), float(t.std(ddof=1))
    z = (t - mu) / sd
    print(f"shadow: mu {mu:.6f} sd {sd:.6f}  z range [{z.min():.2f}, {z.max():.2f}]"
          f" [{time.time()-t0:.0f}s]", flush=True)

    boot = np.array([cusum_max(rng.choice(z, B_STREAM, replace=True)) for _ in range(N_STREAM)])
    h_boot = float(np.quantile(boot, 1.0 - TARGET))
    print(f"bootstrap limit {h_boot:.3f} [{time.time()-t0:.0f}s]", flush=True)

    alpha_obs = 1.0 - (1.0 - TARGET) ** (1.0 / B_STREAM)
    h_an, iters = analytic_limit(z, K_ALLOW, alpha_obs)
    print(f"analytic limit {h_an:.3f} at alpha_obs {alpha_obs:.4f} ({iters} iterations)"
          f" [{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for tag, h in (("bootstrap", h_boot), ("analytic", h_an)):
        hits = 0
        for _ in range(N_EVAL):
            s, m = 0.0, 0.0
            for v in rng.choice(z, B_STREAM, replace=True):
                s = max(0.0, s + v - K_ALLOW)
                m = max(m, s)
            hits += m >= h
        rows.append({"limit": tag, "h": h, "target": TARGET, "eval_streams": N_EVAL,
                     "realised": hits / N_EVAL})
        print(f"  {tag:9s} h {h:.3f}  realised {hits/N_EVAL:.4f}", flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "cusum_limits.csv"), index=False)
    print("\n" + out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
