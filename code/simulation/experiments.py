"""The seven experiments of the simulation study.

Each returns a tidy frame and writes it beside the others. Nothing here decides what the
paper claims: the grids are the ones agreed in the design, and every cell is reported,
including the ones that come out uninformative.

    E1  size                     three sample sizes, three statistics
    E2  power                    effect size x sample size x affected share
    E3  padding                  a length-only change, at five strengths
    E4  the permutation unit     within-patient dependence, patient vs row
    E5  the sequential limit     analytic vs empirical, and the cost of a leaked null
    E6  sensitivity              bandwidth, window, coverage power
    E7  misspecification         trajectories with jumps
"""
from __future__ import annotations

import os
import sys

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))

import dgp                                              # noqa: E402
import estimators as E                                  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "simulation")
os.makedirs(OUT, exist_ok=True)

N_PERM = 200
ALPHA = 0.05
K_ALLOW = 0.5


def _save(df, name):
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"    wrote {path}  ({len(df)} rows)", flush=True)
    return df


def _world(seed):
    params = dgp.Params()
    rng = np.random.default_rng(seed)
    params.materialise(rng)
    return params, rng


# ---------------------------------------------------------------- E1
def e1_size(reps=100, ns=(100, 200, 500)):
    rows = []
    for n in ns:
        rec = {"n": n, "reps": reps, "functional": 0, "padded": 0, "row": 0}
        for s in range(reps):
            params, rng = _world(10_000 + s)
            a, b = E.pair(params, dgp.Drift(), n, n, rng)
            rec["functional"] += E.functional(a, b, N_PERM, s).p_value <= ALPHA
            rec["padded"] += E.padded(a, b, N_PERM, s).p_value <= ALPHA
            rec["row"] += E.row_level(a, b, N_PERM, s)[1] <= ALPHA
        for k in ("functional", "padded", "row"):
            rec[k] = rec[k] / reps
        rows.append(rec)
        print(f"    n={n:4d}  functional={rec['functional']:.3f} "
              f"padded={rec['padded']:.3f} row={rec['row']:.3f}", flush=True)
    return _save(pd.DataFrame(rows), "e1_size")


# ---------------------------------------------------------------- E2
def e2_power(reps=30, deltas=(0.0, 0.15, 0.30, 0.50), ns=(100, 200, 500),
             gammas=(0.5, 1.0)):
    rows = []
    for delta in deltas:
        for n in ns:
            for gamma in gammas:
                hits = 0
                for s in range(reps):
                    params, rng = _world(20_000 + s)
                    a, b = E.pair(params, dgp.Drift("location", delta, gamma), n, n, rng)
                    hits += E.functional(a, b, N_PERM, s).p_value <= ALPHA
                rows.append({"delta": delta, "n": n, "gamma": gamma,
                             "reps": reps, "power": hits / reps})
                print(f"    delta={delta:.2f} n={n:4d} gamma={gamma:.1f} "
                      f"power={hits/reps:.2f}", flush=True)
    return _save(pd.DataFrame(rows), "e2_power")


# ---------------------------------------------------------------- E3
def e3_padding(reps=100, shorts=(0.0, 0.2, 0.4, 0.6, 0.75), n=200):
    rows = []
    for short in shorts:
        rec = {"shorten": short, "n": n, "reps": reps,
               "functional": 0, "padded": 0, "len_ref": [], "len_tgt": []}
        for s in range(reps):
            params, rng = _world(30_000 + s)
            a, b = E.pair(params, dgp.Drift("stay", short), n, n, rng)
            rec["functional"] += E.functional(a, b, N_PERM, s).p_value <= ALPHA
            rec["padded"] += E.padded(a, b, N_PERM, s).p_value <= ALPHA
            rec["len_ref"].append(np.mean([len(t) for t, _ in a.patients]))
            rec["len_tgt"].append(np.mean([len(t) for t, _ in b.patients]))
        rec["functional"] /= reps
        rec["padded"] /= reps
        rec["len_ref"] = float(np.mean(rec["len_ref"]))
        rec["len_tgt"] = float(np.mean(rec["len_tgt"]))
        rows.append(rec)
        print(f"    shorten={short:.2f}  len {rec['len_ref']:.1f}->{rec['len_tgt']:.1f}  "
              f"functional={rec['functional']:.3f} padded={rec['padded']:.3f}", flush=True)
    return _save(pd.DataFrame(rows), "e3_padding")


# ---------------------------------------------------------------- E4
def e4_unit(reps=100, phis=(0.2, 0.5, 0.8, 0.95), n=200):
    rows = []
    for phi in phis:
        rec = {"phi": phi, "n": n, "reps": reps, "patient": 0, "row": 0}
        for s in range(reps):
            params = dgp.Params(phi=phi)
            rng = np.random.default_rng(40_000 + s)
            params.materialise(rng)
            a, b = E.pair(params, dgp.Drift(), n, n, rng)
            rec["patient"] += E.functional(a, b, N_PERM, s).p_value <= ALPHA
            rec["row"] += E.row_level(a, b, N_PERM, s)[1] <= ALPHA
        rec["patient"] /= reps
        rec["row"] /= reps
        rows.append(rec)
        print(f"    phi={phi:.2f}  patient={rec['patient']:.3f}  row={rec['row']:.3f}",
              flush=True)
    return _save(pd.DataFrame(rows), "e4_unit")


# ---------------------------------------------------------------- E5
def _stream_stats(ref, pool, rng, n_batch=10, batch=60):
    out = []
    for _ in range(n_batch):
        idx = rng.choice(len(pool), batch, replace=False)
        b = pool.subset(idx)
        r = E.functional(ref, b, n_perm=0, seed=0)
        out.append(float(r.statistic))
    return np.asarray(out)


def _cusum_max(z, k=K_ALLOW):
    s = m = 0.0
    for v in z:
        s = max(0.0, s + v - k)
        m = max(m, s)
    return m


def _stat_unchecked(a, b):
    """the statistic without the disjointness guard, so the leak can be built.

    The public tester refuses two cohorts that share patients --- deliberately, because
    that is the leak. Reproducing the leak therefore requires the layer underneath.
    """
    from mmd_ts.kernels import l2_kernel
    pooled = a + b
    K, _ = l2_kernel(pooled, window=E.WINDOW, sigma="median")
    n, m = len(a), len(b)
    Krr = K[:n, :n]
    Ktt = K[n:, n:]
    Krt = K[:n, n:]
    return float((Krr.sum() - np.trace(Krr)) / (n * (n - 1))
                 + (Ktt.sum() - np.trace(Ktt)) / (m * (m - 1))
                 - 2.0 * Krt.mean())


def _leaked_stats(ref, rng, n_pairs=150):
    """the leaked null: the monitoring window is drawn from the reference itself.

    The window shares patients with the reference, so the comparison is systematically
    too small, the null is too tight, and the limit comes out too low --- which is what
    makes a genuine monitoring window look like a change.
    """
    n = len(ref)
    out = []
    for _ in range(n_pairs):
        idx = rng.permutation(n)[: n // 2]
        out.append(_stat_unchecked(ref, ref.subset(idx)))
    return np.asarray(out)


def e5_threshold(streams=120, n_ref=200, n_pool=3000):
    sys.path.insert(0, os.path.join(ROOT, "analysis"))
    from run_cusum_limits import analytic_limit

    params, rng = _world(50_000)
    ref, med = E.build(dgp.generate(n_ref, params, dgp.Drift(), rng), None, "a")
    pool, _ = E.build(dgp.generate(n_pool, params, dgp.Drift(), rng), med, "b")
    print(f"    reference {len(ref)}  pool {len(pool)}", flush=True)

    cal = np.array([_stream_stats(ref, pool, rng) for _ in range(streams)])
    # the integral equation is solved for the per-look rate; the target is per-stream
    alpha_look = 1.0 - (1.0 - ALPHA) ** (1.0 / cal.shape[1])
    mu0, sd0 = float(cal.mean()), float(cal.std())
    z_cal = (cal - mu0) / sd0
    h_analytic, _ = analytic_limit(z_cal.ravel(), K_ALLOW, alpha_look)
    h_boot = float(np.quantile([_cusum_max(z) for z in z_cal], 1 - ALPHA))

    fresh = np.array([_stream_stats(ref, pool, rng) for _ in range(streams)])
    z_fresh = (fresh - mu0) / sd0

    # the leaked null: moments estimated from reference-versus-reference comparisons
    leak = _leaked_stats(ref, rng)
    mu_l, sd_l = float(leak.mean()), float(leak.std())
    z_leak_cal = (cal - mu_l) / sd_l
    h_leak, _ = analytic_limit(z_leak_cal.ravel(), K_ALLOW, alpha_look)

    rows = [
        {"null": "disjoint", "route": "analytic", "h": h_analytic,
         "realised": float(np.mean([_cusum_max(z) > h_analytic for z in z_fresh]))},
        {"null": "disjoint", "route": "empirical", "h": h_boot,
         "realised": float(np.mean([_cusum_max(z) > h_boot for z in z_fresh]))},
        {"null": "leaked", "route": "analytic", "h": h_leak,
         "realised": float(np.mean([_cusum_max((f - mu_l) / sd_l) > h_leak
                                    for f in fresh]))},
    ]
    print(f"    alpha_look={alpha_look:.5f}  mu0={mu0:.4f} sd0={sd0:.4f}  leaked sd={sd_l:.4f} "
          f"({sd_l/sd0:.2f}x)", flush=True)
    for r in rows:
        print(f"    {r['null']:9s} {r['route']:10s} h={r['h']:.2f} "
              f"realised={r['realised']:.3f}", flush=True)
    return _save(pd.DataFrame(rows), "e5_threshold")


# ---------------------------------------------------------------- E6
def e6_sensitivity(reps=40, n=200, delta=0.2):
    rows = []
    grid = [("coverage_power", v) for v in (0.0, 1.0, 2.0, 4.0)] \
        + [("window", v) for v in (24.0, 36.0, 48.0)]
    for knob, value in grid:
        size_hits = power_hits = 0
        for s in range(reps):
            params, rng = _world(60_000 + s)
            a, b = E.pair(params, dgp.Drift(), n, n, rng)
            kw = {"coverage_power": value} if knob == "coverage_power" else {}
            if knob == "window":
                kw["window"] = value
            size_hits += E.functional(a, b, N_PERM, s, **kw).p_value <= ALPHA
            a3, b3 = E.pair(params, dgp.Drift("location", delta), n, n, rng)
            power_hits += E.functional(a3, b3, N_PERM, s, **kw).p_value <= ALPHA
        rows.append({"knob": knob, "value": str(value), "reps": reps,
                     "size": size_hits / reps, "power": power_hits / reps})
        print(f"    {knob}={value}  size={size_hits/reps:.2f} power={power_hits/reps:.2f}",
              flush=True)
    return _save(pd.DataFrame(rows), "e6_sensitivity")


# ---------------------------------------------------------------- E7
def e7_misspec(reps=100, n=200, jump_rate=0.15, jump_sd=1.0):
    rows = []
    for jr in (0.0, jump_rate):
        hits = 0
        for s in range(reps):
            params = dgp.Params(jump_rate=jr, jump_sd=jump_sd)
            rng = np.random.default_rng(70_000 + s)
            params.materialise(rng)
            a, b = E.pair(params, dgp.Drift(), n, n, rng)
            hits += E.functional(a, b, N_PERM, s).p_value <= ALPHA
        rows.append({"jump_rate": jr, "jump_sd": jump_sd, "n": n,
                     "reps": reps, "size": hits / reps})
        print(f"    jump_rate={jr:.2f}  size={hits/reps:.3f}", flush=True)
    return _save(pd.DataFrame(rows), "e7_misspec")
