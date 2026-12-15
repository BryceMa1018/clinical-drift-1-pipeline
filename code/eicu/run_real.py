"""The 2x2 experiment on the eICU arm.

For each cell and each channel: build the Gram over reference + target once, take batches of
100 admissions as the monitoring stream, standardise the batch statistic by the null
moments, and run a CUSUM with allowance 0.5. The threshold is the empirical quantile of
the running maximum over null streams drawn from the shadow cohort --- the same null the
comparison is against --- at a per-stream false-alarm rate of 0.05.

    python run_real.py                 # the full run
    python run_real.py --quick         # a smoke test with small counts

Writes ``results/tables/eicu_cells.csv`` and ``results/tables/eicu_streams.csv``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from analysis import data as D          # noqa: E402
from mmd_ts.kernels import l2_kernel    # noqa: E402
import design                            # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.05
K_ALLOW = 0.5
POOL_CAP = 3000
N_CAL = 400
N_EVAL = 200


def _cap(frame, n, seed):
    ids = frame.stay_id.unique()
    if len(ids) <= n:
        return frame
    rng = np.random.default_rng(seed)
    return frame[frame.stay_id.isin(set(rng.choice(ids, n, replace=False)))]


def mmd2_block(K, ia, ib):
    A = K[np.ix_(ia, ia)]
    B = K[np.ix_(ib, ib)]
    AB = K[np.ix_(ia, ib)]
    n1, n2 = len(ia), len(ib)
    return ((A.sum() - np.trace(A)) / (n1 * (n1 - 1))
            + (B.sum() - np.trace(B)) / (n2 * (n2 - 1))
            - 2 * AB.sum() / (n1 * n2))


def cusum_max(z, k=K_ALLOW):
    s = m = 0.0
    for v in z:
        s = max(0.0, s + v - k)
        m = max(m, s)
    return m


def draw_stream(pool_idx, rng, batch=design.BATCH, looks=design.LOOKS):
    pool_idx = np.asarray(pool_idx)
    return [rng.choice(pool_idx, batch, replace=False) for _ in range(looks)]


def run_cell(panel, cells, split, name, channel, n_cal, n_eval, seed):
    ref_name, shadow_name, target_name = cells[name]
    cols = design.CHANNELS[channel]
    ref = split[ref_name]
    sh = _cap(split[shadow_name], POOL_CAP, seed)
    tg = _cap(split[target_name], POOL_CAP, seed + 1)

    P_ref = design.to_patients(ref, cols, "r")
    P_sh = design.to_patients(sh, cols, "s")
    P_tg = design.to_patients(tg, cols, "t")
    n_ref = len(P_ref)

    t0 = time.time()
    Kc, info = l2_kernel(P_ref + P_sh, coverage_power=4.0)
    sigma = float(info["sigma"])
    Kt, _ = l2_kernel(P_ref + P_tg, coverage_power=4.0, sigma=sigma)
    ia = np.arange(n_ref)
    i_sh = np.arange(n_ref, n_ref + len(P_sh))
    i_tg = np.arange(n_ref, n_ref + len(P_tg))
    print(f"    gram {name}/{channel}: ref={n_ref} shadow={len(P_sh)} target={len(P_tg)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(seed)
    cal = np.array([[mmd2_block(Kc, ia, b) for b in draw_stream(i_sh, rng)]
                    for _ in range(n_cal)])
    mu, sd = float(cal.mean()), float(cal.std())
    z_cal = (cal - mu) / sd
    h = float(np.quantile([cusum_max(z) for z in z_cal], 1 - ALPHA))

    ev = np.array([[mmd2_block(Kt, ia, b) for b in draw_stream(i_tg, rng)]
                   for _ in range(n_eval)])
    z_ev = (ev - mu) / sd
    alarms, delays = [], []
    for z in z_ev:
        hit = None
        s = 0.0
        for t, v in enumerate(z, start=1):
            s = max(0.0, s + v - K_ALLOW)
            if s > h:
                hit = t
                break
        alarms.append(hit is not None)
        if hit:
            delays.append(hit)
    return {"cell": name, "channel": channel, "h": h,
            "n_ref": n_ref, "n_target": len(P_tg), "n_cal": n_cal, "n_eval": n_eval,
            "alarm_rate": float(np.mean(alarms)),
            "median_delay": float(np.median(delays)) if delays else np.nan}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n_cal, n_eval = (40, 20) if a.quick else (N_CAL, N_EVAL)

    t0 = time.time()
    panel = design.load()
    split, cells = design.splits(panel)
    print(f"loaded {len(panel)} rows, {panel.stay_id.nunique()} stays", flush=True)
    for k, v in split.items():
        print(f"  {k:16s} {v.stay_id.nunique():5d} stays", flush=True)

    rows = []
    for name in cells:
        for channel in ("dynamic", "output"):
            r = run_cell(panel, cells, split, name, channel, n_cal, n_eval, 100 + len(rows))
            rows.append(r)
            print(f"  {name:9s} {channel:8s} alarm={r['alarm_rate']:.3f} "
                  f"delay={r['median_delay']}  [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    path = os.path.join(OUT, "eicu_cells.csv")
    out.to_csv(path, index=False)
    print(f"\nwrote {path}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
