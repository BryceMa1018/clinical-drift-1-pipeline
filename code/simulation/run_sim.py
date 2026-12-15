"""Driver for the simulation study.

    python run_sim.py                 # all seven experiments
    python run_sim.py e1 e3           # a subset
    python run_sim.py --quick         # small grids, for a smoke test
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import experiments as X  # noqa: E402

PLAN = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=PLAN)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    todo = [w.lower() for w in a.which] or PLAN

    t0 = time.time()
    for name in todo:
        print(f"\n=== {name.upper()} [{time.time()-t0:.0f}s] ===", flush=True)
        if name == "e1":
            X.e1_size(reps=20 if a.quick else 100)
        elif name == "e2":
            X.e2_power(reps=8 if a.quick else 40)
        elif name == "e3":
            X.e3_padding(reps=20 if a.quick else 100)
        elif name == "e4":
            X.e4_unit(reps=20 if a.quick else 100)
        elif name == "e5":
            X.e5_threshold(streams=30 if a.quick else 120)
        elif name == "e6":
            X.e6_sensitivity(reps=8 if a.quick else 40)
        elif name == "e7":
            X.e7_misspec(reps=20 if a.quick else 100)
        else:
            print(f"  unknown experiment {name!r}")
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
