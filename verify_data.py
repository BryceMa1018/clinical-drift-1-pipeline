"""Check that the data this repository expects is present, before any analysis is run."""
from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")

# (relative path, kind, what to check)
REQUIRED = [
    ("sepsis/hourly_features_labels.csv", "csv", "the hourly delivery"),
    ("sepsis/feature_dictionary.csv", "csv", "column definitions"),
    ("model/model_config.json", "json", "architecture and training settings"),
    ("model/final_input_schema.json", "json", "column order")
]


def check(path, kind, note):
    full = os.path.join(D, path)
    if not os.path.exists(full):
        return False, "missing", note
    try:
        if kind == "csv":
            n = sum(1 for _ in open(full, "rb")) - 1
            return True, f"{n:,} rows", note
        if kind == "parquet":
            return True, f"{len(pd.read_parquet(full)):,} rows", note
        return True, f"{os.path.getsize(full)/1e6:.1f} MB", note
    except Exception as exc:                      # noqa: BLE001
        return False, f"unreadable: {exc}", note


def main():
    ok = 0
    print(f"{'file':52s} {'status':10s} detail")
    print("-" * 96)
    for path, kind, note in REQUIRED:
        good, detail, label = check(path, kind, note)
        ok += good
        print(f"{path:52s} {'present' if good else 'MISSING':10s} {detail}")
    print("-" * 96)
    print(f"{ok}/{len(REQUIRED)} present.  {'' if ok == len(REQUIRED) else 'See data/README.md.'}")
    return 0 if ok == len(REQUIRED) else 1


if __name__ == "__main__":
    sys.exit(main())
