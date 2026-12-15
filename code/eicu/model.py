"""Train and freeze the eICU mortality model, and score every stay-hour.

The model is deliberately plain: a logistic regression on the current hour's values,
fitted on the ten training sites of 2014-2015 and frozen. It is a vehicle for the
monitoring experiment, not the subject of the paper; what matters is that its score is
a deterministic function of the inputs that the monitor can read.

Reports AUROC on the held-out site 188 at a fixed hour and on each stay's last hour.

Writes ``data/eicu/eicu_scores.parquet``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data", "eicu")

from prepare import COLUMNS, WINDOW  # noqa: E402

HELD_OUT = 188


def main():
    panel = pd.read_parquet(os.path.join(DATA, "eicu_hourly.parquet"))
    tr = panel[panel.site != HELD_OUT]
    te = panel[panel.site == HELD_OUT]

    mu = tr[COLUMNS].mean()
    sd = tr[COLUMNS].std().replace(0, 1.0)
    Xtr = ((tr[COLUMNS] - mu) / sd).to_numpy("float32")
    ytr = tr.died.to_numpy("int8")

    clf = LogisticRegression(max_iter=300, n_jobs=-1)
    clf.fit(Xtr, ytr)
    print(f"trained on {len(tr)} rows / {tr.stay_id.nunique()} stays", flush=True)

    scores = np.empty(len(panel), dtype="float32")
    X = ((panel[COLUMNS] - mu) / sd).to_numpy("float32")
    scores = clf.predict_proba(X)[:, 1].astype("float32")
    panel["score"] = scores

    out = panel[["stay_id", "hr", "site", "year", "died", "score"]].copy()
    out.to_parquet(os.path.join(DATA, "eicu_scores.parquet"), index=False)

    for label, d in (("train (sites != 188)", panel[panel.site != HELD_OUT]),
                     ("held out (site 188)", panel[panel.site == HELD_OUT])):
        for hr in (12, 24):
            s = d[d.hr == hr]
            if len(s):
                print(f"  {label:22s} hour {hr:2d}: AUROC {roc_auc_score(s.died, s.score):.3f}"
                      f"  (n={len(s)})", flush=True)
        last = d.sort_values("hr").groupby("stay_id").tail(1)
        print(f"  {label:22s} last hour: AUROC "
              f"{roc_auc_score(last.died, last.score):.3f}  (n={len(last)})", flush=True)
    print("wrote eicu_scores.parquet", out.shape, flush=True)


if __name__ == "__main__":
    main()
