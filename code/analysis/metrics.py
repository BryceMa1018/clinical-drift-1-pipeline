"""Performance metrics with patient-level uncertainty, and the prevalence decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import data as D


def eligible(df):
    m = (df.evaluation_eligible) & df[D.LAB].notna()
    return df[m].copy()


def metrics(df, score_col="y_pred"):
    d = eligible(df)
    y = d[D.LAB].to_numpy(int)
    p = d[score_col].to_numpy(float)
    if y.sum() == 0 or y.sum() == len(y):
        return dict(n=len(y), positives=int(y.sum()), prevalence=np.nan,
                    auroc=np.nan, auprc=np.nan, lift=np.nan, mean_pred=np.nan)
    prev = float(y.mean())
    ap = float(average_precision_score(y, p))
    return dict(n=len(y), positives=int(y.sum()), prevalence=prev,
                auroc=float(roc_auc_score(y, p)), auprc=ap,
                lift=ap / prev, mean_pred=float(p.mean()))


def band_metrics(df, a, b, score_col="y_pred"):
    d = eligible(df)
    d = d[(d.hr >= a) & (d.hr < b)]
    if d.empty:
        return dict(n=0, auroc=np.nan, auprc=np.nan, prevalence=np.nan, lift=np.nan)
    y = d[D.LAB].to_numpy(int)
    p = d[score_col].to_numpy(float)
    if y.sum() < 5 or y.sum() == len(y):
        return dict(n=len(y), auroc=np.nan, auprc=np.nan,
                    prevalence=float(y.mean()) if len(y) else np.nan, lift=np.nan)
    prev = float(y.mean())
    ap = float(average_precision_score(y, p))
    return dict(n=len(y), auroc=float(roc_auc_score(y, p)), auprc=ap,
                prevalence=prev, lift=ap / prev)


def _resample(df, keys, rng, score_col):
    g = {k: v for k, v in df.groupby("subject_id", sort=False)}
    pick = rng.choice(keys, size=len(keys), replace=True)
    return pd.concat([g[k] for k in pick])


def paired_bootstrap(df_a, df_b, B=200, score_col="y_pred", seed=0):
    """patient-level bootstrap of AUROC(b) - AUROC(a); paired when the same patients."""
    a, b = eligible(df_a), eligible(df_b)
    same = set(a.subject_id) == set(b.subject_id)
    ka = a.subject_id.unique(); kb = b.subject_id.unique()
    common = np.intersect1d(ka, kb) if same else None
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        if same:
            pick = rng.choice(common, len(common), replace=True)
            A = _resample(a, pick, rng, score_col)
            Bb = _resample(b, pick, rng, score_col)
        else:
            A = _resample(a, ka, rng, score_col)
            Bb = _resample(b, kb, rng, score_col)
        ya, yb = A[D.LAB].to_numpy(int), Bb[D.LAB].to_numpy(int)
        if ya.sum() == 0 or yb.sum() == 0:
            continue
        out.append(roc_auc_score(yb, Bb[score_col]) - roc_auc_score(ya, A[score_col]))
    d = np.array(out)
    return dict(mean=float(d.mean()), lo=float(np.quantile(d, 0.025)),
                hi=float(np.quantile(d, 0.975)), n_boot=int(d.size), paired=bool(same))


def prevalence_decomposition(prev_a, ap_a, prev_b, ap_b):
    """multiplicative split of the AUPRC ratio into prevalence and lift components"""
    if min(prev_a, prev_b, ap_a, ap_b) <= 0:
        return {}
    r_ap = ap_b / ap_a
    r_prev = prev_b / prev_a
    r_lift = (ap_b / prev_b) / (ap_a / prev_a)
    lg = np.log(r_ap)
    return {"auprc_ratio": r_ap, "prevalence_ratio": r_prev, "lift_ratio": r_lift,
            "log_share_prevalence": float(np.log(r_prev) / lg) if lg != 0 else np.nan,
            "log_share_lift": float(np.log(r_lift) / lg) if lg != 0 else np.nan}
