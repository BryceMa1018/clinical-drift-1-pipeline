"""The update experiment, with learning curves.

Same design as before, but each arm is evaluated after every epoch so the comparison is not an
artefact of a fixed budget. That matters for the retrain arm, which starts from scratch and needs
more passes than a fine-tune.

Reported per (arm, epoch): AUROC, AUPRC, Brier, mean prediction, calibration intercept and slope.
The frozen checkpoint is the horizontal reference.

Output: results/tables/update_curves.csv
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "data", "model"))
warnings.filterwarnings("ignore")

from analysis import data as D  # noqa: E402
import predict as P  # noqa: E402
from model import VariableCausalTCN  # noqa: E402

OUT = os.path.join(REPO, "results", "tables")
SEED = 20260401
UPDATE_SHARE = 0.30
EPOCHS_FINETUNE = 12
EPOCHS_RETRAIN = 40
LR_FINETUNE = 1e-4
LR_RETRAIN = 1e-3
BATCH_TOKENS = 8192
MAX_STAYS = 256


def batches(spans):
    spans = sorted(spans, key=lambda ab: ab[1] - ab[0])
    cur, longest, out = [], 0, []
    for span in spans:
        length = span[1] - span[0]
        if cur and ((len(cur) + 1) * max(longest, length) > BATCH_TOKENS
                    or len(cur) >= MAX_STAYS):
            out.append(cur)
            cur, longest = [], 0
        cur.append(span)
        longest = max(longest, length)
    if cur:
        out.append(cur)
    return out


def tensors(frame, spans, schema):
    arr = {k: frame[cols].to_numpy(dtype=np.float32) for k, cols in (
        ("values", schema["dynamic"]), ("missing", schema["missing"]),
        ("delta", schema["delta"]), ("static", ["static__" + c for c in schema["static"]]))}
    for group in batches(spans):
        length = max(b - a for a, b in group)
        batch = {k: torch.zeros(len(group), length, len(schema["dynamic"]))
                 for k in ("values", "missing", "delta")}
        batch["valid_mask"] = torch.zeros(len(group), length, dtype=torch.bool)
        batch["static"] = torch.tensor(np.stack([arr["static"][a] for a, b in group]))
        for i, (a, b) in enumerate(group):
            for k in ("values", "missing", "delta"):
                batch[k][i, :b - a] = torch.from_numpy(arr[k][a:b].copy())
            batch["valid_mask"][i, :b - a] = True
        yield batch, group


def build_model(config, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    p = config["parameters"]
    return VariableCausalTCN(config["value_dim"], config["static_dim"], p["hidden_dim"],
                             p["num_layers"], p["dropout"], ["pre6"], p["kernel_size"])


@torch.no_grad()
def predict(model, frame, spans, schema):
    logits = np.full(len(frame), np.nan, dtype=np.float32)
    for batch, group in tensors(frame, spans, schema):
        out = model(batch)["pre6"].float().numpy()
        for i, (a, b) in enumerate(group):
            logits[a:b] = out[i, :b - a]
    return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))


def score(y, p):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return dict(n=len(y), events=int(y.sum()), auroc=np.nan, auprc=np.nan, brier=np.nan,
                    mean_pred=np.nan, cal_int=np.nan, cal_slope=np.nan)
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    # calibration intercept and slope by logistic recalibration
    X = np.column_stack([np.ones(len(y)), lp])
    b = np.zeros(2)
    b[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(50):
        eta = X @ b
        pr = 1 / (1 + np.exp(-eta))
        W = np.maximum(pr * (1 - pr), 1e-8)
        try:
            step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(2), X.T @ (y - pr))
        except np.linalg.LinAlgError:
            break
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return dict(n=len(y), events=int(y.sum()),
                auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                brier=float(np.mean((p - y) ** 2)), mean_pred=float(p.mean()),
                cal_int=float(b[0]), cal_slope=float(b[1]))


def train_epochs(model, upd, spans, schema, labels, epochs, lr, evl, evl_spans, evl_y, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="mean")
    rows = []
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch, group in tensors(upd, spans, schema):
            logits = model(batch)["pre6"]
            y = torch.zeros_like(logits)
            ok = torch.zeros_like(batch["valid_mask"])
            for i, (a, b) in enumerate(group):
                lab = labels[a:b]
                sel = ~np.isnan(lab)
                y[i, :b - a][torch.from_numpy(sel)] = torch.from_numpy(lab[sel]).float()
                ok[i, :b - a][torch.from_numpy(sel)] = True
            m = batch["valid_mask"] & ok
            if not m.any():
                continue
            loss = lossf(logits[m], y[m])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * int(m.sum())
            n += int(m.sum())
        model.eval()
        r = score(evl_y, predict(model, evl, evl_spans, schema))
        r.update(arm=tag, epoch=ep, train_loss=tot / max(n, 1))
        rows.append(r)
        if ep in (1, 2, 5, 10, 20, 30, 40) or ep == epochs:
            print(f"  {tag:8s} ep{ep:3d}  AUROC {r['auroc']:.3f}  Brier {r['brier']:.3f}"
                  f"  mean_pred {r['mean_pred']:.3f}  loss {r['train_loss']:.4f}", flush=True)
    return rows


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    df = D.load_hourly()
    era = df[df.role == "test2"].copy()
    stays = np.array(sorted(era.stay_id.unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(stays)
    cut = int(len(stays) * UPDATE_SHARE)
    upd_ids, evl_ids = set(stays[:cut]), set(stays[cut:])

    def prep(ids):
        frame = era[era.stay_id.isin(ids)].copy()
        tr = P.frozen_transform(frame)
        tr, spans = P.ordered(tr)
        lab = tr.merge(frame[["stay_id", "hr", "y_true"]], on=["stay_id", "hr"], how="left")
        return tr, spans, lab.y_true.to_numpy(dtype=float)

    upd, upd_spans, upd_y = prep(upd_ids)
    evl, evl_spans, evl_y = prep(evl_ids)
    print(f"update {len(upd)} rows / eval {len(evl)} rows  [{time.time()-t0:.0f}s]", flush=True)

    config = P.read_json("model_config.json")
    schema = P.read_json("final_input_schema.json")

    rows = []
    frozen = P.load_model(device="cpu")
    r = score(evl_y, predict(frozen, evl, evl_spans, schema))
    r.update(arm="frozen", epoch=0, train_loss=np.nan)
    rows.append(r)
    print(f"  frozen   ep  0  AUROC {r['auroc']:.3f}  Brier {r['brier']:.3f}"
          f"  mean_pred {r['mean_pred']:.3f}", flush=True)

    tuned = P.load_model(device="cpu")
    rows += train_epochs(tuned, upd, upd_spans, schema, upd_y, EPOCHS_FINETUNE,
                         LR_FINETUNE, evl, evl_spans, evl_y, "finetune")

    fresh = build_model(config, seed=SEED)
    rows += train_epochs(fresh, upd, upd_spans, schema, upd_y, EPOCHS_RETRAIN,
                         LR_RETRAIN, evl, evl_spans, evl_y, "retrain")

    out = pd.DataFrame(rows)[["arm", "epoch", "train_loss", "n", "events", "auroc", "auprc",
                              "brier", "mean_pred", "cal_int", "cal_slope"]]
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "update_curves.csv"), index=False)

    best = out.sort_values("epoch").groupby("arm").tail(1)
    print("\n" + best.round(3).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
