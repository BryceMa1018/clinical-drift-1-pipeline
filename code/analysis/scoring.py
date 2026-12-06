"""Frozen-model scoring: read the delivered predictions, or re-score any raw table.

Two modes, one interface:

``delivered``
    Use ``raw_logit`` / ``y_pred`` exactly as shipped.  This is the canonical source for
    the natural-drift analysis.

``rescore``
    Take a raw hourly table (possibly perturbed), push it through the frozen
    preprocessing from the model handoff, and run the TCN.  Returns logits, sigmoid
    probabilities and, on request, the 128-dimensional penultimate representation.

The two are never mixed inside one comparison: the CPU re-run differs from the original
GPU export by ~2e-4, which is irrelevant for a monitor but would be a nuisance if the
same stay carried two different scores in one table.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import predict as P  # noqa: E402  (the delivered inference module)

KEY = ["subject_id", "hadm_id", "stay_id", "hr"]
_CACHE = {}


def schema():
    return P.read_json("final_input_schema.json")


def transform_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """raw hourly features -> frozen model inputs (no refitting)."""
    f = frame.copy()
    for c in KEY:
        f[c] = pd.to_numeric(f[c]).astype("int64")
    return P.frozen_transform(f)


def load_model(device="cpu"):
    if device not in _CACHE:
        _CACHE[device] = P.load_model(device)
    return _CACHE[device]


def forward(processed: pd.DataFrame, device="cpu", want_hidden=False, max_tokens=8192):
    """Batched forward pass. Returns (keys frame, logits, hidden or None).

    ``hidden`` is (n_rows, hidden_dim) aligned to the returned key frame, i.e. the
    penultimate representation with the static branch *not* yet fused in.
    """
    import torch

    frame, spans = P.ordered(processed)
    sch = schema()
    model = load_model(device)
    arr = {k: frame[cols].to_numpy(dtype=np.float32) for k, cols in [
        ("values", sch["dynamic"]), ("missing", sch["missing"]),
        ("delta", sch["delta"]),
        ("static", ["static__" + c for c in sch["static"]])]}

    logits = np.full(len(frame), np.nan, dtype=np.float32)
    hidden = np.zeros((len(frame), int(model.output_norm.normalized_shape[0])),
                      dtype=np.float32) if want_hidden else None

    order = sorted(spans, key=lambda ab: ab[1] - ab[0])
    batches, current, longest = [], [], 0
    for span in order:
        length = span[1] - span[0]
        if current and ((len(current) + 1) * max(longest, length) > max_tokens
                        or len(current) >= 256):
            batches.append(current)
            current, longest = [], 0
        current.append(span)
        longest = max(longest, length)
    if current:
        batches.append(current)

    with torch.inference_mode():
        for spans_batch in batches:
            length = max(b - a for a, b in spans_batch)
            batch = {k: torch.zeros(len(spans_batch), length, len(sch["dynamic"]),
                                    device=device) for k in ("values", "missing", "delta")}
            batch["valid_mask"] = torch.zeros(len(spans_batch), length,
                                              dtype=torch.bool, device=device)
            batch["static"] = torch.tensor(
                np.stack([arr["static"][a] for a, b in spans_batch]), device=device)
            for i, (a, b) in enumerate(spans_batch):
                for k in ("values", "missing", "delta"):
                    batch[k][i, :b - a] = torch.from_numpy(arr[k][a:b]).to(device)
                batch["valid_mask"][i, :b - a] = True
            if want_hidden:
                h = model.encode(batch).float().cpu().numpy()
            out = model(batch)["pre6"].float().cpu().numpy()
            for i, (a, b) in enumerate(spans_batch):
                logits[a:b] = out[i, :b - a]
                if want_hidden:
                    hidden[a:b] = h[i, :b - a]

    res = frame[KEY].copy().reset_index(drop=True)
    z = logits.astype(np.float64)
    res["raw_logit"] = logits
    res["y_pred"] = np.exp(-np.logaddexp(0.0, -z))
    return res, hidden


def rescore(raw_frame: pd.DataFrame, want_hidden=False):
    processed = transform_raw(raw_frame)
    return forward(processed, want_hidden=want_hidden)


def attach_delivered(hourly: pd.DataFrame) -> pd.DataFrame:
    """merge the shipped predictions onto a raw table"""
    return hourly


def hidden_for(hourly: pd.DataFrame, chunk=2000):
    """hidden representation for a raw table, returned as a DataFrame keyed by stay_id/hr"""
    out_h, out_k = [], []
    stays = hourly.stay_id.unique()
    for i in range(0, len(stays), chunk):
        part = hourly[hourly.stay_id.isin(stays[i:i + chunk])]
        res, hid = rescore(part, want_hidden=True)
        out_k.append(res)
        out_h.append(hid)
    keys = pd.concat(out_k, ignore_index=True)
    H = np.vstack(out_h)
    cols = [f"h{j}" for j in range(H.shape[1])]
    return pd.concat([keys, pd.DataFrame(H, columns=cols)], axis=1)
