"""The generative model for paper 1's simulation study.

The model answers one question: does the monitoring pipeline keep its promises when the
data come from a process whose truth is known? Everything the pipeline claims to handle
is therefore a knob here:

    stay length           each admission ends at a random hour, so coverage decays with t
    informative sampling  sicker patients are measured more often, so the observed grid is
                          not an uninformative subsample of the state
    serial dependence     a patient's hourly state is an AR(1), so the rows are clustered
    the score             a smooth function of the latent state, available at every hour

Drift is applied to one mechanism at a time. That is the point of a simulation: on real
data a change arrives with a dozen others and the effect size is whatever it turned out to
be, whereas here the effect size is an argument.

The output is a long frame in the shape the real pipeline consumes --- one row per
(stay, hour) with the feature columns, missing where the variable was not measured --- so
``analysis.data.prepare`` and the rest of the paper's preprocessing apply unchanged.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _calibrated():
    """the eICU observation profile, if the calibration has been run"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params_eicu.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


_CAL = _calibrated()


@dataclass
class Params:
    """Placeholder parameters. Every field is meant to be replaced by an estimate from
    the real cohort; nothing in the module depends on the values."""

    T: float = _CAL.get("T", 48.0)
    p: int = int(_CAL.get("p", 30))
    n_static: int = 4               # static covariates feeding the latent mean
    phi: float = 0.60               # AR(1): within-patient dependence
    sigma_s: float = 1.0            # stationary sd of the latent state
    informativeness: float = _CAL.get("informativeness", 0.60)
    stay_median: float = _CAL.get("stay_median", 26.0)
    stay_shape: float = _CAL.get("stay_shape", 0.55)
    min_len: int = 3                # admissions shorter than this are dropped
    jump_rate: float = 0.0          # per-hour probability of a permanent jump
    jump_sd: float = 1.0            # size of a jump, in latent units

    loading: np.ndarray | None = None
    noise_sd: np.ndarray | None = None
    base_rate: np.ndarray | None = None
    static_loading: np.ndarray | None = None

    def materialise(self, rng: np.random.Generator) -> "Params":
        if self.loading is None:
            self.loading = rng.normal(1.0, 0.25, self.p)
        if self.noise_sd is None:
            self.noise_sd = rng.uniform(0.20, 0.55, self.p)
        if self.base_rate is None:
            if _CAL.get("base_rate") and len(_CAL["base_rate"]) == self.p:
                self.base_rate = np.asarray(_CAL["base_rate"], dtype=float)
            else:
                # roughly one measurement every 4 to 24 hours, log-spaced across variables
                self.base_rate = np.exp(rng.uniform(np.log(1 / 24), np.log(1 / 4), self.p))
        if self.static_loading is None:
            self.static_loading = rng.normal(0.0, 0.4, (self.n_static, self.p))
        return self


@dataclass
class Drift:
    """One mechanism changed at a time. ``gamma`` is the share of admissions affected."""

    kind: str = "none"        # none | location | scale | sampling | stay | static
    strength: float = 0.0
    gamma: float = 1.0


def feature_names(p: int) -> list[str]:
    return [f"x{j:02d}" for j in range(p)]


def _latent(n, params, rng):
    T1 = int(params.T) + 1
    z = rng.normal(0.0, 1.0, (n, params.n_static))
    mu = 0.35 * z.sum(axis=1)
    s = np.empty((n, T1))
    s[:, 0] = rng.normal(mu, params.sigma_s)
    eps_sd = params.sigma_s * np.sqrt(max(1e-9, 1.0 - params.phi ** 2))
    for t in range(1, T1):
        s[:, t] = mu + params.phi * (s[:, t - 1] - mu) + rng.normal(0.0, eps_sd, n)
    if params.jump_rate > 0:
        # a compound jump component: the trajectory is piecewise constant between jumps,
        # so a piecewise-linear representation can only approximate it
        hit = rng.random((n, T1)) < params.jump_rate
        steps = hit * rng.normal(0.0, params.jump_sd, (n, T1))
        s = s + np.cumsum(steps, axis=1)
    return z, s, mu


def _lengths(n, params, rng):
    lam = np.log(params.stay_median) + rng.normal(0.0, params.stay_shape, n)
    L = np.ceil(np.exp(lam)).astype(int)
    return np.clip(L, params.min_len, int(params.T)).astype(int)


def generate(n: int, params: Params, drift: Drift | None = None,
             rng: np.random.Generator | None = None) -> pd.DataFrame:
    """One cohort, as a long frame with missing entries where nothing was measured."""
    rng = rng if rng is not None else np.random.default_rng(0)
    drift = drift or Drift()
    params.materialise(rng)

    z, s, mu = _latent(n, params, rng)
    L = _lengths(n, params, rng)
    hit = (rng.random(n) < drift.gamma) if drift.gamma < 1.0 else np.ones(n, bool)

    # ---- the drift acts on the mechanism it names, and on the affected share only
    rate_scale = np.ones(n)
    if drift.kind == "location":
        s[hit] = s[hit] + drift.strength
    elif drift.kind == "scale":
        s[hit] = mu[hit, None] + (1.0 + drift.strength) * (s[hit] - mu[hit, None])
    elif drift.kind == "stay":
        L[hit] = np.clip(np.floor(L[hit] * (1.0 - drift.strength)).astype(int),
                         params.min_len, int(params.T))
    elif drift.kind == "static":
        z[hit] = z[hit] + drift.strength
    elif drift.kind == "sampling":
        rate_scale[hit] = 1.0 + drift.strength
    elif drift.kind != "none":
        raise ValueError(f"unknown drift {drift.kind!r}")

    T1 = int(params.T) + 1
    hours = np.arange(T1)
    keep = hours[None, :] <= L[:, None]                        # (n, T1)

    mean = (s[:, :, None] * params.loading[None, None, :]
            + (z @ params.static_loading)[:, None, :])          # (n, T1, p)
    log_rate = (np.log(params.base_rate)[None, None, :]
                + params.informativeness * s[:, :, None]
                + np.log(rate_scale)[:, None, None])
    prob = 1.0 - np.exp(-np.exp(log_rate))
    observed = (rng.random(prob.shape) < prob) & keep[:, :, None]
    vals = mean + rng.normal(0.0, 1.0, mean.shape) * params.noise_sd[None, None, :]
    vals = np.where(observed, vals, np.nan)

    stay = np.repeat(np.arange(n), T1)
    frame = pd.DataFrame({"stay_id": stay, "hr": np.tile(hours, n)})
    for j, name in enumerate(feature_names(params.p)):
        frame[name] = vals[:, :, j].ravel()
    frame["length"] = np.repeat(L, T1)
    frame = frame[frame.hr <= np.repeat(L, T1)]
    return frame.reset_index(drop=True)
