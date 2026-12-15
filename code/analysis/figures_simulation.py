"""Figures for the simulation study, in the style of the paper's other figures.

    fig_sim_padding   the dose-response that is the paper's headline
    fig_sim_unit      the permutation unit, patient against row
    fig_sim_power     detection against effect size, by cohort size

Each reads the CSV that the corresponding experiment wrote, so a figure cannot disagree
with the table it is drawn from.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SIM = os.path.join(REPO, "results", "simulation")
FIG = os.path.join(REPO, "results", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
})
INK = "#1a1a1a"
RED = "#c53030"
BLUE = "#2b6cb0"
GREY = "#8a8a8a"
AMBER = "#b7791f"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


def _read(name):
    p = os.path.join(SIM, f"{name}.csv")
    if not os.path.exists(p):
        print(f"  {name}.csv not found, skipping")
        return None
    return pd.read_csv(p)


def fig_padding():
    d = _read("e3_padding")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = (1 - d.shorten) * 100
    ax.plot(x, d.padded * 100, "o-", color=RED, lw=1.6, ms=5,
            label="padded to a common grid")
    ax.plot(x, d.functional * 100, "s-", color=BLUE, lw=1.6, ms=5,
            label="coverage-weighted")
    ax.axhline(5, color=GREY, lw=0.9, ls=":")
    ax.text(x.min(), 6.2, "nominal 5%", color=GREY, fontsize=7, ha="left")
    ax.set_xlabel("observation retained (% of the reference length)")
    ax.set_ylabel("rejection rate under a length-only change (%)")
    ax.set_ylim(0, max(20, float((d.padded * 100).max()) * 1.15))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "fig_sim_padding")


def fig_unit():
    d = _read("e4_unit")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    ax.plot(d.phi, d.row * 100, "o-", color=RED, lw=1.6, ms=5, label="permuting rows")
    ax.plot(d.phi, d.patient * 100, "s-", color=BLUE, lw=1.6, ms=5,
            label="permuting patients")
    ax.axhline(5, color=GREY, lw=0.9, ls=":")
    ax.set_xlabel("within-patient dependence $\\varphi$")
    ax.set_ylabel("rejection rate with nothing changed (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7.5, loc="center left")
    save(fig, "fig_sim_unit")


def fig_power():
    d = _read("e2_power")
    if d is None:
        return
    fig, axes = plt.subplots(1, len(d.gamma.unique()), figsize=(6.8, 2.7), sharey=True)
    if np.ndim(axes) == 0:
        axes = [axes]
    for ax, g in zip(axes, sorted(d.gamma.unique())):
        sub = d[d.gamma == g]
        for n, style, col in zip(sorted(sub.n.unique()),
                                 ("o-", "s-", "^-"), (GREY, AMBER, INK)):
            s = sub[sub.n == n].sort_values("delta")
            ax.plot(s.delta, s.power, style, color=col, lw=1.4, ms=4, label=f"n = {n}")
        ax.axhline(5, color=GREY, lw=0.8, ls=":")
        ax.set_title(f"{int(g*100)}% of admissions affected", fontsize=8)
        ax.set_xlabel("displacement (SD)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("detection rate")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig_sim_power")


if __name__ == "__main__":
    for f in (fig_padding, fig_unit, fig_power):
        f()
