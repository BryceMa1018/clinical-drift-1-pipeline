"""Two figures for paper 1: the ragged representation, and the power curve."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "results", "tables")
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


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


def fig_ragged():
    rng = np.random.default_rng(7)
    T = 60.0
    n = 7
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, n))
    lengths = np.sort(rng.uniform(18, 58, size=n))
    curves = []
    for i in range(n):
        t = np.arange(0, lengths[i] + 1e-9, 1.0)
        base = rng.normal(0, 1.2)
        y = base + 0.5 * np.sin(t / 7.0 + rng.uniform(0, 3)) + rng.normal(0, 0.15, t.size)
        curves.append((t, y))

    ax = axes[0]
    for (t, y), c in zip(curves, colors):
        ax.plot(t, y, color=c, lw=1.2)
        ax.plot([t[-1]], [y[-1]], "o", ms=2.8, color=c)
    ax.set_xlabel("hours since admission")
    ax.set_ylabel("standardised value")
    ax.set_title("A  ragged observation", loc="left", fontsize=9, color=INK)
    ax.set_xlim(0, T)

    ax = axes[1]
    grid = np.arange(0, T + 1e-9, 1.0)
    cov = np.mean([t[-1] >= grid for t, _ in curves], axis=0)
    for (t, y), c in zip(curves, colors):
        ax.plot(t, y, color=c, lw=1.2)
        ax.plot([T], [y[-1]], "o", ms=0, color=c)
        ax.plot(grid[grid > t[-1]], np.full((grid > t[-1]).sum(), y[-1]),
                color=c, lw=1.0, ls=(0, (2, 2)), alpha=0.8)
    ax.axvspan(grid[cov < 0.5].min() if (cov < 0.5).any() else T, T,
               color=GREY, alpha=0.12, lw=0)
    ax.text(T - 1, ax.get_ylim()[0] + 0.4 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            "tail:\nfew still\nobserved", ha="right", fontsize=7, color=GREY)
    ax.set_xlabel("hours since admission")
    ax.set_title("B  padded to the longest stay", loc="left", fontsize=9, color=INK)
    ax.set_xlim(0, T)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_ragged")


def fig_power():
    d = pd.read_csv(os.path.join(OUT, "power_curve.csv"))
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    for n, c in zip(sorted(d.n_side.unique()), ("#9ecae1", "#4292c6", "#08519c")):
        s = d[d.n_side == n].sort_values("delta")
        ax.plot(s.delta, s.detect, marker="o", ms=3.6, lw=1.4, color=c,
                label=f"n = {n} per cohort")
    ax.axhline(0.05, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.295, 0.12, "size", ha="right", fontsize=7, color=INK)
    ax.set_xlabel("displacement (standard deviations)")
    ax.set_ylabel("detection rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_power")


if __name__ == "__main__":
    fig_ragged()
    fig_power()
