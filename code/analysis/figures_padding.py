"""Figure for the padding-bias dose-response."""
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
GREEN = "#2f855a"
GREY = "#8a8a8a"


def main():
    d = pd.read_csv(os.path.join(OUT, "padding_bias.csv"))
    sweep = d[d.scenario.str.startswith("length ratio")].copy()
    sweep["ratio"] = sweep.scenario.str.split().str[-1].astype(float)
    ctrl = d[~d.scenario.str.startswith("length ratio")]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    styles = {"uniform": (RED, "o", "padded, uniform weight"),
              "flat": (GREY, "s", "padded to a common grid"),
              "coverage": (BLUE, "^", "coverage weights")}
    for rep, (c, m, lab) in styles.items():
        s = sweep[sweep.representation == rep].sort_values("ratio")
        ax.plot(s.ratio, s.rate, marker=m, ms=4, lw=1.4, color=c, label=lab)
        ax.fill_between(s.ratio, s.lo, s.hi, color=c, alpha=0.13, lw=0)

    ax.axhline(0.05, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.985, 0.022, r"nominal $\alpha=0.05$", fontsize=7.2, color=INK, ha="right")

    ax.set_xlabel("batch length relative to reference")
    ax.set_ylabel("alarm rate")
    ax.set_xlim(0.23, 1.02)
    ax.set_ylim(-0.02, 0.92)
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_padding.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote fig_padding")


if __name__ == "__main__":
    main()
