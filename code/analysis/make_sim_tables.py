"""Turn the simulation and eICU result tables into LaTeX, in the paper's table style."""
from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SIM = os.path.join(REPO, "results", "simulation")
TAB = os.path.join(REPO, "results", "tables")
OUT = os.path.join(TAB, "tex")
os.makedirs(OUT, exist_ok=True)


def _wrap(body, caption, label, cols):
    return (r"\begin{table}[htbp]" "\n" r"\centering" "\n"
            + r"\caption{" + caption + "}" "\n"
            + r"\label{" + label + "}" "\n"
            + r"\small" "\n"
            + r"\begin{tabular}{@{}" + cols + r"@{}}" "\n"
            + r"\toprule" "\n" + body + r"\bottomrule" "\n"
            + r"\end{tabular}" "\n" r"\end{table}" "\n")


def sim_size():
    d = pd.read_csv(os.path.join(SIM, "e1_size.csv"))
    rows = "\n".join(
        f"{int(r.n)} & {r.functional:.3f} & {r.padded:.3f} & {r['row']:.3f} \\\\"
        for _, r in d.iterrows())
    body = ("batch size & coverage-weighted & padded & row-level \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "Size of the three statistics at a nominal 5\\%, with nothing changed. "
                "One hundred replications per cell.",
                "tab:sim-size", "lccc")
    open(os.path.join(OUT, "tab_sim_size.tex"), "w", encoding="utf-8").write(tex)


def sim_padding():
    d = pd.read_csv(os.path.join(SIM, "e3_padding.csv"))
    rows = "\n".join(
        f"{(1-r.shorten)*100:.0f}\\% & {r.len_ref:.1f} & {r.len_tgt:.1f} & "
        f"{r.functional:.3f} & {r.padded:.3f} \\\\"
        for _, r in d.iterrows())
    body = ("observed & mean length & mean length & coverage- & padded \\\\\n"
            " & (reference) & (batch) & weighted & \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "The padding bias. The batch is observed for a fraction of the reference length; "
                "the process is unchanged, so every alarm is a false one. One hundred replications "
                "per cell.",
                "tab:sim-padding", "lcccc")
    open(os.path.join(OUT, "tab_sim_padding.tex"), "w", encoding="utf-8").write(tex)


def sim_unit():
    d = pd.read_csv(os.path.join(SIM, "e4_unit.csv"))
    rows = "\n".join(
        f"{r.phi:.2f} & {r.patient:.3f} & {r['row']:.3f} \\\\" for _, r in d.iterrows())
    body = ("$\\varphi$ & patient-level & row-level \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "The permutation unit, with nothing changed. $\\varphi$ is the within-patient "
                "dependence of the latent state. One hundred replications per cell.",
                "tab:sim-unit", "lcc")
    open(os.path.join(OUT, "tab_sim_unit.tex"), "w", encoding="utf-8").write(tex)


def sim_limit():
    d = pd.read_csv(os.path.join(SIM, "e5_threshold.csv"))
    rows = "\n".join(
        f"{r['null']} & {r.route} & {r.h:.2f} & {r.realised:.3f} \\\\" for _, r in d.iterrows())
    body = ("null & route & limit $h$ & realised \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "The sequential limit, target 5\\% per stream over ten looks, allowance 0.5. "
                "The leaked row calibrates on windows drawn from inside the reference.",
                "tab:sim-limit", "llcc")
    open(os.path.join(OUT, "tab_sim_limit.tex"), "w", encoding="utf-8").write(tex)


def sim_sens():
    d = pd.read_csv(os.path.join(SIM, "e6_sensitivity.csv"))
    nice = {"coverage_power": "coverage exponent", "window": "window (hours)"}
    rows = "\n".join(
        f"{nice.get(r.knob, r.knob)} & {r.value} & {r['size']:.3f} & {r.power:.3f} \\\\"
        for _, r in d.iterrows())
    body = ("knob & value & size & power \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "Sensitivity: the coverage exponent and the window length moved from their "
                "defaults. Size under no change, power against a displacement of 0.2 SD.",
                "tab:sim-sens", "llcc")
    open(os.path.join(OUT, "tab_sim_sens.tex"), "w", encoding="utf-8").write(tex)


def sim_misspec():
    d = pd.read_csv(os.path.join(SIM, "e7_misspec.csv"))
    rows = "\n".join(
        f"{r.jump_rate:.2f} & {r['size']:.3f} \\\\" for _, r in d.iterrows())
    body = ("jump rate & size \\\\\n\\midrule\n" + rows + "\n")
    tex = _wrap(body,
                "Misspecification: trajectories generated with permanent jumps, so that the "
                "piecewise-linear representation is wrong by construction.",
                "tab:sim-misspec", "lc")
    open(os.path.join(OUT, "tab_sim_misspec.tex"), "w", encoding="utf-8").write(tex)


def eicu():
    d = pd.read_csv(os.path.join(TAB, "eicu_cells.csv"), keep_default_na=False)
    order = ["control", "temporal", "site", "both"]
    lab = {"control": "same site, same year",
           "temporal": "same sites, next year",
           "site": "another site, same year",
           "both": "another site, next year"}
    rows = []
    for cell in order:
        s = d[d.cell == cell].set_index("channel")
        rows.append(f"{lab[cell]} & {s.loc['dynamic','alarm_rate']:.3f} & "
                    f"{s.loc['output','alarm_rate']:.3f} \\\\")
    body = ("cell & inputs & scores \\\\\n\\midrule\n" + "\n".join(rows) + "\n")
    tex = _wrap(body,
                "The 2$\\times$2 on the eICU arm. Alarm rate per stream of ten batches of 100 "
                "stays, threshold calibrated on a disjoint shadow at 5\\% per stream.",
                "tab:eicu", "lcc")
    open(os.path.join(OUT, "tab_eicu.tex"), "w", encoding="utf-8").write(tex)


if __name__ == "__main__":
    for f in (sim_size, sim_padding, sim_unit, sim_limit, sim_sens, sim_misspec, eicu):
        try:
            f()
            print("wrote", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "-", e)
