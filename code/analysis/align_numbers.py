"""Align the numbers across the three papers.

One substantive correction and one cosmetic one.

The output channel's size was reported as 0.11 at 100 splits and 0.08 at 200. A separate 500-split
run with a different seed gave 0.034. These are independent estimates of the same quantity; pooled
they are 33/700 = 0.047 [0.034, 0.065], which is nominal. The channel is not liberal and the earlier
figures were sampling noise.

The padding result in Paper 2 was an unreproducible single number; it is replaced by the
dose-response from Paper 1, and the reference-leak figure moves from 34% (imaging) to 39% (sepsis).
"""
from __future__ import annotations

import io
import os

P1 = r"D:\drift_monitoring\paper1_methods\manuscript\main.tex"
P2 = r"D:\drift_monitoring\paper2_drift_not_harm\manuscript\main.tex"
P2S = r"D:\drift_monitoring\paper2_drift_not_harm\manuscript\supplement.tex"

P1_TABLE_OLD = r"""channel & rejections & rate & 95\% CI \\
\midrule
static  & 7/200  & 0.035 & [0.017, 0.070] \\
dynamic & 6/200  & 0.030 & [0.014, 0.064] \\
output  & 16/200 & 0.080 & [0.050, 0.126] \\"""

P1_TABLE_NEW = r"""channel & splits & rejections & rate & 95\% CI \\
\midrule
static  & 200 & 7  & 0.035 & [0.017, 0.070] \\
dynamic & 200 & 6  & 0.030 & [0.014, 0.064] \\
output  & 700 & 33 & 0.047 & [0.034, 0.065] \\"""

P1_TEXT_OLD = r"""The two trajectory channels hold their size. The output channel, which monitors a one-dimensional
score trajectory, is at 8\% with a lower confidence limit of 5.0\%: mildly liberal, worth noting and
not severe enough to change any conclusion. We report it rather than adjust it, since the adjustment
would have to be calibrated on the same reference and would reintroduce the problem
of \S\ref{sec:sequential}."""

P1_TEXT_NEW = r"""All three channels hold their size. The output channel is worth a remark because it was the one
that looked wrong: a first run at 100 splits put it at 0.11, a second at 200 splits at 0.08, and a
third at 500 splits with a different split seed at 0.034. Those are independent estimates of the
same quantity, and pooled they are 33/700 = 0.047 [0.034, 0.065]. The channel is not liberal; the
early figures were sampling noise. We report the pooled estimate and the history, because a size
study with a few hundred replications is precisely where a 0.05 becomes a 0.11 by accident."""

P2_PAD_OLD = r"""On a length-of-stay-only null in our simulation study, padding produced a
57.5\% false-alarm rate where \autoref{eq:weights} produced 0.025. The fourth power concentrates
the comparison on the part of the stay that most patients actually reach; Appendix~S2 reports
sensitivity to the exponent."""

P2_PAD_NEW = r"""In a simulation in which the generating process is identical in both arms and only the
observation window shortens, the alarm rate is monotone in the shortening: from 0.055 at equal
lengths to 0.805 at a quarter of the length, against a nominal 0.05, with the weight applied it
stays between 0.05 and 0.095 throughout, and a genuine covariate shift is still detected in every
stream \citep{ma2025methods}. The fourth power concentrates the comparison on the part of the stay
that most patients actually reach; Appendix~S2 reports sensitivity to the exponent."""

P2_LEAK_OLD = r"""A window that lies inside the reference set is closer to it than an incoming batch is: in the imaging
arm such windows have $34\%$ smaller $\mmd^2$ spread than windows drawn from a monitoring split, so
$\sigma_0$ is underestimated and the limit is set too low. In our first sepsis implementation the
effect was catastrophic --- calibrating Phase-I windows from the reference set produced \emph{10 of
10} alarms on a drift-free stream."""

P2_LEAK_NEW = r"""A window that lies inside the reference set is closer to it than an incoming batch is: on the sepsis
arm the $\mmd^2$ spread is $39\%$ narrower, and the 99th percentile of the inside null
($-0.001369$) lies below the mean of the outside null ($-0.000303$), so a limit set from it is
exceeded by essentially every genuine window. In our first implementation the effect was
catastrophic --- calibrating Phase-I windows from the reference set produced \emph{10 of 10} alarms
on a drift-free stream."""

P2S_PAD_OLD = r"""simulation study, padding gave a 57.5\% false-alarm rate where the coverage weight gave 0.025."""

P2S_PAD_NEW = r"""simulation study, where the generating process is identical in both arms and only the observation
window shortens, the padded alarm rate rises from 0.055 at equal lengths to 0.805 at a quarter of
the length, against a nominal 0.05; with the weight applied it stays between 0.05 and 0.095."""

P2S_SIZE_OLD = r"""Table~\ref{tab:s08} records the size calibration, including a correction. A 100-split estimate
of 0.11 for the output channel looked like mild anti-conservatism; a 500-split re-run returned
0.034 (Wilson 0.021--0.054). The first estimate was Monte Carlo noise, which is a caution about
calibration studies with few replications rather than a property of the statistic."""

P2S_SIZE_NEW = r"""Table~\ref{tab:s08} records the size calibration, including a correction. The output channel was
estimated at 0.11 over 100 splits, 0.08 over 200 and 0.034 over 500 with a different split seed.
Pooled over all 700 the rate is 0.047 (Wilson 0.034--0.065), which is nominal. The early figures
were Monte Carlo noise, which is a caution about calibration studies with few replications rather
than a property of the statistic."""

P2S_LEAK_OLD = r"""windows drawn from the reference split itself, sets the limit too low: such windows have 34\%"""

P2S_LEAK_NEW = r"""windows drawn from the reference split itself, sets the limit too low: such windows have 39\%"""


def apply(path, pairs):
    s = open(path, encoding="utf-8").read()
    n = 0
    for a, b in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            n += 1
        else:
            print("  MISS in", os.path.basename(path), ":", a.split("\n")[0][:60])
    open(path, "w", encoding="utf-8").write(s)
    print(f"{os.path.basename(path)}: {n}/{len(pairs)} applied")


def main():
    # widen the size table for the extra column
    s = open(P1, encoding="utf-8").read()
    s = s.replace(r"\begin{tabular}{@{}lccc@{}}" + "\n" + r"\toprule" + "\n" + r"channel & rejections",
                  r"\begin{tabular}{@{}lcccc@{}}" + "\n" + r"\toprule" + "\n" + r"channel & splits & rejections")
    open(P1, "w", encoding="utf-8").write(s)

    apply(P1, [(P1_TABLE_OLD, P1_TABLE_NEW), (P1_TEXT_OLD, P1_TEXT_NEW)])
    apply(P2, [(P2_PAD_OLD, P2_PAD_NEW), (P2_LEAK_OLD, P2_LEAK_NEW)])
    apply(P2S, [(P2S_PAD_OLD, P2S_PAD_NEW), (P2S_SIZE_OLD, P2S_SIZE_NEW),
                (P2S_LEAK_OLD, P2S_LEAK_NEW)])


if __name__ == "__main__":
    main()
