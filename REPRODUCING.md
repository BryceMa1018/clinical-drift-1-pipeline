# Reproducing A monitoring pipeline for irregular longitudinal data

Each row is a script, what it produces, and roughly how long it takes on a laptop.

| script | produces | time |
|---|---|---|
| `code/analysis/run_padding_bias.py` | the representation | 2 min |
| `code/analysis/run_power_curve.py` | power against shift and sample size | 30 s |
| `code/analysis/run_size_500.py` | size of the three channels | 19 min |
| `code/analysis/run_cusum_limits.py` | the two sequential limits | 20 s |
| `code/analysis/run_reference_leak.py` | the calibration stream must be disjoint | 10 s |
| `code/analysis/run_update_eval.py` | the update experiment | 2 min |
| `code/analysis/figures_padding.py` | figure 3 | 5 s |
| `code/analysis/figures_paper1.py` | figures 2 and 4 | 5 s |

All scripts write to `code/analysis/out/`; the curated tables the manuscript
cites were copied into `results/tables/`.

Run `python verify_data.py` first: it reports which inputs are present.
