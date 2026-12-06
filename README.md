# A monitoring pipeline for irregular longitudinal data

Code, results and manuscript.

**Target.** Statistics in Medicine. Manuscript in preparation, 15 pages.

## What the paper shows

* Padding to a common grid raises the alarm rate on a change in observation length alone from 5% to 80.5%; a coverage-weighted representation holds it at 9.5% without losing power.
* Permuting rows rather than patients rejects in every one of forty draws from a single distribution; the patient-level test holds 5%.
* The sequential limit can be set by the stationary integral equation or by the bootstrap quantile, and the two agree to 0.5% on the sepsis arm.
* Updating the model after an alarm repairs calibration but not discrimination, and the metric used to judge it decides which arm appears to win.

## What is in this repository

| `manuscript/` | main.tex, main.pdf |
| `code/analysis/` | every script that produces a number in the paper |
| `code/mmd_ts/` | the ragged-trajectory MMD library (vendored) |
| `data/` | documentation, schema and the SQL; no patient data |
| `results/tables/` | the CSV behind every table |
| `results/figures/` | the four figures |

## What is not in this repository

**No patient data.** Every dataset behind this paper is either credentialed or released under a
data use agreement, and none of it can be redistributed here. The frozen model, the derived
delivery table and the preprocessing statistics are also derived from that data and are excluded.
`data/README.md` says exactly what is needed, where to get it, and where to put it. The SQL that
builds the extract is in `data/sql/`.

The aggregate result tables in `results/` carry every number the paper reports, so the numbers can
be checked without the data even though the pipeline cannot be re-run without it.

## Reproducing

With the data in place as `data/README.md` describes:

```bash
python verify_data.py                 # reports what is present and what is missing
python code/analysis/run_padding_bias.py      # the representation
python code/analysis/run_power_curve.py      # power against shift and sample size
python code/analysis/run_size_500.py      # size of the three channels
python code/analysis/run_cusum_limits.py      # the two sequential limits
python code/analysis/run_reference_leak.py      # the calibration stream must be disjoint
python code/analysis/run_update_eval.py      # the update experiment
python code/analysis/figures_padding.py      # figure 3
python code/analysis/figures_paper1.py      # figures 2 and 4
```

See `REPRODUCING.md` for the map from each table and figure to the script and inputs that produce
it.

## Licence

Code is released under the MIT licence (`LICENSE`). The manuscript, the figures and the tables are
copyright the author; cite the paper if you use them. The underlying datasets keep their own terms
and are not covered by this repository's licence.

## Citation

See `CITATION.cff`.
