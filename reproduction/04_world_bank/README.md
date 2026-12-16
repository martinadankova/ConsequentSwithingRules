# World Bank experiment

The manuscript experiment uses trapezoidal antecedents and consequents.
The driver also reproduces the paired triangular-consequent comparison.

- `codes/wdi_2022_raw/`: archived World Development Indicators API replies.
- `results/snapshot.csv`: the 192 economies used by the experiment.
- `results/summary.csv` and `results/experiment_results_trapezoid.tex`:
  scores and the LaTeX results tables.
- `results/`: the figure PDFs, folds, checkpoints, and provenance.

From this directory run with Python 3.9+, NumPy 1.26.0,
scikit-learn 1.3.1 and Matplotlib 3.8.0:

```text
python codes/compare_consequents.py
```

Use `--report-only` to regenerate the tables and figures from the saved model
checkpoints. The archived input files allow the experiment to run offline.
The manuscript figure showing the consequent membership functions is
`results/consequent_shapes.pdf`.

## Defuzzification comparison

For the trapezoidal experiment, the driver compares the original centroid with
the mean, first and last grid point attaining the global maximum or minimum.
The grid runs from 0 to 100. All grid points tied within floating-point
tolerance enter the calculation. The first and last are the smallest and
largest tied values, respectively.

- `results/defuzzification_summary.csv` reports MAE in percentage points.
  Defuzzification is applied to every predictive density. A flat density,
  including the uniform fallback, gives 50 for the centroid and means, 0 for
  the first extrema, and 100 for the last extrema.
- `results/defuzzification_shared_fallback_summary.csv` reports the same
  comparison with all point predictions set to 50 when the raw score has
  zero area. This isolates differences due to the choice of point prediction
  on the original uniform fallback.
- `results/defuzzification_predictions.csv` gives the individual predictions
  under the first convention and flags zero-area cases.

All comparisons use the same out-of-fold densities and the same model settings
selected by inner-fold CRPS. The data splits, weights and predictive densities
are shared across defuzzification rules, so the existing CRPS results apply to
all seven rules. Both the full run and `--report-only` generate these CSVs.
