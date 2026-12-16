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
