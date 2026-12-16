# Age and body fat

From this directory run:

```text
python source/reconstruct.py
```

Requirements: Python with NumPy and Matplotlib, and R with `bbreg` and
`nuggets`. The source data are `bbreg::BF` (252 observations).
The run was verified with `bbreg` 2.0.2 and `nuggets` 2.1.2.
Use `--rscript PATH` for a separate R installation or
`--r-lib PATH` for an additional R library.

The four PDFs are written to `figures/`. The full rule table and the six
selected manuscript rows are written to `results/`.
