# Approximation of fuzzy relations

Run the following commands from this directory:

```text
python r1_exponential/source/generate_figures.py
python r2_triangular/source/plot_r2.py
```

Both generators require NumPy and Matplotlib. The R1 generator also uses Pillow
for its preview. Each generator writes to its own `figures/` directory.
The R2 generator uses `example3_4ft.py` for the target relation and grid.
Both examples use weights sampled from the target relation.
