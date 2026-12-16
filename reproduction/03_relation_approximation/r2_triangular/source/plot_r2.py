"""Regenerate the four figures affected by g_2(t)=min(1,t/2)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from example3_4ft import (
    X_GRID, Y_GRID, X_CENTERS, Y_CENTERS, target_relation, triangle_x, triangle_y,
)


def relation(x, y):
    return target_relation(x, y, triangle_x, triangle_y, np.minimum, scale=2)


def sampled_weight_model(x_centers, y_centers, step):
    weights = relation(x_centers, y_centers)
    antecedents = np.clip(2 - abs(X_GRID[None, :] - x_centers[:, None]) / step, 0, 1)
    consequents = np.clip(2 - abs(Y_GRID[None, :] - y_centers[:, None]) / step, 0, 1)
    aggregate = np.minimum(weights[:, :, None], consequents[None, :, :]).max(axis=1)
    clauses = np.where(antecedents[:, :, None] <= aggregate[:, None, :],
                       1, aggregate[:, None, :])
    return clauses.min(axis=0)


def save_panel(values, path, label):
    fig, ax = plt.subplots(figsize=(5.4, 4.7), layout="constrained")
    panel = ax.contourf(X_GRID, Y_GRID, values.T, levels=np.linspace(0, 1, 26),
                       cmap="viridis")
    ax.set(xlabel="$x$", ylabel="$y$")
    fig.colorbar(panel, ax=ax, label=label, ticks=np.linspace(0, 1, 6))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    target = relation(X_GRID, Y_GRID)
    model = sampled_weight_model(X_CENTERS, Y_CENTERS, 0.35)
    finer = sampled_weight_model(np.linspace(-2, 3, 51), np.linspace(-1, 3, 41), 0.1)
    error = abs(target - model)
    save_panel(target, out / "R2_half_target.png", r"$R_2(x,y)$")
    save_panel(model, out / "R2_half_approximation.png", r"$\widehat{R}_2(x,y)$")
    save_panel(error, out / "R2_half_error.png", "Absolute error")
    save_panel(finer, out / "R2_half_approximation_01.png", r"$\widehat{R}_2(x,y)$")
    print(f"R2 sampled weights: max={error.max():.4f}, mean={error.mean():.4f}")


if __name__ == "__main__":
    main()