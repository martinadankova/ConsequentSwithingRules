"""Reproduce the fuzzy-consequent World Bank experiment (Python 3.9+)."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.model_selection import KFold

MODELS = ("Switching", "Mamdani", "Separate weighted", "Single consequent", "Mixture", "Marginal")
SETTINGS = list(product((3, 5, 7), (0, 0.25), (1, 3, 10)))
GRID = np.linspace(0, 100, 201)
CENTERS = np.arange(0, 101, 25)
SEED = 20261108


def load_snapshot(directory):
    def records(name):
        return json.loads((directory / (name + ".json")).read_text(encoding="utf-8-sig"))[1]

    countries = {r["id"]: r["name"] for r in records("countries")
                 if r["region"]["value"] != "Aggregates"}

    def indicator(name):
        return {r["countryiso3code"]: r["value"] for r in records(name)
                if r["date"] == "2022" and r["value"] is not None}

    electricity = indicator("electricity")
    cooking = indicator("cooking")
    codes = sorted(countries.keys() & electricity.keys() & cooking.keys())
    return [(code, countries[code], electricity[code], cooking[code]) for code in codes]


def output_memberships(y, shape="triangle"):
    triangle = np.maximum(0, 1 - np.abs(np.asarray(y)[..., None] - CENTERS) / 25)
    if shape == "triangle":
        return triangle
    if shape == "trapezoid":
        # Core radius 12.5, support radius 25; max_j B_j(y)=1 on [0,100].
        # Keep memberships intact: normalizing their sum would remove the
        # plateaus and change the meaning of the experiment.
        return np.minimum(1, 2 * triangle)
    raise ValueError(f"Unknown consequent shape: {shape}")


def input_memberships(x, m, eta):
    centers = np.linspace(0, 100, m)
    distance = np.abs(x[:, None] - centers) / (100 / (m - 1))
    return np.clip((1 + eta - distance) / (0.5 + eta), 0, 1)


def product_implication(a, b):
    return np.divide(b, a, out=np.ones(np.broadcast(a, b).shape), where=a > b)


def scores(x_train, y_train, x_test, setting, confidence, shape="triangle"):
    m, eta, tau = setting
    a_train = input_memberships(x_train, m, eta)
    a_test = input_memberships(x_test, m, eta)
    b_train = output_memberships(y_train, shape)
    b_grid = output_memberships(GRID, shape).T
    a = a_train.T @ b_train
    b = a_train.T @ (1 - b_train)
    w = (a + tau / 5) / (a + b + tau) if confidence else np.minimum(1, a / tau)
    c = (w[:, :, None] * b_grid[None, :, :]).max(axis=1)
    a_eval = a_test[:, :, None]
    return np.stack((
        product_implication(a_eval, c).min(axis=1),
        (a_eval * c).max(axis=1),
        product_implication(a_eval[..., None] * w[None, :, :, None], b_grid).min(axis=(1, 2)),
        product_implication(a_eval, b_grid[w.argmax(axis=1)]).min(axis=1),
        a_test @ w @ b_grid,
        np.broadcast_to(b_train.mean(axis=0) @ b_grid, (len(x_test), len(GRID))),
    ))


def evaluate(raw, outcome):
    area = np.trapz(raw, GRID, axis=-1)
    zero = area == 0
    density = np.divide(raw, area[..., None], out=np.full_like(raw, 0.01),
                        where=~zero[..., None])
    density = (1 - 1e-6) * density + 1e-8
    interval_area = 0.25 * (density[..., :-1] + density[..., 1:])
    cdf = np.concatenate((np.zeros_like(area[..., None]), np.cumsum(interval_area, axis=-1)), axis=-1)
    # Split the trapezoidal CRPS integral at the actual observation.
    loss = np.empty_like(area)
    for row, y in enumerate(outcome):
        left = GRID < y
        right = GRID > y
        at_y = np.array([np.interp(y, GRID, f) for f in cdf[:, row]])
        below = np.column_stack((cdf[:, row, left], at_y))
        above = np.column_stack((at_y, cdf[:, row, right]))
        loss[:, row] = (np.trapz(below**2, np.r_[GRID[left], y], axis=-1)
                        + np.trapz((1 - above)**2, np.r_[y, GRID[right]], axis=-1)) / 100
    mae = abs(np.trapz(density * GRID, GRID, axis=-1) - outcome)
    return loss, mae, zero, density


def nested(x, y, confidence, shape="triangle"):
    metrics = np.empty((len(MODELS), len(y), 3))
    matched = np.empty((len(MODELS), len(y)))
    densities = np.empty((len(MODELS), len(y), len(GRID)))
    fold_ids = np.zeros(len(y), dtype=int)
    choices, inner_folds = [], []
    folds = KFold(5, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(folds.split(x), 1):
        print(f"{shape} {'confidence' if confidence else 'simple'}: outer fold {fold}/5", flush=True)
        fold_ids[test] = fold
        inner = [(train[i], train[j]) for i, j in
                 KFold(3, shuffle=True, random_state=SEED + fold).split(train)]
        inner_folds.extend((fold, k, row) for k, (_, val) in enumerate(inner, 1) for row in val)
        validation = np.zeros((len(SETTINGS), len(MODELS)))
        for i, setting in enumerate(SETTINGS):
            for fit, valid in inner:
                loss, *_ = evaluate(scores(x[fit], y[fit], x[valid], setting, confidence, shape), y[valid])
                validation[i] += loss.sum(axis=1)
        chosen = validation.argmin(axis=0)
        chosen[-1] = 0  # The marginal baseline has no tuned parameters.
        for model, setting_index in enumerate(chosen):
            setting = SETTINGS[setting_index]
            choices.append((fold, MODELS[model], *setting) if model < len(MODELS) - 1
                           else (fold, MODELS[model], "", "", ""))
            raw = scores(x[train], y[train], x[test], setting, confidence, shape)[model:model + 1]
            loss, mae, zero, density = evaluate(raw, y[test])
            metrics[model, test] = np.column_stack((loss[0], mae[0], zero[0]))
            densities[model, test] = density[0]
        raw = scores(x[train], y[train], x[test], SETTINGS[chosen[0]], confidence, shape)
        matched[:, test] = evaluate(raw, y[test])[0]
    return metrics, matched, densities, fold_ids, choices, inner_folds


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_tables(path, runs):
    chunks = []
    for name, caption in (("simple", "Simple support quantifier"),
                          ("confidence", "Conditional-confidence quantifier")):
        metrics = runs[name][0]
        rows = [f"{model} & {values[:, 0].mean():.5f} & {values[:, 1].mean():.2f}"
                f" & {int(values[:, 2].sum())} " + r"\\"
                for model, values in zip(MODELS, metrics)]
        chunks.extend([r"\begin{table}[htbp]\centering",
                       r"\caption{" + caption + ": independently tuned outer-fold results.}",
                       r"\label{tab:wdi-" + name + "}",
                       r"\begin{tabular}{lrrr}\toprule Model & CRPS/100 & MAE (pp) & Zero area\\\midrule",
                       *rows, r"\bottomrule\end{tabular}\end{table}"])
    chunks.extend([r"\begin{table}[htbp]\centering",
                   r"\caption{Normalized CRPS at the switching model's selected settings.}",
                   r"\label{tab:wdi-matched}",
                   r"\begin{tabular}{lrr}\toprule Model & Simple & Conditional\\\midrule"])
    chunks.extend(f"{model} & {runs['simple'][1][i].mean():.5f}"
                  f" & {runs['confidence'][1][i].mean():.5f} " + r"\\"
                  for i, model in enumerate(MODELS))
    chunks.append(r"\bottomrule\end{tabular}\end{table}")
    path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def plot(path, x, y, predictions):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    axes[0].scatter(x, y, s=12, alpha=0.6)
    axes[0].set(xlabel="Electricity access (%)", ylabel="Clean cooking access (%)")
    axes[1].plot(GRID, output_memberships(GRID))
    axes[1].set(xlabel="Clean cooking access (%)", ylabel="Consequent membership")
    selected = (x >= 80) & (x < 95)
    for name, density in zip(MODELS, predictions):
        axes[2].plot(GRID, density[selected].mean(axis=0), label=name)
    axes[2].set(xlabel="Clean cooking access (%)", ylabel="Mean predictive density")
    axes[2].legend(fontsize=7)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "wdi_2022_raw")
    parser.add_argument("--out", type=Path, default=here / "wdi_results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_snapshot(args.data)
    codes = [row[0] for row in rows]
    x, y = np.array([row[2:] for row in rows], dtype=float).T
    write_csv(args.out / "snapshot.csv", ("iso3", "economy", "electricity", "clean_cooking"), rows)
    runs = {name: nested(x, y, confidence)
            for name, confidence in (("simple", False), ("confidence", True))}
    for name, (metrics, matched, densities, folds, choices, inner) in runs.items():
        write_csv(args.out / f"{name}_losses.csv",
                  ("model", "iso3", "fold", "crps_normalized", "absolute_error", "zero_area", "matched_crps"),
                  ((model, code, folds[j], *metrics[i, j], matched[i, j])
                   for i, model in enumerate(MODELS) for j, code in enumerate(codes)))
        write_csv(args.out / f"{name}_choices.csv", ("fold", "model", "m", "eta", "tau"), choices)
        write_csv(args.out / "inner_folds.csv", ("outer_fold", "inner_fold", "iso3"),
                  ((fold, k, codes[j]) for fold, k, j in inner))
        np.savez_compressed(args.out / f"{name}_densities.npz", densities=densities, grid=GRID,
                            codes=np.array(codes), models=np.array(MODELS))
    write_tables(args.out / "experiment_results_v3.tex", runs)
    plot(args.out / "wdi_fuzzy_v3.png", x, y, runs["simple"][2])
    provenance = {"economies": len(rows), "numpy": np.__version__, "sklearn": sklearn.__version__,
                  "matplotlib": matplotlib.__version__, "seed": SEED,
                  "snapshot_sha256": hashlib.sha256((args.out / "snapshot.csv").read_bytes()).hexdigest()}
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
