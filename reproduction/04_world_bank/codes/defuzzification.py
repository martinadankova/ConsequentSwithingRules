"""Compare point predictions from the same out-of-fold WDI densities."""

import numpy as np

import experiment_core as core


METHODS = (
    "centroid",
    "mean_of_maxima",
    "mean_of_minima",
    "first_of_maxima",
    "last_of_maxima",
    "first_of_minima",
    "last_of_minima",
)


def point_predictions(densities, grid):
    """Use all grid points tied at an extremum within floating-point tolerance."""
    centroid = np.trapz(densities * grid, grid, axis=-1)
    means = []
    endpoints = []
    for reduce in (np.max, np.min):
        extremum = reduce(densities, axis=-1, keepdims=True)
        tied = np.isclose(densities, extremum, rtol=1e-12, atol=1e-14)
        means.append((tied * grid).sum(axis=-1) / tied.sum(axis=-1))
        first = tied.argmax(axis=-1)
        last = len(grid) - 1 - tied[..., ::-1].argmax(axis=-1)
        endpoints.extend((grid[first], grid[last]))
    return np.stack((centroid, *means, *endpoints), axis=-1)


def export_comparison(destination, runs, outcomes, codes):
    """Compare the defuzzifiers and assess sensitivity to the fallback rule."""
    summary_rows = []
    shared_fallback_rows = []
    prediction_rows = []
    midpoint = (core.GRID[0] + core.GRID[-1]) / 2
    lower, upper = core.GRID[[0, -1]]
    for quantifier, (metrics, _, densities, folds, _, _) in runs.items():
        predictions = point_predictions(densities, core.GRID)
        errors = abs(predictions - outcomes[None, :, None])

        np.testing.assert_allclose(errors[:, :, 0], metrics[:, :, 1], atol=1e-10, rtol=0)
        fallback = metrics[:, :, 2].astype(bool)
        uniform_predictions = [midpoint, midpoint, midpoint, lower, upper, lower, upper]
        if fallback.any():
            np.testing.assert_allclose(
                predictions[fallback],
                np.broadcast_to(uniform_predictions, predictions[fallback].shape),
                atol=1e-10,
                rtol=0,
            )
        # Keep the original point prediction on zero-area cases in the sensitivity run.
        shared_fallback_errors = np.where(
            fallback[..., None], abs(midpoint - outcomes)[None, :, None], errors
        )

        for i, model in enumerate(core.MODELS):
            zero_area = int(fallback[i].sum())
            summary_rows.append((quantifier, model, *errors[i].mean(axis=0), zero_area))
            shared_fallback_rows.append(
                (quantifier, model, *shared_fallback_errors[i].mean(axis=0), zero_area)
            )
            prediction_rows.extend(
                (quantifier, model, code, int(folds[j]), outcomes[j],
                 *predictions[i, j], int(fallback[i, j]))
                for j, code in enumerate(codes)
            )

    summary_header = ("quantifier", "model", *(f"{method}_mae_pp" for method in METHODS),
                      "zero_area")
    core.write_csv(destination / "defuzzification_summary.csv", summary_header, summary_rows)
    core.write_csv(destination / "defuzzification_shared_fallback_summary.csv", summary_header,
                   shared_fallback_rows)
    core.write_csv(
        destination / "defuzzification_predictions.csv",
        ("quantifier", "model", "iso3", "fold", "observed_pp",
         *(f"{method}_pp" for method in METHODS), "zero_area"),
        prediction_rows,
    )
