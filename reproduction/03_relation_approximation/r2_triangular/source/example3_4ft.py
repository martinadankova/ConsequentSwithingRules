"""Reproduce the matched 4ft models in Example 3. Requires NumPy."""

import numpy as np


DATA = np.array([[-1, 1], [1, 0], [1, 1], [2, 2]])
STEP = 0.35
X_CENTERS = np.r_[-2 + STEP * np.arange(15), 3]
Y_CENTERS = np.r_[-1 + STEP * np.arange(12), 3]
X_GRID = np.linspace(-2, 3, 501)
Y_GRID = np.linspace(-1, 3, 401)


def ball(distance):
    return np.clip(2 - distance / STEP, 0, 1)


def exponential_x(distance):
    return np.exp(-distance)


def exponential_y(distance):
    return np.exp(-2 * distance)


def triangle_x(distance):
    return np.maximum(1 - distance, 0)


def triangle_y(distance):
    return np.maximum(1 - distance / 2, 0)


def target_relation(x, y, kernel_x, kernel_y, conjunction, scale=1):
    memberships_x = kernel_x(np.abs(x[:, None] - DATA[:, 0]))
    memberships_y = kernel_y(np.abs(y[:, None] - DATA[:, 1]))
    joint = conjunction(memberships_x[:, None, :], memberships_y[None, :, :])
    return np.minimum(1, joint.sum(axis=2) / scale)


def four_fold_cells(antecedents, consequents, conjunction):
    # Rows of the resulting arrays index antecedents, columns consequents.
    a = conjunction(antecedents, consequents).sum(axis=2)
    b = conjunction(antecedents, 1 - consequents).sum(axis=2)
    c = conjunction(1 - antecedents, consequents).sum(axis=2)
    d = conjunction(1 - antecedents, 1 - consequents).sum(axis=2)
    return a, b, c, d


def matched_weights(kernel_x, kernel_y, conjunction, scale=1):
    antecedents = kernel_x(np.abs(X_CENTERS[:, None, None] - DATA[:, 0]))
    consequents = kernel_y(np.abs(Y_CENTERS[None, :, None] - DATA[:, 1]))
    a, _, _, _ = four_fold_cells(antecedents, consequents, conjunction)
    return np.minimum(1, a / scale)


def evaluate_model(weights, kernel_x, kernel_y, conjunction):
    antecedents = kernel_x(np.abs(X_GRID[None, :] - X_CENTERS[:, None]))
    consequents = kernel_y(np.abs(Y_GRID[None, :] - Y_CENTERS[:, None]))
    aggregated = conjunction(weights[:, :, None], consequents[None, :, :]).max(axis=1)
    # Goedel implication: I(a,b) = 1 if a <= b, and b otherwise.
    clauses = np.where(
        antecedents[:, :, None] <= aggregated[:, None, :],
        1,
        aggregated[:, None, :],
    )
    return clauses.min(axis=0)


def main():
    cases = (
        ("R1", exponential_x, exponential_y, np.multiply, 1),
        ("R2", triangle_x, triangle_y, np.minimum, 2),
        ("R3", ball, ball, np.multiply, 1),
    )
    print("Target    Maximum absolute error    Mean absolute error")
    for name, kernel_x, kernel_y, conjunction, scale in cases:
        weights = matched_weights(kernel_x, kernel_y, conjunction, scale)
        samples = target_relation(X_CENTERS, Y_CENTERS, kernel_x, kernel_y, conjunction, scale)
        np.testing.assert_array_equal(weights, samples)

        target = target_relation(X_GRID, Y_GRID, kernel_x, kernel_y, conjunction, scale)
        model = evaluate_model(weights, kernel_x, kernel_y, conjunction)
        error = np.abs(model - target)
        print(f"{name:<10}{error.max():>22.4f}{error.mean():>23.4f}")


if __name__ == "__main__":
    main()
