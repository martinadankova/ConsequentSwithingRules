"""Regenerate the BF example, its figures and the Section 3 rule table."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("sm", "lm", "me", "um", "bi")
NAMES = ("Small", "Lower medium", "Medium", "Upper medium", "Big")
COLORS = ("#2450A4", "#228356", "#AD6300", "#BB3643", "#7545A3")
# Approximate knots read from the surviving membership plots.
AGE = ((0, 0, .07, .27), (.115, .215, .285, .385),
       (.23, .43, .57, .77), (.615, .715, .785, .885), (.73, .93, 1, 1))
FAT = ((0, 0, .048, .188), (.115, .215, .263, .303),
       (.161, .301, .384, .484), (.395, .435, .470, .530), (.465, .565, 1, 1))
PAIRS = (("bi.age", "me.bodyfat"), ("um.age", "me.bodyfat"),
         ("me.age", "lm.bodyfat"), ("bi.age", "lm.bodyfat"),
         ("lm.age", "lm.bodyfat"), ("um.age", "lm.bodyfat"))


def memberships(values, knots):
    def ramp(left, right):
        if left == right:
            return (values >= left).astype(float)
        t = np.clip((values - left) / (right - left), 0, 1)
        return np.where(t <= .5, 2 * t**2, 1 - 2 * (1 - t)**2)

    return np.array([ramp(a, b) * (1 - ramp(c, d) if c != d else 1)
                     for a, b, c, d in knots])


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def run_nuggets(options):
    def bridge(mode, source, output):
        subprocess.run(
            [options.rscript, "--vanilla", str(Path(__file__).with_name("nuggets_bridge.R")),
             mode, str(source), str(output), *options.r_lib],
            check=True,
        )

    with TemporaryDirectory() as directory:
        work = Path(directory)
        bridge("data", "-", work / "bf.csv")
        age, fat = np.loadtxt(work / "bf.csv", delimiter=",", skiprows=1, unpack=True)
        a_names = [f"{label}.age" for label in LABELS]
        b_names = [f"{label}.bodyfat" for label in LABELS]
        age_sets, fat_sets = memberships(age, AGE), memberships(fat, FAT)
        write_csv(work / "fuzzy.csv", a_names + b_names, np.vstack((age_sets, fat_sets)).T)
        bridge("rules", work / "fuzzy.csv", work / "rules.csv")
        with (work / "rules.csv").open(newline="", encoding="utf-8") as file:
            mined = {
                (row["antecedent"].strip("{}"), row["consequent"].strip("{}")):
                np.array([float(row[cell]) for cell in ("pp", "pn", "np", "nn")])
                for row in csv.DictReader(file)
            }

    rules = {}
    for antecedent, a in zip(a_names, age_sets):
        for consequent, b in zip(b_names, fat_sets):
            key = antecedent, consequent
            exact = np.array([a @ b, a @ (1-b), (1-a) @ b, (1-a) @ (1-b)])
            counts = mined.get(key)
            if counts is None:
                if exact[0] > 1e-10:
                    raise RuntimeError(f"nuggets omitted positive-support rule {key}")
                continue
            np.testing.assert_allclose(counts, exact, rtol=0, atol=1e-5 * len(age))
            cells = exact / len(age)
            score = min(1, 1 - cells[1] + cells[0])
            confidence = exact[0] / (exact[0] + exact[1])
            rules[key] = (*cells, score, confidence)
    return age, fat, rules


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_figures(directory, age, fat, rules):
    grid = np.linspace(0, 1, 2001)
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    ax.scatter(age * 100, fat * 100, s=12, alpha=.65, color=COLORS[0], linewidths=0)
    x = np.array([age.min(), age.max()])
    ax.plot(x * 100, np.polyval(np.polyfit(age, fat, 1), x) * 100, color=COLORS[3])
    ax.set(xlabel="Age (years)", ylabel="Body fat (%)")
    save(fig, directory, "data_plot")

    for sets, xlabel, filename, labels in (
        (AGE, "Age (years)", "agesets_plot", NAMES),
        (FAT, "Body fat (%)", "fatsets_plot", ("Low", *NAMES[1:4], "High")),
    ):
        fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
        for curve, name, color in zip(memberships(grid, sets), labels, COLORS):
            ax.plot(grid * 100, curve, label=name, color=color)
        ax.set(xlabel=xlabel, ylabel="Membership degree", xlim=(0, 100), ylim=(-.03, 1.05))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.19), ncol=3, frameon=False, fontsize=8)
        save(fig, directory, filename)

    outputs = memberships(grid, FAT)
    medium, lower_medium = outputs[2], outputs[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True, layout="constrained")
    for ax, a_level, title in zip(
        axes, [memberships(np.array([age.max()]), AGE)[-1, 0], 1],
        [f"Oldest observation ({age.max()*100:.0f} years)", "Full activation (93 years)"],
    ):
        q_me = rules[PAIRS[0]][4]
        q_lm = rules[PAIRS[3]][4]
        implication = lambda b: np.minimum(1, 1 - a_level + b)
        classic = np.minimum(implication(medium), implication(lower_medium))
        switched = implication(np.maximum(np.maximum(0, q_me + medium - 1),
                                          np.maximum(0, q_lm + lower_medium - 1)))
        ax.plot(grid * 100, medium, ":", color=COLORS[2], label="Medium set")
        ax.plot(grid * 100, lower_medium, ":", color=COLORS[1], label="Lower-medium set")
        ax.plot(grid * 100, switched, color=COLORS[0], label="Weighted alternatives")
        ax.plot(grid * 100, classic, "--", color=COLORS[3], label="Minimum of implications")
        ax.set(title=title, xlabel="Body fat (%)", xlim=(10, 52), ylim=(-.04, 1.06))
        print(f"{title}: A={a_level:.6f}; min-model peak={classic.max():.6f}; "
              f"switching peak={switched.max():.6f}")
    axes[0].set_ylabel("Relation degree")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               fontsize=8, frameon=False)
    save(fig, directory, "consequent_switching")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-lib", action="append", default=[])
    options = parser.parse_args()
    age, fat, rules = run_nuggets(options)
    directory = ROOT / "figures"
    directory.mkdir(exist_ok=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    draw_figures(directory, age, fat, rules)
    write_csv(results / "rules.csv",
              ("antecedent", "consequent", "a/n", "b/n", "c/n", "d/n", "Q", "confidence"),
              ((*key, *row) for key, row in rules.items()))
    rows = []
    for key in PAIRS:
        a, b, _, _, score, confidence = rules[key]
        rows.append(r"\texttt{" + key[0] + r"} & \texttt{" + key[1]
                    + f"}} & {score:.6f} & {a:.5f} & {b:.5f} & {confidence:.3f}" + r" \\")
    (results / "selected_rules.tex").write_text(
        "\n".join(rows) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
