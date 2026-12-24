import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from datasets import TEST_PER_GROUP, datasets


def plot_errors() -> None:
    errors = defaultdict(list)
    with Path("results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            errors[row["dataset"], row["method"]].append(
                100 * float(row["relative_mse"])
            )

    names = ["gaussian", "unicode", "centers"]
    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
    for offset, (method, color) in enumerate(
        [("product", "#226b86"), ("tree", "#459487"), ("additive", "#aa5328")], start=-1
    ):
        samples = [errors[name, method] for name in names]
        positions = [group + 0.24 * offset for group in range(len(names))]
        ax.bar(
            positions,
            [mean(s) for s in samples],
            width=0.22,
            color=color,
            yerr=[stdev(s) for s in samples],
            capsize=3,
            label=method.title(),
        )
    ax.set_xticks(
        range(len(names)),
        ["Случайные векторы", "Названия Unicode", "Центры с шумом"],
    )
    ax.set(ylabel="Относительная MSE, %", ylim=(0, 70))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig("errors.svg", metadata={"Date": None})
    plt.close(fig)


def plot_projections() -> None:
    vectors = datasets(17)
    palette = ["#226b86", "#d1793e", "#459487", "#9463a3", "#9d922d", "#bc5562"]
    colors = np.repeat(palette, TEST_PER_GROUP)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), layout="constrained")
    for ax, name, title in zip(
        axes, ("gaussian", "unicode", "centers"),
        ("Случайные векторы", "Названия Unicode", "Центры с шумом"),
    ):
        train, test, _ = vectors[name]
        pca = PCA(n_components=2, svd_solver="full").fit(train)
        x, y = pca.transform(test).T
        ax.scatter(
            x, y, s=12, c="#647987" if name == "gaussian" else colors,
            alpha=0.8, linewidths=0,
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(
            xticks=[], yticks=[], title=title,
            xlabel=f"{pca.explained_variance_ratio_.sum():.0%} дисперсии",
        )
        ax.spines[:].set_visible(False)
    fig.savefig("projections.svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "quantization"})
    plot_errors()
    plot_projections()


if __name__ == "__main__":
    main()
