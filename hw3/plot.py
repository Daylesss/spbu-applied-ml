import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


def main() -> None:
    errors = defaultdict(list)
    with Path("results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            errors[row["dataset"], row["method"]].append(
                100 * float(row["relative_mse"])
            )

    datasets = ["gaussian", "unicode", "centers"]
    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
    for offset, (method, color) in enumerate(
        [("product", "#226b86"), ("tree", "#459487"), ("additive", "#aa5328")], start=-1
    ):
        samples = [errors[dataset, method] for dataset in datasets]
        positions = [group + 0.24 * offset for group in range(len(datasets))]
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
        range(len(datasets)),
        ["Случайные векторы", "Названия Unicode", "Центры с шумом"],
    )
    ax.set(ylabel="Относительная MSE, %", ylim=(0, 70))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "quantization"})
    fig.savefig("errors.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
