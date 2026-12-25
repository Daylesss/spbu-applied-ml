import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def plot_accuracy() -> None:
    methods = json.loads(Path("results.json").read_text())["test"]
    values = []
    for method in ("MV", "WMV", "DS"):
        matrix = np.array(methods[method]["confusion"])
        recall = matrix.diagonal() / matrix.sum(axis=1)
        values.append([methods[method]["accuracy"], *recall])

    fig, ax = plt.subplots(figsize=(7.6, 2.8), layout="constrained")
    ax.pcolormesh(
        np.arange(5) - 0.5, np.arange(4) - 0.5, values,
        cmap="Blues", vmin=0.45, vmax=0.9,
    )
    ax.invert_yaxis()
    for row, scores in enumerate(values):
        for col, value in enumerate(scores):
            ax.text(
                col, row, f"{value:.0%}", ha="center", va="center",
                color="white" if value >= 0.73 else "#142b3a", fontsize=13,
            )
    ax.axvline(0.5, color="white", linewidth=4)
    ax.set_xticks(
        range(4), ["Весь тест", "Нерелевантные", "Частично\nрелевантные", "Релевантные"]
    )
    ax.set_yticks(range(3), ["Большинство", "С весами", "Dawid–Skene"])
    ax.set_title("Доля верных оценок", loc="left", pad=10)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    fig.savefig("accuracy.svg", metadata={"Date": None})
    plt.close(fig)


def plot_workload() -> None:
    with Path("votes.csv").open(newline="") as stream:
        counts = Counter(int(row["worker"]) for row in csv.DictReader(stream))
    workers = sorted(counts)
    loads = [counts[worker] for worker in workers]
    fig, (panel, dist) = plt.subplots(2, 1, figsize=(8.5, 5), layout="constrained")
    panel.bar(workers, loads, color="#226b86")
    panel.set(xlabel="ID асессора", ylabel="Количество оценок", xticks=workers)
    panel.tick_params(axis="x", labelsize=8, length=0)

    width = 50
    edges = np.arange(min(loads) // width, max(loads) // width + 2) * width
    dist.hist(loads, bins=edges, color="#459487", edgecolor="white")
    median = np.median(loads)
    dist.axvline(median, color="#8f4424", linestyle="--", label=f"Медиана · {median:g}")
    dist.set(xlabel="Количество оценок на асессора", ylabel="Число асессоров", xticks=edges)
    dist.yaxis.set_major_locator(MaxNLocator(integer=True))
    dist.legend(frameon=False)
    for ax in (panel, dist):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("workload.svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "crowd-votes"})
    plot_accuracy()
    plot_workload()


if __name__ == "__main__":
    main()
