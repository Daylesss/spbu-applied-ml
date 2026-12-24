import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    methods = json.loads(Path("results.json").read_text())["test"]
    values = []
    for method in ("MV", "WMV", "DS"):
        matrix = np.array(methods[method]["confusion"])
        recall = matrix.diagonal() / matrix.sum(axis=1)
        values.append([methods[method]["accuracy"], *recall])

    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "crowd-votes"})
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


if __name__ == "__main__":
    main()
