import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    results = json.loads(Path("results.json").read_text())
    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    for model, label, color in [
        ("cnn", "CharCNN", "#226b86"),
        ("bigru", "BiGRU", "#aa5328"),
    ]:
        epoch = 1
        for depth in (1, 2, 3):
            stage = results[model]["validation_by_epoch"][f"depth_{depth}"]
            accuracy = [100 * row["accuracy"] for row in stage]
            ax.plot(
                range(epoch, epoch + len(stage)),
                accuracy,
                "o-",
                color=color,
                markersize=4,
                label=label if depth == 1 else None,
            )
            epoch += len(stage)
    for boundary in (3.5, 8.5):
        ax.axvline(boundary, color="0.7", linestyle=":", linewidth=1)
    for center, title in [(2, "Голова"), (6, "+ энкодер"), (12, "Вся сеть")]:
        ax.text(center, 98.5, title, ha="center", color="0.3")
    ax.set(
        xlabel="Эпоха обучения на dpkg",
        ylabel="Accuracy на валидации, %",
        ylim=(83, 100),
        xticks=[1, 3, 5, 8, 10, 12, 15],
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "language-id"})
    fig.savefig("learning.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
