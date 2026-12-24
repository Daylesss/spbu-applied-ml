import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_learning(results: dict) -> None:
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
    fig.savefig("learning.svg", metadata={"Date": None})
    plt.close(fig)


def plot_pseudo(first: dict, second: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 2.5), layout="constrained")
    for offset, results, label, color in [
        (0.17, first, "Запуск 1", "#226b86"),
        (-0.17, second, "Запуск 2", "#aa5328"),
    ]:
        changes = []
        for model in ("cnn", "bigru"):
            test = results[model]["test"]
            n = results[model]["sizes"]["test"]
            difference = test["pseudo"]["accuracy"] - test["supervised"]["accuracy"]
            changes.append(round(n * difference))
        bars = ax.barh(
            [1 + offset, offset], changes, height=0.28, color=color, label=label
        )
        ax.bar_label(bars, labels=[f"{d:+d}" for d in changes], padding=4)
    ax.axvline(0, color="0.35", linewidth=1)
    ax.set(
        yticks=[1, 0],
        yticklabels=["CharCNN", "BiGRU"],
        xlim=(-8, 8),
        xlabel="Изменение числа верных ответов на тесте",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig("pseudo.svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "language-id"})
    first = json.loads(Path("results.json").read_text())
    second = json.loads(Path("results_seed42.json").read_text())
    plot_learning(first)
    plot_pseudo(first, second)


if __name__ == "__main__":
    main()
