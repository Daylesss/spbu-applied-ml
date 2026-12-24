import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot_variants(metrics: dict) -> None:
    variants = ["russian", "english", "compact", "batch36", "astra"]
    labels = [
        "Sol · RU, с пояснением",
        "Sol · EN, с пояснением",
        "Sol · EN, только код",
        "Sol · EN, код, один пакет",
        "Astra · EN, только код",
    ]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(8.4, 2.8), layout="constrained")
    for ax, field, title, precision in zip(
        axes,
        ("output", "seconds", "estimated_credits"),
        ("Выходные токены", "Время, с", "Расчётные кредиты"),
        (0, 1, 2),
    ):
        values = [float(metrics["evening", variant][field]) for variant in variants]
        bars = ax.barh(range(len(values)), values, height=0.56, color="#226b86")
        ax.bar_label(
            bars,
            labels=[f"{v:.{precision}f}".replace(".", ",") for v in values],
            padding=3,
        )
        ax.set(xlim=(0, max(values) * 1.35), xticks=[], title=title)
        ax.tick_params(axis="y", length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    fig.savefig("variants.svg", metadata={"Date": None})
    plt.close(fig)


def plot_timing(metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 2.3), layout="constrained")
    for row, window, color in [(1, "day", "#aa5328"), (0, "night", "#226b86")]:
        times = [float(metrics[f"us-{window}-{n}", "compact"]["seconds"]) for n in (1, 2)]
        ax.hlines(row, min(times), max(times), color=color, alpha=0.5)
        ax.scatter(times, [row, row], color=color, s=48, zorder=3)
        for value in times:
            ax.annotate(
                f"{value:.2f}".replace(".", ","), (value, row),
                xytext=(0, 8), textcoords="offset points", ha="center",
            )
    ax.set_yticks([1, 0], ["День · 13:30", "Ночь · 04:30"])
    ax.set(xlabel="Время на 36 обращений, с", ylim=(-0.45, 1.6))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.9")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig("timing.svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    with Path("metrics.csv").open(newline="") as stream:
        metrics = {(row["run"], row["variant"]): row for row in csv.DictReader(stream)}
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "llm-labeling"})
    plot_variants(metrics)
    plot_timing(metrics)


if __name__ == "__main__":
    main()
