import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from experiment import run
from report import main as summarize

EAST = ZoneInfo("America/New_York")
WEST = ZoneInfo("America/Los_Angeles")


def write_timing() -> None:
    with Path("metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    lines = [
        "# Рабочее и ночное окно США",
        "",
        (
            "На 23 декабря 2026 г. выбраны 10:30 PT / 13:30 ET (21:30 МСК), "
            "на 24 декабря — 01:30 PT / 04:30 ET (12:30 МСК). В каждом окне два повтора "
            "на Sol, по три независимых запроса на те же 36 объектов. "
            "Промпт, порядок объектов, размер пакета и reasoning effort фиксированы."
        ),
        "",
        (
            "Это гипотеза о разнице нагрузки. Доступны часы запросов, задержки и показания "
            "клиента. Число одновременных пользователей и загрузку серверов клиент не сообщает. "
            "[Данные о суточном ритме пользователей ИИ](https://www.tryprofound.com/blog/does-ai-keep-office-hours)"
        ),
        "",
        "| Окно | Старт PT / ET | Верно | Ввод (кэш) | Вывод | Секунды | Расчётные кредиты | Квота до → после |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    groups = {}
    for window in ("day", "night"):
        runs = [r for r in metrics if r["run"] in {f"us-{window}-1", f"us-{window}-2"}]
        groups[window] = runs
        if not runs:
            lines.append(f"| {window} | ожидается | — | — | — | — | — | — |")
        for r in runs:
            stamp = datetime.fromisoformat(r["first_utc"])
            times = f"{stamp.astimezone(WEST):%H:%M} / {stamp.astimezone(EAST):%H:%M}"
            path = Path("runs", r["run"], "quota.jsonl")
            snapshots = [json.loads(s) for s in path.read_text().splitlines()]
            valid = [s for s in snapshots if s.get("primary")]
            change = "н/д"
            if (
                valid
                and valid[0]["phase"] == "before"
                and valid[-1]["phase"] == "after"
            ):
                start, end = valid[0]["primary"], valid[-1]["primary"]
                if start["resetsAt"] == end["resetsAt"]:
                    change = f"{start['usedPercent']}% → {end['usedPercent']}% ({end['windowDurationMins']} мин)"
            lines.append(
                f"| {r['run']} | {times} | {r['correct']}/{r['n']} | "
                f"{r['input']} ({r['cached_input']}) | {r['output']} | "
                f"{float(r['seconds']):.2f} | {float(r['estimated_credits']):.3f} | {change} |"
            )
    if all(len(group) == 2 for group in groups.values()):
        lines.extend(
            [
                "",
                "Разница ночного окна относительно рабочего по медиане двух повторов:",
                "",
            ]
        )
        for group in groups.values():
            for row in group:
                row["total"] = int(row["input"]) + int(row["output"])
        for field, title in [
            ("total", "суммарные токены"),
            ("input", "входные токены"),
            ("output", "выходные токены"),
            ("seconds", "время"),
            ("estimated_credits", "расчётные кредиты"),
        ]:
            day, night = (
                median(float(r[field]) for r in groups[w]) for w in ("day", "night")
            )
            lines.append(f"- {title}: {100 * (night / day - 1):+.1f}%")
        lines.extend(
            [
                "",
                (
                    "Два повтора в одном предпраздничном интервале показывают наблюдаемую разницу. "
                    "Кэш, маршрутизация запросов и прочее использование аккаунта могут влиять на неё. "
                    "Процент использованной квоты округлён и относится ко всему аккаунту."
                ),
            ]
        )
    Path("timing.md").write_text("\n".join(lines) + "\n")


def measure(window: str, commit: bool) -> None:
    now = datetime.now(EAST)
    target = {"day": 13, "night": 4}[window]
    if abs(now.hour * 60 + now.minute - (target * 60 + 30)) > 45:
        raise ValueError(f"Outside the {window} measurement window in New York.")
    if commit:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip()
        if branch != "hw4-llm-labeling":
            raise ValueError("Scheduled commits require the homework 4 branch.")
    paths = [Path("runs", f"us-{window}-{i}") for i in (1, 2)]
    for directory in paths:
        run("timing", directory)
    summarize()
    write_timing()
    if commit:
        files = [str(p) for p in paths] + ["metrics.csv", "timing.md"]
        subprocess.run(["git", "add", "--", *files], check=True)
        changed = subprocess.run(
            ["git", "diff", "--cached", "--quiet", "--", *files], check=False
        )
        if changed.returncode == 1:
            subprocess.run(
                [
                    "git",
                    "commit",
                    "--only",
                    "-m",
                    f"feat: record US {window}time subscription measurements",
                    "--",
                    *files,
                ],
                check=True,
            )
        else:
            changed.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", choices=["day", "night"])
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    measure(args.window, args.commit)
