import csv
import json
from pathlib import Path
from statistics import median

from labeling import read_rows, scores


def main() -> None:
    reference = read_rows("benchmark.csv")
    summary = []
    for path in sorted(Path("runs").glob("*/protocol.json")):
        plans = json.loads(path.read_text())["plans"]
        calls = [
            json.loads(line)
            for line in path.with_name("calls.jsonl").read_text().splitlines()
        ]
        for name, (model, _, _, size) in plans.items():
            group = [call for call in calls if call["variant"] == name]
            answers = {i: p for call in group for i, p in call["predictions"].items()}
            count = sum(len(call["predictions"]) for call in group)
            if set(answers) != {row["id"] for row in reference} or count != len(
                answers
            ):
                raise ValueError(
                    f"Incomplete or duplicated predictions: {path.parent} / {name}"
                )
            accuracy, macro_f1 = scores(answers, reference)
            elapsed = sum(call["seconds"] for call in group)
            summary.append(
                {
                    "run": path.parent.name,
                    "variant": name,
                    "model": model,
                    "batch": size,
                    "calls": len(group),
                    "correct": round(accuracy * count),
                    "n": count,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "invalid": sum(code == "?" for code in answers.values()),
                    "seconds": round(elapsed, 3),
                    "median_call_s": round(median(c["seconds"] for c in group), 3),
                    "input": sum(c["input_tokens"] for c in group),
                    "cached_input": sum(c["cached_input_tokens"] for c in group),
                    "output": sum(c["output_tokens"] for c in group),
                    "estimated_credits": round(
                        sum(c["estimated_credits"] for c in group), 6
                    ),
                    "first_utc": min(c["utc"] for c in group),
                }
            )
    if not summary:
        raise ValueError("No completed runs.")
    with Path("metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
