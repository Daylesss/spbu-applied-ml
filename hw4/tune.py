import argparse
import json
import time
from pathlib import Path

from gepa.optimize_anything import (
    EngineConfig,
    GEPAConfig,
    ReflectionConfig,
    optimize_anything,
)

from codex_client import SOL, complete
from labeling import COMPACT, EN, append_record, parse, prompt, read_rows


def tune(directory: Path, prompt_path: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "calls.jsonl"
    if log.exists():
        raise FileExistsError(
            "Use a new tuning run directory or archive the previous run."
        )
    rows = read_rows("development.csv")
    partitions = {}
    for split in ("train", "valid"):
        subset = [row for row in rows if row["split"] == split]
        partitions[split] = [subset[i : i + 4] for i in range(0, len(subset), 4)]

    def evaluate(candidate: str, example: list[dict]) -> tuple[float, dict]:
        record = complete(SOL, prompt(candidate, COMPACT, example))
        pred = parse(record["reply"], example)
        mistakes = [
            {"ticket": row["text"], "expected": row["label"], "actual": pred[row["id"]]}
            for row in example
            if pred[row["id"]] != row["label"]
        ]
        quality = 1 - len(mistakes) / len(example)
        length = len(candidate.encode())
        append_record(
            log,
            {
                **record,
                "variant": "evaluation",
                "predictions": pred,
                "accuracy": quality,
                "prompt_bytes": length,
            },
        )
        return quality - 0.02 * length / (length + 150), {
            "accuracy": quality,
            "errors": mistakes,
            "instruction_bytes": length,
            "goal": "Keep all routing rules in the shortest clear English instruction.",
        }

    def reflect(messages: str | list[dict]) -> str:
        text = (
            messages
            if isinstance(messages, str)
            else "\n".join(str(message["content"]) for message in messages)
        )
        record = complete(SOL, text)
        append_record(log, {**record, "variant": "reflection"})
        return record["reply"]

    started = time.perf_counter()
    result = optimize_anything(
        seed_candidate=EN,
        evaluator=evaluate,
        dataset=partitions["train"],
        valset=partitions["valid"],
        objective="Maximize routing accuracy on library tickets, then minimize instruction bytes.",
        config=GEPAConfig(
            engine=EngineConfig(
                seed=11,
                max_metric_calls=18,
                max_candidate_proposals=3,
                parallel=False,
                use_cloudpickle=False,
            ),
            reflection=ReflectionConfig(
                reflection_lm=reflect, reflection_minibatch_size=1
            ),
            refiner=None,
        ),
    )
    prompt_path.write_text(result.best_candidate.strip() + "\n")
    (directory / "selection.json").write_text(
        json.dumps(
            {
                "wall_seconds": time.perf_counter() - started,
                "candidates": result.candidates,
                "validation_scores": result.val_aggregate_scores,
                "selected": result.best_idx,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("runs/tuning-new"))
    parser.add_argument("--prompt", type=Path, default=Path("tuned_prompt_new.txt"))
    args = parser.parse_args()
    tune(args.directory, args.prompt)
