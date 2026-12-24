import argparse
import asyncio
import hashlib
import json
import random
import subprocess
from pathlib import Path

from codex_client import ASTRA, SOL, complete, save_quota
from labeling import (
    COMPACT,
    EN,
    EN_FORMAT,
    RU,
    RU_FORMAT,
    append_record,
    parse,
    prompt,
    read_rows,
)
from native_skill import complete_native


def run(
    mode: str,
    directory: Path,
    tuned_prompt: Path = Path("tuned_prompt.txt"),
    skill: Path | None = None,
) -> None:
    rows = read_rows("benchmark.csv")
    random.Random(37).shuffle(rows)
    plans = {"compact": (SOL, EN, COMPACT, 12)}
    if mode == "compare":
        plans.update(
            {
                "russian": (SOL, RU, RU_FORMAT, 12),
                "english": (SOL, EN, EN_FORMAT, 12),
                "astra": (ASTRA, EN, COMPACT, 12),
                "batch36": (SOL, EN, COMPACT, 36),
            }
        )
    if mode == "gepa":
        plans = {"gepa": (SOL, tuned_prompt.read_text().strip(), COMPACT, 12)}
    skill_text = ""
    if mode in {"ponytail", "native"}:
        if skill is None:
            raise ValueError("Supply the pinned Ponytail SKILL.md with --skill.")
        raw = skill.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != "9badd22a32e19cb884e46dfa8d3aae82bb81dfa5484105b8b4f0262df823a509":
            raise ValueError("The supplied skill differs from the benchmark version.")
        if mode == "ponytail":
            skill_text = raw.decode().split("---", 2)[2].strip()
        plans = {
            "english-control": (SOL, EN, EN_FORMAT, 12),
            "ponytail": (SOL, EN, EN_FORMAT, 12),
        }
    directory.mkdir(parents=True, exist_ok=True)
    spec = {
        "plans": plans,
        "dataset": hashlib.sha256(Path("benchmark.csv").read_bytes()).hexdigest(),
        "cli": subprocess.check_output(["codex", "--version"], text=True).strip(),
    }
    if mode in {"ponytail", "native"}:
        spec["ponytail_commit"] = "c01848810e995f356b91dfcf5d1d24fa8c5dda67"
        spec["skill_sha256"] = digest
    if mode == "native":
        spec["invocation"] = (
            "Codex app-server, explicit turn/start skill input in a new Git repository"
        )
    manifest = directory / "protocol.json"
    encoded = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError("Run directory already contains a different experiment.")
    manifest.write_text(encoded)
    path = directory / "calls.jsonl"
    finished = set()
    if path.exists():
        finished = {json.loads(line)["key"] for line in path.read_text().splitlines()}
    jobs = [
        (name, start)
        for name, (_, _, _, size) in plans.items()
        for start in range(0, len(rows), size)
    ]
    random.Random(59).shuffle(jobs)
    if len(finished) == len(jobs):
        return
    save_quota(directory, "before")
    try:
        for name, start in jobs:
            key = f"{name}-{start}"
            if key in finished:
                continue
            model, instruction, layout, size = plans[name]
            batch = rows[start : start + size]
            if skill_text and name == "ponytail":
                instruction = f"{skill_text}\n\nTask:\n{instruction}"
            request = prompt(instruction, layout, batch)
            if mode == "native":
                selected = skill if name == "ponytail" else None
                record = asyncio.run(complete_native(model, request, selected))
            else:
                record = complete(model, request)
            append_record(
                path,
                {
                    **record,
                    "key": key,
                    "variant": name,
                    "predictions": parse(record["reply"], batch),
                },
            )
            print(key, round(record["seconds"], 2), flush=True)
    finally:
        save_quota(directory, "after")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["compare", "gepa", "timing", "ponytail", "native"]
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompt", type=Path, default=Path("tuned_prompt.txt"))
    parser.add_argument("--skill", type=Path)
    args = parser.parse_args()
    run(args.mode, args.directory, args.prompt, args.skill)
