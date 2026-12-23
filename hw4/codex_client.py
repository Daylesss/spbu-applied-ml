import asyncio
import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.2-astra"
RATES = {SOL: (50, 2.5, 250), ASTRA: (200, 10, 1000)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def complete(model: str, prompt: str) -> dict:
    started = now()
    with tempfile.TemporaryDirectory(prefix="library-eval-") as directory:
        command = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--json",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            directory,
            "-c",
            'model_reasoning_effort="low"',
            "-m",
            model,
            "-",
        ]
        start = time.perf_counter()
        response = subprocess.run(
            command,
            check=False,
            input=prompt,
            text=True,
            capture_output=True,
            cwd=directory,
            timeout=180,
        )
        seconds = time.perf_counter() - start
    events = [json.loads(line) for line in response.stdout.splitlines() if line.strip()]
    if response.returncode:
        errors = [
            e.get("message", e.get("error"))
            for e in events
            if "error" in e or "message" in e
        ]
        raise RuntimeError(f"Codex failed: {errors or response.stderr[-800:]}")
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    if any(item["type"] not in {"reasoning", "agent_message"} for item in items):
        raise ValueError("A tool was used during a labeling request.")
    replies = [
        i["text"]
        for i in items
        if i["type"] == "agent_message" and i.get("phase") in (None, "final_answer")
    ]
    (usage,) = [e["usage"] for e in events if e["type"] == "turn.completed"]
    if not replies or usage["input_tokens"] <= 0 or usage["output_tokens"] <= 0:
        raise ValueError("Missing answer or token telemetry.")
    input_rate, cache_rate, output_rate = RATES[model]
    cached = usage["cached_input_tokens"]
    credits = (
        (usage["input_tokens"] - cached) * input_rate
        + cached * cache_rate
        + usage["output_tokens"] * output_rate
    ) / 1e6
    return {
        "model": model,
        "utc": started,
        "seconds": seconds,
        **usage,
        "estimated_credits": credits,
        "reply": replies[-1],
    }


async def quota() -> dict:
    process = await asyncio.create_subprocess_exec(
        "codex",
        "app-server",
        "--listen",
        "stdio://",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def request(number: int, method: str, params: dict) -> dict:
        msg = {"id": number, "method": method, "params": params}
        process.stdin.write((json.dumps(msg) + "\n").encode())
        await process.stdin.drain()
        while line := await process.stdout.readline():
            event = json.loads(line)
            if event.get("id") == number:
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                return event["result"]
        raise RuntimeError("Account telemetry stream closed.")

    try:
        async with asyncio.timeout(25):
            await request(
                1,
                "initialize",
                {"clientInfo": {"name": "library_eval", "version": "1"}},
            )
            process.stdin.write(b'{"method":"initialized"}\n')
            raw = (await request(2, "account/rateLimits/read", {}))["rateLimits"]
            return {key: raw.get(key) for key in ("limitId", "primary", "secondary")}
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


def save_quota(directory: Path, phase: str) -> None:
    try:
        snapshot = asyncio.run(quota())
    except (OSError, RuntimeError, TimeoutError) as error:
        snapshot = {"unavailable": str(error)}
    with (directory / "quota.jsonl").open("a") as out:
        print(json.dumps({"phase": phase, "utc": now(), **snapshot}), file=out)
