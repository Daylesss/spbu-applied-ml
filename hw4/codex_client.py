import asyncio
import json
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.2-astra"
RATES = {SOL: (50, 2.5, 250), ASTRA: (200, 10, 1000)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def estimate_credits(model: str, usage: dict) -> float:
    input_rate, cache_rate, output_rate = RATES[model]
    cached = usage["cached_input_tokens"]
    return (
        (usage["input_tokens"] - cached) * input_rate
        + cached * cache_rate
        + usage["output_tokens"] * output_rate
    ) / 1e6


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
    return {
        "model": model,
        "utc": started,
        "seconds": seconds,
        **usage,
        "estimated_credits": estimate_credits(model, usage),
        "reply": replies[-1],
    }


class AppServer:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.sequence = 0
        self.pending = deque()

    async def read(self) -> dict:
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("Codex app-server closed its output.")
        return json.loads(line)

    async def request(self, method: str, params: dict) -> dict:
        self.sequence += 1
        msg = {"id": self.sequence, "method": method, "params": params}
        self.process.stdin.write((json.dumps(msg) + "\n").encode())
        await self.process.stdin.drain()
        while True:
            event = await self.read()
            if event.get("id") == self.sequence and "method" not in event:
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                return event["result"]
            self.pending.append(event)

    async def next_event(self) -> dict:
        if self.pending:
            return self.pending.popleft()
        return await self.read()


@asynccontextmanager
async def app_server(cwd: Path | None = None) -> AsyncIterator[AppServer]:
    process = await asyncio.create_subprocess_exec(
        "codex",
        "app-server",
        "--listen",
        "stdio://",
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        client = AppServer(process)
        await client.request(
            "initialize", {"clientInfo": {"name": "library_eval", "version": "1"}}
        )
        process.stdin.write(b'{"method":"initialized"}\n')
        await process.stdin.drain()
        yield client
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


async def quota() -> dict:
    async with asyncio.timeout(25), app_server() as client:
        raw = (await client.request("account/rateLimits/read", {}))["rateLimits"]
        return {key: raw.get(key) for key in ("limitId", "primary", "secondary")}


def save_quota(directory: Path, phase: str) -> None:
    try:
        snapshot = asyncio.run(quota())
    except (OSError, RuntimeError, TimeoutError) as error:
        snapshot = {"unavailable": str(error)}
    with (directory / "quota.jsonl").open("a") as out:
        print(json.dumps({"phase": phase, "utc": now(), **snapshot}), file=out)
