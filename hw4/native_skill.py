import asyncio
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from codex_client import AppServer, app_server, estimate_credits, now


async def label_with_skill(
    client: AppServer, cwd: Path, model: str, prompt: str, selected: Path | None
) -> dict:
    registry = await client.request(
        "skills/list", {"cwds": [str(cwd)], "forceReload": True}
    )
    matches = [
        s
        for group in registry["data"]
        for s in group["skills"]
        if s["name"] == "ponytail" and s["enabled"]
    ]
    if selected and not any(Path(s["path"]).resolve() == selected for s in matches):
        raise RuntimeError("Codex did not discover the project-local Ponytail skill.")
    if not selected and matches:
        raise RuntimeError("Ponytail is already enabled in the control environment.")

    thread = await client.request(
        "thread/start",
        {
            "model": model,
            "cwd": str(cwd),
            "sandbox": "read-only",
            "ephemeral": True,
        },
    )
    if thread["model"] != model:
        raise RuntimeError(f"Unexpected model: {thread['model']}")
    inputs = [{"type": "text", "text": prompt}]
    if selected:
        inputs[0]["text"] = "$ponytail\n" + prompt
        inputs.append({"type": "skill", "name": "ponytail", "path": str(selected)})
    turn = await client.request(
        "turn/start",
        {
            "threadId": thread["thread"]["id"],
            "input": inputs,
            "effort": "low",
        },
    )
    usage, reply, skill_received, completed = {}, "", False, False
    while not (completed and usage):
        event = await client.next_event()
        method, params = event.get("method"), event.get("params", {})
        if "id" in event and method:
            raise RuntimeError(f"Unexpected request from Codex: {method}")
        if params.get("threadId") != thread["thread"]["id"]:
            continue
        if method == "item/completed":
            item = params["item"]
            if item["type"] == "userMessage":
                skill_received = any(
                    i["type"] == "skill"
                    and i["name"] == "ponytail"
                    and i["path"] == str(selected)
                    for i in item["content"]
                )
            elif item["type"] == "agentMessage":
                if item.get("phase") in (None, "final_answer"):
                    reply = item["text"]
            elif item["type"] != "reasoning":
                raise RuntimeError(f"Unexpected item during labeling: {item['type']}")
        elif (
            method == "thread/tokenUsage/updated"
            and params["turnId"] == turn["turn"]["id"]
        ):
            usage = params["tokenUsage"]["total"]
        elif method == "turn/completed":
            if params["turn"]["status"] != "completed":
                raise RuntimeError(
                    str(params["turn"].get("error") or params["turn"]["status"])
                )
            completed = True

    if usage["inputTokens"] <= 0 or usage["outputTokens"] <= 0:
        raise ValueError("Missing token telemetry for the completed turn.")
    if not reply or bool(selected) != skill_received:
        raise RuntimeError("Answer or explicit skill selection could not be verified.")
    return {
        "reply": reply,
        "skill_received": skill_received,
        "input_tokens": usage["inputTokens"],
        "cached_input_tokens": usage["cachedInputTokens"],
        "output_tokens": usage["outputTokens"],
        "reasoning_output_tokens": usage["reasoningOutputTokens"],
    }


async def complete_native(model: str, prompt: str, skill: Path | None) -> dict:
    with tempfile.TemporaryDirectory(prefix="library-native-") as directory:
        cwd = Path(directory).resolve()
        await asyncio.to_thread(
            subprocess.run, ["git", "init", "-q", "--template=", str(cwd)], check=True
        )
        selected = None
        if skill:
            selected = cwd / ".agents/skills/ponytail/SKILL.md"
            selected.parent.mkdir(parents=True)
            shutil.copyfile(skill, selected)
        started = now()
        start = time.perf_counter()
        async with asyncio.timeout(180), app_server(cwd) as client:
            record = await label_with_skill(client, cwd, model, prompt, selected)
        return {
            **record,
            "utc": started,
            "model": model,
            "seconds": time.perf_counter() - start,
            "estimated_credits": estimate_credits(model, record),
        }
