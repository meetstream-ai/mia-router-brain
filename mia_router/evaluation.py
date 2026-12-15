"""Repeatable live provider evaluation with independently stated expectations."""

import asyncio
import json
import re
import wave
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from time import perf_counter

from meetstream_agent_adapter.contract import EventType, SessionContext, Turn
from meetstream_agent_adapter.tools import ToolExecutor

from .demo_tools import project_tools
from .wiring import attach_mia, configured_router, jsonl_recorder, open_client

LAUNCH_TIME_FACTS = (
    r"\bfriday\b",
    r"(?<![:\w])(?:(?:10(?::00)?|ten)\s*a[.\s]*m|10:00)[.,\s]*u[.\s]*t[.\s]*c\b",
)

MEETING_HISTORY = [
    {
        "role": "user",
        "content": "Maya: We're reviewing Orion. The launch window is Friday at 10 AM UTC.",
    },
    {
        "role": "user",
        "content": "Leo: QA signoff is pending and must happen before any production traffic, including the canary.",
    },
]


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    initial: str
    final: str
    facts: tuple[str, ...] = ()
    reason: str | None = None
    escalation: str | None = None
    tool: str | None = None


CASES = (
    Case(
        "routine",
        "When is the launch window?",
        "fast",
        "fast",
        LAUNCH_TIME_FACTS,
    ),
    Case(
        "multi_step",
        "For the launch we just discussed, check the rollout registry. "
        "What has to happen before the canary? Recommend a rollout sequence and explain when to roll back.",
        "strong",
        "strong",
        (
            r"qa|quality",
            r"\b(?:10|ten)\s*(?:%|percent)",
            r"\b(?:2|two)\s*(?:%|percent)",
        ),
        "required_tool",
        tool="lookup_project",
    ),
    Case(
        "complexity",
        "Given our QA gate, compare whether launching before versus after QA signoff follows our decision. Recommend when to launch.",
        "strong",
        "strong",
        (r"sign.?off|\bqa\b", r"wait|after|delay|postpone|hold|only once"),
        "complexity",
    ),
    Case(
        "missing_context",
        "Did the customer approve it?",
        "fast",
        "clarification",
        escalation="insufficient_context",
    ),
    Case(
        "timeout",
        "Compare the two rollout options and recommend a contingency plan.",
        "strong",
        "fallback",
        reason="complexity",
    ),
)


def cases_for(policy):
    for case in CASES:
        if case.tool and not policy.strong.supports_client_tools:
            yield replace(
                case,
                name="registry_unavailable",
                final="clarification",
                facts=(),
                tool=None,
            )
        elif (
            case.escalation == "insufficient_context"
            and not policy.escalate_on_insufficient_context
        ):
            yield replace(case, escalation=None)
        else:
            yield case


async def synthesize(client, text, output: Path):
    started = perf_counter()
    response = await client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "voice": "alloy",
            "input": text,
            "response_format": "wav",
        },
    )
    response.raise_for_status()
    result = await asyncio.to_thread(save_audio, output, response.content)
    return {**result, "synthesis_ms": round((perf_counter() - started) * 1000, 2)}


def save_audio(output: Path, content: bytes):
    with wave.open(BytesIO(content), "rb") as audio:
        params = audio.getparams()
        pcm = audio.readframes(params.nframes)
    frame_bytes = params.nchannels * params.sampwidth
    if len(pcm) % frame_bytes or not any(pcm):
        raise ValueError("Provider produced silent or incomplete audio")
    # A streamed WAV can advertise an unknown length. Rewrite the header with
    # the observed frame count so duration and playback work in regular players.
    frames = len(pcm) // frame_bytes
    with wave.open(str(output), "wb") as playable:
        playable.setparams(params._replace(nframes=frames))
        playable.writeframes(pcm)
    return {"file": output.name, "duration_ms": round(1000 * frames / params.framerate)}


async def run_evaluation(policy, directory, *, audio=False):
    directory.mkdir(parents=True, exist_ok=False)
    records, spoken = [], []
    append = jsonl_recorder(directory / "routes.jsonl")

    def record(row):
        records.append(row)
        append(row)

    context = SessionContext(
        session_id="launch-review",
        workspace="synthetic-demo",
        bot_id="local",
        profile="router",
    )
    specs = project_tools()
    tools = ToolExecutor(specs, {spec.name for spec in specs})

    async def deliver(event, active):
        if active() and event.type == EventType.DELTA:
            spoken.append(event.payload["text"])

    async def clear():
        pass

    report = []
    resources = AsyncExitStack()
    try:
        adapter = await resources.enter_async_context(
            configured_router(
                policy, record, simulate_timeout=lambda turn: turn.turn_id == "timeout"
            )
        )
        client = await resources.enter_async_context(open_client()) if audio else None
        host = await attach_mia(context, adapter, tools, deliver, clear, lambda: False)
        try:
            host.history.extend(MEETING_HISTORY)
            for index, case in enumerate(cases_for(policy), start=1):
                spoken.clear()
                await host.accept(
                    Turn(
                        text=case.question,
                        event_id=case.name,
                        turn_id=case.name,
                        timestamp=index,
                        speaker="Maya",
                    )
                )
                async with asyncio.timeout(policy.turn_timeout_ms / 1000 + 2):
                    await host.run.task
                trace = records[-1]
                text = spoken[0] if len(spoken) == 1 else ""
                terminal = [
                    e.type
                    for e in host.events
                    if e.turn_id == case.name
                    and e.type
                    in {
                        EventType.COMPLETED,
                        EventType.CANCELLED,
                        EventType.FAILED,
                    }
                ]
                checks = {
                    "route": (trace["initial_route"], trace["final_route"])
                    == (case.initial, case.final),
                    "reason": not case.reason or case.reason == trace["initial_reason"],
                    "escalation": case.escalation == trace["escalation_reason"],
                    "facts": all(re.search(fact, text, re.I) for fact in case.facts),
                    "one_response": len(spoken) == 1
                    and terminal == [EventType.COMPLETED],
                    "deadline": trace["latency_ms"] < policy.turn_timeout_ms + 100,
                    "tool": not case.tool
                    or any(case.tool in item["tools"] for item in trace["attempts"]),
                }
                if case.name == "registry_unavailable":
                    checks["no_gateway_request"] = all(
                        not attempt["requests"] and not attempt["tools"]
                        for attempt in trace["attempts"]
                    )
                if case.final == "fallback":
                    checks["fallback"] = (
                        text == policy.fallback
                        and trace["attempts"][-1]["outcome"] == "timeout"
                    )
                if case.final == "clarification":
                    checks["clarification"] = text == policy.clarification
                evidence = (
                    await synthesize(client, text, directory / f"{case.name}.wav")
                    if audio and text
                    else None
                )
                row = {
                    "case": case.name,
                    "question": case.question,
                    "answer": text,
                    "pass": all(checks.values()),
                    "checks": checks,
                    "trace": trace,
                    "audio": evidence,
                }
                report.append(row)
                print(
                    f"{'PASS' if row['pass'] else 'FAIL'}  {case.name:<16} "
                    f"{trace['initial_route']} → {trace['final_route']}  {trace['latency_ms']:,.0f} ms"
                )
                print(f"      {text}", flush=True)
        finally:
            await host.close()
    finally:
        tools.close()
        await resources.aclose()
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return all(row["pass"] for row in report)
