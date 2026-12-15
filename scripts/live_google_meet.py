"""Opt-in Google Meet acceptance test with an independent in-room listener."""

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import secrets
import wave
from collections import Counter
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from urllib.parse import urlsplit

import httpx
import uvicorn
from dotenv import dotenv_values
from fastapi import WebSocket
from meetstream import DEFAULT_BASE_URL, AsyncMeetStream, NotFoundError, NotReadyError
from meetstream.resources.bots import AsyncBots
from meetstream_agent_adapter.meetstream.lifecycle import departure_status
from meetstream_agent_adapter.meetstream.output import DeepgramSpeech, Speech, pcm_48k
from meetstream_agent_adapter.meetstream.protocol import (
    acknowledgement,
    decode_audio,
    legacy_audio,
    meeting_ended,
)

from mia_router.config import load_policy
from mia_router.evaluation import LAUNCH_TIME_FACTS
from mia_router.provider import PROVIDERS
from mia_router.wiring import configured_router, jsonl_recorder, public_bridge

SPEECH_PROVIDERS = {
    "openai": ("OPENAI_API_KEY", Speech),
    "deepgram": ("DEEPGRAM_API_KEY", DeepgramSpeech),
}

ROUTER_NAME = "Adapter SDK Test"
WARMUP_PROMPT = "This is a microphone check for the meeting test."

REGISTRY_SCENARIOS = (
    (
        "fast",
        "Hey, Mia. The Orion launch is scheduled for Friday at ten A M UTC. When is the Orion launch?",
    ),
    (
        "strong",
        "Hey Mia, for the project we just discussed, check the rollout registry and tell me the canary size and rollback threshold.",
    ),
    ("fallback", "Hey Mia, compare the rollout options for the timeout verification."),
)
CONTEXT_SCENARIOS = (
    (
        "fast",
        "Hey Mia. The Orion launch is scheduled for Friday at ten A M UTC, after QA approval. When is the Orion launch?",
    ),
    (
        "strong",
        "Hey Mia, recommend a sequence for the launch we just discussed. Include the scheduled time and what must happen first.",
    ),
    REGISTRY_SCENARIOS[-1],
)


# Only the synthetic harness uses this fallback when speech recognition clips the wake phrase.
PROBE_PROMPT_PATTERN = re.compile(
    r"^.*?(?=\b(?:the Orion launch is scheduled|Orion launch is scheduled|"
    r"for the project we just discussed|recommend a sequence|compare the rollout options)\b)",
    re.IGNORECASE,
)


def scenarios_for(policy):
    # The Hermes gateway cannot call the router's shared registry tool.
    return (
        REGISTRY_SCENARIOS if policy.strong.supports_client_tools else CONTEXT_SCENARIOS
    )


class VerificationError(RuntimeError):
    """A failed acceptance check with a message safe to print."""


class LiveOnlyBots(AsyncBots):
    async def create(self, params, **kwargs):
        # Apply the same recording settings to all three bots.
        return await super().create(
            {**params, "audio_required": False, "video_required": False}, **kwargs
        )


def live_platform():
    # The acceptance harness uses the SDK production origin regardless of shell overrides.
    platform = AsyncMeetStream(base_url=DEFAULT_BASE_URL, timeout=15, max_retries=0)
    platform.bots = LiveOnlyBots(platform.http)
    return platform


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def configuration(path):
    require(path.is_file(), "Create .env from .env.example first.")
    env = dotenv_values(path, interpolate=False)

    def credential(name, alternate=None):
        value = env.get(name) or (env.get(alternate) if alternate else None)
        require(
            value,
            f"Set {name}" + (f" or {alternate}" if alternate else "") + " in .env.",
        )
        return value

    for route in ("FAST", "STRONG"):
        for field in ("PROVIDER", "MODEL"):
            name = f"MIA_{route}_{field}"
            require(env.get(name), f"Set {name} in .env.")
    origin = (env.get("PUBLIC_BASE_URL") or "").rstrip("/")
    parsed = urlsplit(origin)
    require(
        parsed.scheme == "https"
        and parsed.hostname
        and not parsed.username
        and not parsed.password
        and not parsed.path
        and not parsed.query
        and not parsed.fragment,
        "Set PUBLIC_BASE_URL to the HTTPS tunnel origin.",
    )
    room = env.get("MIA_MEET_TEST_URL") or ""
    require(
        re.fullmatch(r"https://meet\.google\.com/[a-z]{3}-[a-z]{4}-[a-z]{3}", room),
        "Set MIA_MEET_TEST_URL to a dedicated Google Meet room URL.",
    )
    port = int(env.get("MIA_MEET_TEST_PORT") or "8098")
    require(1 <= port <= 65535, "MIA_MEET_TEST_PORT must be a valid TCP port.")
    policy = load_policy(
        model_env={key: value for key, value in env.items() if value is not None}
    )
    fast_timeout = int(
        env.get("MIA_MEET_TEST_FAST_TIMEOUT_MS") or policy.fast_timeout_ms
    )
    strong_timeout = int(
        env.get("MIA_MEET_TEST_STRONG_TIMEOUT_MS") or policy.strong_timeout_ms
    )
    turn_timeout = max(
        policy.turn_timeout_ms, fast_timeout + 1500, strong_timeout + 1500
    )
    policy = type(policy).model_validate(
        {
            **policy.model_dump(),
            "fast_timeout_ms": fast_timeout,
            "strong_timeout_ms": strong_timeout,
            "turn_timeout_ms": turn_timeout,
        }
    )

    speech_provider = env.get("MIA_MEET_TEST_SPEECH_PROVIDER") or (
        "openai" if env.get("OPENAI_API_KEY") else "deepgram"
    )
    require(
        speech_provider in SPEECH_PROVIDERS,
        "MIA_MEET_TEST_SPEECH_PROVIDER must be openai or deepgram.",
    )
    speech_key, _ = SPEECH_PROVIDERS[speech_provider]
    credentials = {
        name: credential(name)
        for name in ("MEETSTREAM_API_KEY", "DEEPGRAM_API_KEY", speech_key)
    }
    for model in (policy.fast, policy.strong):
        _, default_key = PROVIDERS[model.provider]
        name = model.api_key_env or default_key
        alternate = (
            "GOOGLE_API_KEY"
            if name == "GEMINI_API_KEY" and not model.api_key_env
            else None
        )
        credentials[name] = credential(name, alternate)
    return origin, room, port, policy, speech_provider, credentials


async def wait_for(predicate, seconds, label):
    try:
        async with asyncio.timeout(seconds):
            while not predicate():  # noqa: ASYNC110 - Adapter readiness has no event.
                await asyncio.sleep(0.15)
    except TimeoutError:
        raise VerificationError(f"Timed out waiting for {label}.") from None


async def confirm_audio_path(probe, confirmed, label, *, seconds_per_attempt=10):
    """Verify a live audio path before sending a scored prompt."""
    for attempt in range(1, 4):
        await probe()
        try:
            await wait_for(confirmed, seconds_per_attempt, label)
        except VerificationError:
            if attempt == 3:
                raise
        else:
            return attempt


class AudioAcknowledgements:
    """Count only documented playback statuses and preserve every WS frame."""

    def __init__(self, app, *, counts):
        self.app = app
        self.counts = counts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return

        async def observe():
            frame = await receive()
            if frame.get("text"):
                with suppress(ValueError):
                    data = json.loads(frame["text"])
                    if isinstance(data, dict) and data.get("command") == "sendaudio":
                        status = data.get("status")
                        if isinstance(status, str) and status in {
                            "sent",
                            "failed",
                            "cleared",
                        }:
                            role = (
                                "speaker"
                                if "/probe-control/" in scope["path"]
                                else "router"
                            )
                            self.counts[f"{role}:{status}"] += 1
            return frame

        await self.app(scope, observe, send)


async def play_probe_audio(send, chunks):
    await send({"command": "resume_audio", "resume_id": secrets.token_hex(12)})
    deadline = monotonic()
    for pcm in chunks:
        await send(
            {
                "command": "sendaudio",
                "audiochunk": base64.b64encode(pcm_48k(pcm)).decode(),
                "sample_rate": 48000,
                "encoding": "pcm16",
                "channels": 1,
                "endianness": "little",
            }
        )
        deadline += len(pcm) / 48000
        await asyncio.sleep(max(0, deadline - monotonic()))


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")))


def fallback_count(transcript, expected):
    text = normalize(transcript).replace("could not", "couldn't")
    return len(
        re.findall(r"(?<!\w)" + re.escape(normalize(expected)) + r"(?!\w)", text)
    )


class RouterAudio:
    """Collect one committed answer from the independent listener, including silence."""

    max_bytes = 90 * 48000 * 2

    def __init__(self):
        self.active = False
        self.pcm = bytearray()
        self.frames = 0
        self.has_signal = False
        self.too_long = False

    def start(self):
        self.pcm.clear()
        self.frames = 0
        self.has_signal = False
        self.too_long = False
        self.active = True

    def receive(self, name, pcm):
        if self.active and name == ROUTER_NAME:
            if len(self.pcm) + len(pcm) > self.max_bytes:
                self.too_long = True
                self.active = False
                return
            self.has_signal = self.has_signal or any(pcm)
            self.pcm.extend(pcm)
            self.frames += 1

    def finish(self):
        self.active = False
        require(not self.too_long, "The listener exceeded the per-turn audio limit.")
        require(
            self.has_signal, "No nonzero router-attributed PCM arrived at the listener."
        )
        return bytes(self.pcm)


def verify_transcript(item, *, registry_case, fallback):
    case = item["case"]
    transcript = item["received_transcript"]
    heard_text = transcript.lower()
    if case == "fallback":
        item["complete_fallback_count"] = fallback_count(transcript, fallback)
        require(
            item["complete_fallback_count"] == 1
            and all(
                fallback_count(transcript, sentence) == 1
                for sentence in re.split(r"[.!?]+", fallback)
                if sentence.strip()
            ),
            "Expected the full fallback exactly once in received audio.",
        )
        return
    if case == "strong" and registry_case:
        require(
            re.search(r"\b(?:10|ten)(?:\s*%|\s+percent)", heard_text)
            and re.search(r"\b(?:2|two)(?:\s*%|\s+percent)", heard_text)
            and re.search(r"above|exceed|over|greater than", heard_text),
            "Listener did not hear the expected rollout limits.",
        )
        return
    words = normalize(heard_text)
    require(
        all(re.search(fact, heard_text) for fact in LAUNCH_TIME_FACTS),
        "Listener did not hear the correct Friday 10 a.m. UTC answer.",
    )
    if case == "strong":
        require(
            re.search(r"\b(?:q\s*a|quality assurance)\b", words)
            and re.search(r"approv|sign.?off", heard_text),
            "Listener did not hear the QA prerequisite.",
        )


def transcribe(whisper, path):
    segments, _ = whisper.transcribe(str(path), language="en", word_timestamps=True)
    segments = list(segments)
    return (
        " ".join(segment.text.strip() for segment in segments),
        [
            {"word": word.word.strip(), "start": word.start, "end": word.end}
            for segment in segments
            for word in segment.words or ()
        ],
    )


def wav(path, data):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        out.writeframes(data)


async def run(
    origin, room, port, policy, folder, whisper, speech_provider, speech_factory
):
    scenarios = scenarios_for(policy)
    registry_case = scenarios is REGISTRY_SCENARIOS
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "passed": False,
        "platform": "Google Meet",
        "input": "Scripted audio from a Meet participant",
        "capture": "Router-attributed audio received by an independent Meet participant",
        "cases": [],
        "cleanup": {},
    }
    report["model_config"] = {
        route: {"provider": model.provider, "model": model.name}
        for route, model in (("fast", policy.fast), ("strong", policy.strong))
    }
    report["timeouts_ms"] = {
        "fast": policy.fast_timeout_ms,
        "strong": policy.strong_timeout_ms,
        "turn": policy.turn_timeout_ms,
    }
    report["speech_provider"] = speech_provider
    report["strong_case"] = "registry" if registry_case else "shared_context"
    report["config_source"] = ".env and bundled default policy"
    stage = "boot"
    primary = speaker = listener = sid = record = None
    routes, talkers = [], Counter()
    capture = RouterAudio()
    persist_trace = jsonl_recorder(folder / "routes.jsonl")
    os.environ["ADAPTER_API_KEY"] = secrets.token_urlsafe(32)
    auth = {"Authorization": "Bearer " + os.environ["ADAPTER_API_KEY"]}
    nonce = secrets.token_urlsafe(32)
    bound, heard = asyncio.Event(), asyncio.Event()
    speaker_control = None
    router_pcm_at = 0.0

    def persist():
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def observe(trace):
        capture.start()
        routes.append(trace)
        persist_trace(trace)

    async with (
        configured_router(
            policy,
            observe,
            simulate_timeout=lambda turn: bool(
                re.search(r"\btime[ -]?out verification\b", turn.text, re.I)
            ),
        ) as router,
        live_platform() as platform,
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=30,
            headers=auth,
            trust_env=False,
        ) as owner,
    ):
        app = public_bridge(
            router,
            public_url=origin,
            ledger=folder / "bridge.sqlite",
            api_client=platform,
            speech_provider=speech_provider,
            speech_factory=speech_factory,
        )

        audio_acknowledgements = Counter()
        app.add_middleware(AudioAcknowledgements, counts=audio_acknowledgements)

        @app.get("/probe-health/{token}")
        async def health(token: str):
            return {"ready": secrets.compare_digest(nonce, token)}

        async def speaker_socket(ws, token, path_bot=None, *, audio=False):
            nonlocal router_pcm_at, speaker_control
            if not secrets.compare_digest(nonce, token):
                await ws.close(code=1008)
                return
            await ws.accept()
            try:
                async with asyncio.timeout(15):
                    initial = await ws.receive_json()
                    await bound.wait()
                expected = listener if audio else speaker
                if (initial.get("type"), initial.get("bot_id")) != (
                    "ready",
                    expected,
                ) or path_bot not in {None, expected}:
                    await ws.close(code=1008)
                    return
                await ws.send_json(acknowledgement(expected, audio=audio))
                if audio:
                    heard.set()
                else:
                    speaker_control = ws
                while True:
                    frame = await ws.receive()
                    if frame["type"] == "websocket.disconnect":
                        break
                    if not audio:
                        continue
                    payload = frame.get("bytes")
                    if payload is None and frame.get("text"):
                        payload = legacy_audio(json.loads(frame["text"]))
                    decoded = decode_audio(payload) if payload else None
                    if decoded and decoded[2]:
                        _, name, pcm = decoded
                        talkers[name or "(unknown)"] += 1
                        capture.receive(name, pcm)
                        if name == ROUTER_NAME and any(pcm):
                            router_pcm_at = monotonic()
            finally:
                if not audio and speaker_control is ws:
                    speaker_control = None

        @app.websocket("/probe-control/{token}")
        @app.websocket("/{path_bot}/probe-control/{token}")
        async def control(ws: WebSocket, token: str, path_bot: str | None = None):
            await speaker_socket(ws, token, path_bot)

        @app.websocket("/probe-audio/{token}")
        @app.websocket("/{path_bot}/probe-audio/{token}")
        async def audio(ws: WebSocket, token: str, path_bot: str | None = None):
            await speaker_socket(ws, token, path_bot, audio=True)

        uv = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                access_log=False,
                log_level="critical",
                proxy_headers=False,
                ws_max_size=512 * 1024,
                timeout_graceful_shutdown=8,
            )
        )
        server = asyncio.create_task(uv.serve())
        speech = speech_factory()

        async def speak(text):
            socket = speaker_control
            require(socket, "Speaker control disconnected.")

            async def send(frame):
                await socket.send_json({**frame, "bot_id": speaker})

            await play_probe_audio(send, texts[text])

        async def stop(role, bot):
            try:
                if role == "router":
                    response = await owner.post(f"/v1/sessions/{sid}/stop")
                    if not response.is_success:
                        with suppress(NotReadyError):
                            await platform.bots.remove(bot)
                else:
                    with suppress(NotReadyError):
                        await platform.bots.remove(bot)
                for _ in range(12):
                    status = await departure_status(platform, bot)
                    if meeting_ended(status):
                        return status.get("status")
                    await asyncio.sleep(2)
                return "unconfirmed"
            except NotFoundError:
                return "absent"
            except Exception as exc:
                return type(exc).__name__

        try:
            await wait_for(lambda: uv.started or server.done(), 10, "bridge boot")
            if not uv.started:
                raise RuntimeError("Bridge did not start")
            stage = "Tunnel validation"
            async with httpx.AsyncClient(timeout=12, trust_env=False) as client:
                health_response = await client.get(f"{origin}/probe-health/{nonce}")
                require(
                    health_response.is_success
                    and health_response.json().get("ready") is True,
                    "HTTPS tunnel does not reach this test server.",
                )
            stage = "Prepare synthetic voice prompts"
            texts = {}
            for text in (WARMUP_PROMPT, *(prompt for _, prompt in scenarios)):
                texts[text] = [pcm async for pcm in speech.pcm(text)]
            executor = app.state.executor
            spec = executor.specs["lookup_project"]
            tool_calls = []

            async def observe_lookup(arguments, context, operation_id):
                result = await spec.handler(arguments, context, operation_id)
                tool_calls.append({"project": arguments["project"], "result": result})
                return result

            executor.specs["lookup_project"] = replace(spec, handler=observe_lookup)
            report["synthetic_lookups"] = tool_calls
            stage = "Create router bot"
            session = await owner.post("/v1/sessions", json={"meeting_link": room})
            if not session.is_success:
                raise VerificationError(
                    f"Router create session HTTP {session.status_code}"
                )
            primary, sid = (session.json()[key] for key in ("bot_id", "session_id"))
            report.update(router_bot=primary, router_session=sid)
            persist()
            stage = "Create speaker and independent listener"
            ws = origin.replace("https:", "wss:", 1)
            response = await platform.bots.create(
                {
                    "meeting_link": room,
                    "bot_name": "Router QA Speaker and Listener",
                    "video_required": False,
                    "socket_connection_url": {
                        "websocket_url": f"{ws}/probe-control/{nonce}"
                    },
                    "automatic_leave": {
                        "waiting_room_timeout": 180,
                        "everyone_left_timeout": 60,
                    },
                },
                idempotency_key=secrets.token_hex(16),
            )
            speaker = response["bot_id"]
            listener_response = await platform.bots.create(
                {
                    "meeting_link": room,
                    "bot_name": "Router QA Independent Listener",
                    "live_audio_required": {
                        "websocket_url": f"{ws}/probe-audio/{nonce}"
                    },
                    "automatic_leave": {
                        "waiting_room_timeout": 180,
                        "everyone_left_timeout": 60,
                    },
                },
                idempotency_key=secrets.token_hex(16),
            )
            listener = listener_response["bot_id"]
            report["listener_bot"] = listener
            bound.set()
            report["speaker_bot"] = speaker
            persist()
            print(
                "ADMIT: Adapter SDK Test, Router QA Speaker and Listener, Router QA Independent Listener",
                flush=True,
            )
            stage = "Google Meet admission"
            last = None
            for _ in range(85):
                snapshots = await asyncio.gather(
                    platform.bots.status(primary),
                    platform.bots.status(speaker),
                    platform.bots.status(listener),
                )
                statuses = [state.get("status") for state in snapshots]
                if statuses != last:
                    print("MEET STATES:", statuses, flush=True)
                    last = statuses
                    report["latest_statuses"] = statuses
                    persist()
                require(
                    not any(meeting_ended(state) for state in snapshots),
                    "A test bot exited before all participants joined.",
                )
                if (
                    heard.is_set()
                    and speaker_control
                    and all(s in {"InMeeting", "Recording"} for s in statuses)
                ):
                    break
                await asyncio.sleep(2)
            else:
                raise TimeoutError("All three test bots were not admitted")
            record = app.state.records[sid]
            await wait_for(
                lambda: record.output.socket and record.audio_socket,
                20,
                "router sockets",
            )
            print("LIVE: all three test participants connected", flush=True)
            stage = "Verify test speaker audio ingress"
            turns_before = record.host.metrics.get("finalized_participant_turns", 0)
            report["microphone_check_attempts"] = await confirm_audio_path(
                lambda: speak(WARMUP_PROMPT),
                lambda: (
                    record.host.metrics.get("finalized_participant_turns", 0)
                    > turns_before
                ),
                "the test speaker's microphone check to be transcribed",
            )
            require(not routes, "Microphone check unexpectedly started a router turn.")
            report["audio_ingress_present_before_first_turn"] = True
            persist()

            stage = "Verify router audio playback"
            started = monotonic()
            report["playback_check_attempts"] = await confirm_audio_path(
                lambda: play_probe_audio(record.output.send, texts[WARMUP_PROMPT]),
                lambda: router_pcm_at >= started,
                "the listener to receive the router playback check",
            )
            persist()

            record.policy.patterns.append(PROBE_PROMPT_PATTERN)
            for index, (case, text) in enumerate(scenarios, start=1):
                stage = "In-room turn " + case
                print("TURN:", case, flush=True)
                frames_before = record.output.audio_frames
                await speak(text)
                await wait_for(lambda index=index: len(routes) >= index, 45, stage)
                await wait_for(
                    lambda frames_before=frames_before: (
                        record.output.delivery == "failed"
                        or (
                            record.output.audio_frames > frames_before
                            and not record.output.delivery_pending()
                        )
                    ),
                    45,
                    stage + " speech submission",
                )
                require(
                    record.output.delivery != "failed",
                    f"Bridge speech failed: {record.output.error_details}",
                )
                await wait_for(
                    lambda: capture.has_signal or capture.too_long,
                    15,
                    stage + " listener audio",
                )
                await asyncio.sleep(12 if case == "fallback" else 3)
                trace = routes[index - 1]
                relevant = [
                    e for e in record.host.events if e.turn_id == trace["turn_id"]
                ]
                spoken_answer = next(
                    (
                        e.payload["text"]
                        for e in relevant
                        if e.type.value == "assistant.message.completed"
                    ),
                    "",
                )
                pcm = capture.finish()
                path = folder / f"{case}-heard-in-meet.wav"
                wav(path, pcm)
                result = {
                    "case": case,
                    "route": trace["final_route"],
                    "trace": trace,
                    "sent_answer": spoken_answer,
                    "received_wav": path.name,
                    "received_audio_seconds": len(pcm) / 96000,
                    "speaker_labels": {ROUTER_NAME: capture.frames},
                    "event_counts": dict(Counter(e.type.value for e in relevant)),
                }
                report["cases"].append(result)
                persist()
                require(len(routes) == index, "Unexpected additional router turn.")
                require(
                    result["route"] == case,
                    f"Expected {case} route, got {result['route']}.",
                )
                attempt = trace["attempts"][-1]
                model = policy.fast if case == "fast" else policy.strong
                require(
                    (attempt["provider"], attempt["model"])
                    == (model.provider, model.name),
                    "Router did not use the configured model.",
                )
                for event in (
                    "assistant.text.delta",
                    "assistant.message.completed",
                    "turn.completed",
                ):
                    require(
                        result["event_counts"].get(event) == 1,
                        f"Expected one {event} event.",
                    )
                if case == "strong" and registry_case:
                    require(
                        result["event_counts"].get("tool.completed") == 1
                        and [call["project"] for call in tool_calls] == ["Orion"],
                        "Strong turn did not look up Orion from shared context.",
                    )
                if case == "fallback":
                    require(
                        spoken_answer == policy.fallback
                        and attempt["outcome"] == "timeout"
                        and attempt["requests"] == 0,
                        "Expected a simulated timeout and the configured fallback.",
                    )
                else:
                    require(
                        attempt["outcome"] == "answer" and attempt["requests"] > 0,
                        "Expected a live model answer.",
                    )

            for item in report["cases"]:
                case = item["case"]
                stage = "Transcribe received audio " + case
                transcript, timestamps = await asyncio.to_thread(
                    transcribe, whisper, folder / item["received_wav"]
                )
                item["received_transcript"] = transcript
                item["received_word_timestamps"] = timestamps
                persist()
                verify_transcript(
                    item, registry_case=registry_case, fallback=policy.fallback
                )
            require(
                len(routes) == len(scenarios),
                "A duplicate turn appeared after playback.",
            )
            report["received_speaker_labels"] = dict(talkers)
            report["passed"] = True
            stage = "verified"
        except Exception as exc:
            report["error"] = {"stage": stage, "type": type(exc).__name__}
            if isinstance(exc, VerificationError):
                report["error"]["message"] = str(exc)
            report["received_speaker_labels"] = dict(talkers)
            if record is not None:
                report["input_diagnostics"] = {
                    "input_audio_frames": record.host.metrics.get(
                        "input_audio_frames", 0
                    ),
                    "participant_speech_onsets": record.host.metrics.get(
                        "participant_speech_onsets", 0
                    ),
                    "finalized_participant_turns": record.host.metrics.get(
                        "finalized_participant_turns", 0
                    ),
                    "input_error": record.input_error,
                    "speech_interruptions": record.host.metrics.get(
                        "speech_interruptions", 0
                    ),
                    "submitted_audio_frames": record.output.audio_frames,
                }
        finally:
            report["stage"] = stage
            report["audio_acknowledgements"] = dict(audio_acknowledgements)
            persist()
            bots = [
                (role, bid)
                for role, bid in (
                    ("speaker", speaker),
                    ("listener", listener),
                    ("router", primary),
                )
                if bid
            ]
            for (role, _), ended in zip(
                bots,
                await asyncio.gather(*(stop(role, bid) for role, bid in bots)),
                strict=True,
            ):
                report["cleanup"][role] = ended
            uv.should_exit = True
            with suppress(Exception):
                await server
            await speech.close()
            if report["passed"] and any(
                state != "absent" and not meeting_ended({"status": state})
                for state in report["cleanup"].values()
            ):
                report["passed"] = False
                report["error"] = {
                    "stage": "cleanup",
                    "message": "Bot departure unconfirmed.",
                }
            persist()
        print(
            json.dumps(
                {
                    "passed": report["passed"],
                    "stage": stage,
                    "error": report.get("error"),
                    "cleanup": report["cleanup"],
                }
            ),
            flush=True,
        )
        return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        origin, room, port, policy, speech_provider, credentials = configuration(
            Path(".env")
        )
    except VerificationError as exc:
        parser.exit(2, f"{exc}\n")
    except ValueError:
        parser.exit(
            2,
            "Invalid test settings in .env. Check the port, URL and model overrides.\n",
        )
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        parser.exit(
            2, "Install the live-meet extra with pip install -e '.[live-meet]'.\n"
        )

    # Load weights before creating bots. Inference runs locally and never uploads the WAVs.
    print("Loading local Whisper model", flush=True)
    try:
        whisper = WhisperModel("base", device="cpu", compute_type="int8")
    except Exception as exc:
        parser.exit(
            2, f"Could not load local Whisper weights ({type(exc).__name__}).\n"
        )
    os.environ.update(credentials)
    root = Path("runs")
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="google-meet-", dir=root))
    print(f"Local evidence: {folder}", flush=True)
    speech_key, speech_class = SPEECH_PROVIDERS[speech_provider]
    passed = asyncio.run(
        run(
            origin,
            room,
            port,
            policy,
            folder,
            whisper,
            speech_provider,
            lambda: speech_class(credentials[speech_key]),
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
