"""Opt-in verification of the open media bridge with synthetic PCM input."""

import os
import secrets
import struct
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from mia_router.config import load_policy
from mia_router.wiring import make_router, open_client, public_bridge


def test_synthetic_pcm_transcribes_routes_and_returns_speech(monkeypatch, tmp_path):
    env_file = os.getenv("MIA_ROUTER_LIVE_TEST_ENV")
    sample = os.getenv("MIA_ROUTER_LIVE_PCM")
    if not (env_file and sample):
        pytest.skip("Set MIA_ROUTER_LIVE_TEST_ENV and MIA_ROUTER_LIVE_PCM")
    keys = dotenv_values(env_file)
    for name in ("DEEPGRAM_API_KEY", "OPENAI_API_KEY"):
        assert keys.get(name), f"Missing {name}"
        monkeypatch.setenv(name, keys[name])
    key = secrets.token_hex(32)
    monkeypatch.setenv("ADAPTER_API_KEY", key)
    auth = {"Authorization": f"Bearer {key}"}

    traces = []
    client = open_client()
    adapter = make_router(client, load_policy(), traces.append)
    app = public_bridge(adapter, public_url="", ledger=tmp_path / "audio.sqlite")
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with client, original(app):
            yield

    app.router.lifespan_context = lifespan
    with TestClient(app) as bridge:
        response = bridge.post(
            "/v1/sessions", headers=auth, json={"bot_id": "test-audio"}
        )
        assert response.is_success, response.text
        sid, token = (response.json()[name] for name in ("session_id", "session_token"))
        route = f"/v1/sessions/{sid}"
        with (
            bridge.websocket_connect(f"/bridge/{token}") as control,
            bridge.websocket_connect(f"/bridge/audio/{token}") as audio,
            wave.open(sample, "rb") as spoken,
        ):
            assert (
                spoken.getframerate(),
                spoken.getnchannels(),
                spoken.getsampwidth(),
            ) == (48000, 1, 2)
            for channel in (control, audio):
                channel.send_json({"type": "ready", "bot_id": "test-audio"})
                channel.receive_json()
            header = (
                b"\x01" + struct.pack("<H", 3) + b"uid" + struct.pack("<H", 4) + b"Maya"
            )
            while chunk := spoken.readframes(4800):
                audio.send_bytes(header + chunk)
                time.sleep(len(chunk) / 96000)
            end = time.monotonic() + 25
            while time.monotonic() < end:
                status = bridge.get(route, headers=auth).json()
                if status["input_error"] or status["delivery"] == "failed":
                    pytest.fail(f"Media bridge failed: {status}")
                if (
                    status["delivery"] == "submitted_unconfirmed"
                    and status["audio_frames"]
                ):
                    break
                time.sleep(0.1)
            else:
                pytest.fail(f"No spoken output: {status}")
            events = bridge.get(f"{route}/events", headers=auth).json()
            messages = [
                event["payload"]["text"]
                for event in events
                if event["type"] == "assistant.message.completed"
            ]
            assert len(messages) == 1
            assert "friday" in messages[0].lower()
            assert status["metrics"]["finalized_participant_turns"] == 1
            assert status["metrics"]["turn.completed"] == 1
            assert traces[0]["final_route"] == "fast"
            assert bridge.post(f"{route}/stop", headers=auth).is_success

    evidence = os.getenv("MIA_ROUTER_STT_EVIDENCE")
    if evidence:
        import json

        Path(evidence).write_text(
            json.dumps(
                {
                    "answer": messages[0],
                    "audio_frames": status["audio_frames"],
                    "submitted_audio_seconds": status["submitted_audio_seconds"],
                    "finalized_input_turns": status["metrics"][
                        "finalized_participant_turns"
                    ],
                    "trace": traces[0],
                },
                indent=2,
            )
            + "\n"
        )
