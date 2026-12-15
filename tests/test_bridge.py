import base64
import json
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from test_router import ScriptedAgent

from mia_router.config import load_policy
from mia_router.router import Answer, RouterAdapter
from mia_router.wiring import make_router, public_bridge


class SpeechFixture:
    async def pcm(self, text):
        yield b"\xe8\x03" * 1200

    async def close(self):
        pass


def verify_bridge(app, key, policy, *, delivery_timeout=30):
    auth = {"Authorization": f"Bearer {key}"}
    prompts = [
        (
            "routine",
            "Hamia, Orion launches Friday at 10 AM UTC and QA signoff is required. When is the launch?",
        ),
        (
            "strong",
            "For the project we just discussed, check the rollout registry and tell me the canary size and rollback threshold.",
        ),
        ("timeout", "Compare the two rollout options."),
    ]
    report = []
    with TestClient(app) as client:
        assert (
            client.post("/v1/sessions", json={"bot_id": "synthetic-bot"}).status_code
            == 401
        )
        response = client.post(
            "/v1/sessions", headers=auth, json={"bot_id": "synthetic-bot"}
        )
        assert response.is_success, response.text
        sid, token = (response.json()[k] for k in ("session_id", "session_token"))
        route = f"/v1/sessions/{sid}"
        with client.websocket_connect(f"/bridge/{token}") as control:
            control.send_json({"type": "ready", "bot_id": "synthetic-bot"})
            control.receive_json()
            prior_frames = 0
            for index, (turn_id, question) in enumerate(prompts, 1):
                turn = {
                    "event_id": turn_id,
                    "turn_id": turn_id,
                    "text": question,
                    "timestamp": index,
                }
                assert client.post(f"{route}/turns", headers=auth, json=turn).is_success
                deadline = time.monotonic() + delivery_timeout
                while time.monotonic() < deadline:
                    state = client.get(route, headers=auth).json()
                    if index == 1 and app.state.records[sid].policy.background:
                        pytest.fail("The spoken wake phrase was treated as background")
                    if state["delivery"] == "failed" or state["metrics"].get(
                        "turn.failed"
                    ):
                        pytest.fail(f"Speech failed: {state}")
                    if (
                        state["chat_messages"] == index
                        and state["delivery"] == "submitted_unconfirmed"
                        and state["audio_frames"] > prior_frames
                    ):
                        break
                    time.sleep(0.03)
                else:
                    pytest.fail(f"Bridge did not finish sending audio: {state}")
                frames = state["audio_frames"] - prior_frames
                assert frames > 0
                prior_frames = state["audio_frames"]
                commands = []
                while sum(cmd["command"] == "sendaudio" for cmd in commands) < frames:
                    commands.append(control.receive_json())
                scripts = [
                    cmd["message"] for cmd in commands if cmd["command"] == "sendmsg"
                ]
                assert len(scripts) == 1
                assert sum(cmd["command"] == "resume_audio" for cmd in commands) == 1
                payloads = [
                    base64.b64decode(cmd["audiochunk"], validate=True)
                    for cmd in commands
                    if cmd["command"] == "sendaudio"
                ]
                assert all(len(payload) % 2 == 0 for payload in payloads)
                assert any(any(payload) for payload in payloads)
                report.append(
                    {
                        "case": turn_id,
                        "answer": scripts[0],
                        "pcm_frames": frames,
                        "pcm_bytes": sum(map(len, payloads)),
                        "speech_starts": 1,
                    }
                )
                if turn_id == "timeout":
                    assert scripts == [policy.fallback]

            events = client.get(f"{route}/events", headers=auth).json()
            for turn_id, _ in prompts:
                relevant = [e["type"] for e in events if e["turn_id"] == turn_id]
                assert relevant.count("assistant.text.delta") == 1
                assert relevant.count("assistant.message.completed") == 1
                assert relevant.count("turn.completed") == 1
            assert client.post(f"{route}/stop", headers=auth).is_success
    return report


@pytest.mark.parametrize("live", [False, True], ids=["offline", "live-providers"])
def test_bridge_routes_turns_and_sends_one_audio_sequence_per_turn(
    monkeypatch, tmp_path, live
):
    env_file = os.getenv("MIA_ROUTER_LIVE_TEST_ENV")
    if live and not env_file:
        pytest.skip(
            "Set MIA_ROUTER_LIVE_TEST_ENV to run real OpenAI reasoning and speech"
        )
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("ADAPTER_API_KEY", key)
    policy = load_policy()
    traces = []
    delay_timeout = {"simulate_timeout": lambda turn: turn.turn_id == "timeout"}
    dependencies = {}
    if live:
        provider_key = dotenv_values(env_file).get("OPENAI_API_KEY")
        assert provider_key
        monkeypatch.setenv("OPENAI_API_KEY", provider_key)
    else:
        policy = policy.model_copy(update={"strong_timeout_ms": 30})
        dependencies["speech_factory"] = SpeechFixture
    # Create the shared async client without I/O. The ASGI thread owns all its requests.
    client = httpx.AsyncClient(
        base_url="https://api.openai.com",
        headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"},
    )
    if live:
        adapter = make_router(client, policy, traces.append, **delay_timeout)
    else:
        adapter = RouterAdapter(
            policy,
            ScriptedAgent(Answer("Orion launches Friday at 10 AM UTC.")),
            ScriptedAgent(
                Answer("Start with a 10% canary and roll back above 2% errors.")
            ),
            traces.append,
            **delay_timeout,
        )
    app = public_bridge(
        adapter,
        public_url="",
        ledger=tmp_path / "bridge.sqlite",
        transcript_source="meetstream",
        **dependencies,
    )
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with client, original(app):
            yield

    app.router.lifespan_context = lifespan
    # Each speech chunk can take up to 30 seconds to start streaming.
    report = verify_bridge(app, key, policy, delivery_timeout=90 if live else 30)
    routes = [trace["final_route"] for trace in traces]
    diagnostic = [
        (
            trace["turn_id"],
            attempt["outcome"],
            attempt["error_code"],
            attempt["latency_ms"],
        )
        for trace in traces
        for attempt in trace["attempts"]
    ]
    assert routes == ["fast", "strong", "fallback"], diagnostic
    assert "friday" in report[0]["answer"].lower()
    assert re.search(r"\b(?:10|ten)\s*(?:%|percent)", report[1]["answer"], re.I)
    assert re.search(r"\b(?:2|two)\s*(?:%|percent)", report[1]["answer"], re.I)
    if live:
        assert "lookup_project" in traces[1]["attempts"][0]["tools"]
        evidence = os.getenv("MIA_ROUTER_BRIDGE_EVIDENCE")
        if evidence:
            Path(evidence).write_text(
                json.dumps({"audio": report, "routes": traces}, indent=2) + "\n"
            )


def test_bridge_rejects_runtime_replacement(monkeypatch, tmp_path):
    policy = load_policy()
    adapter = RouterAdapter(policy, ScriptedAgent(), ScriptedAgent(), lambda row: None)
    # A harmless adapter fixture represents an installed alternate runtime.
    monkeypatch.setattr(
        "meetstream_agent_adapter.server.load_adapter", lambda *args, **kwargs: adapter
    )
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("ADAPTER_API_KEY", key)
    auth = {"Authorization": f"Bearer {key}"}
    app = public_bridge(
        adapter,
        public_url="",
        ledger=tmp_path / "bridge.sqlite",
        transcript_source="meetstream",
        speech_factory=SpeechFixture,
    )
    with TestClient(app) as client:
        created = client.post(
            "/v1/sessions", headers=auth, json={"bot_id": "synthetic-bot"}
        )
        assert created.is_success
        path = f"/v1/sessions/{created.json()['session_id']}"
        response = client.post(
            f"{path}/runtime", headers=auth, json={"profile": "openai"}
        )
        assert response.status_code == 409
        assert client.get(path, headers=auth).json()["runtime_revision"] == 0


def test_overlong_spoken_answer_uses_a_single_deliverable_fallback(
    monkeypatch, tmp_path
):
    policy = load_policy().model_copy(update={"strong_timeout_ms": 30})
    many_sentences = " ".join(f"Step {number}." for number in range(1, 10))
    adapter = RouterAdapter(
        policy,
        ScriptedAgent(Answer("Orion launches Friday at 10 AM UTC.")),
        ScriptedAgent(Answer(many_sentences)),
        lambda row: None,
        simulate_timeout=lambda turn: turn.turn_id == "timeout",
    )
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("ADAPTER_API_KEY", key)
    app = public_bridge(
        adapter,
        public_url="",
        ledger=tmp_path / "bridge.sqlite",
        transcript_source="meetstream",
        speech_factory=SpeechFixture,
    )
    report = verify_bridge(app, key, policy)
    assert report[1]["answer"] == policy.fallback
