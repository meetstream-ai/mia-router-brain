"""Wiring for the public bridge and a MIA owner with finalized speech turns."""

import json
import os
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
from meetstream_agent_adapter.config import Settings
from meetstream_agent_adapter.contract import AdapterError
from meetstream_agent_adapter.host import SessionHost
from meetstream_agent_adapter.native import NativeMIAOutput
from meetstream_agent_adapter.server import create_app

from .demo_tools import project_tools
from .provider import OpenAIAgent, model_client
from .router import RouterAdapter


def open_client() -> httpx.AsyncClient:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY or supply --env-file")
    return httpx.AsyncClient(
        base_url="https://api.openai.com",
        headers={"Authorization": f"Bearer {key}"},
        follow_redirects=False,
        timeout=httpx.Timeout(15.0, connect=3.0),
    )


def make_router(client, policy, record: Callable, **options) -> RouterAdapter:
    """Build a router with an existing OpenAI client."""
    if {policy.fast.provider, policy.strong.provider} != {"openai"}:
        raise ValueError(
            "Use configured_router for non-OpenAI or mixed-provider policies"
        )
    return RouterAdapter(
        policy,
        OpenAIAgent(client, policy.fast, policy, allow_tools=False),
        OpenAIAgent(client, policy.strong, policy, allow_tools=True),
        record,
        **options,
    )


@asynccontextmanager
async def configured_router(policy, record: Callable, **options):
    """Open only the credentials and connections used by this policy."""
    async with AsyncExitStack() as stack:
        clients = {}
        for model in (policy.fast, policy.strong):
            connection = (model.provider, model.base_url, model.api_key_env)
            if connection not in clients:
                clients[connection] = await stack.enter_async_context(
                    model_client(model)
                )
        fast, strong = (
            clients[(model.provider, model.base_url, model.api_key_env)]
            for model in (policy.fast, policy.strong)
        )
        yield RouterAdapter(
            policy,
            OpenAIAgent(
                fast,
                policy.fast,
                policy,
                allow_tools=False,
                endpoint="chat/completions",
            ),
            OpenAIAgent(
                strong,
                policy.strong,
                policy,
                allow_tools=True,
                endpoint="chat/completions",
            ),
            record,
            **options,
        )


def jsonl_recorder(path: Path) -> Callable:
    path.parent.mkdir(parents=True, exist_ok=True)

    # Metrics contain IDs and counters. No participant text or credentials.
    def record(row):
        try:
            with path.open("a", encoding="utf-8") as stream:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        except OSError:
            # Telemetry failures must not turn a delivered answer into a failed turn.
            import logging

            logging.getLogger(__name__).error("Could not append router metrics")

    return record


async def attach_mia(context, adapter, tools, deliver, clear_playback, pending):
    """Replace reasoning inside a caller-owned MIA speech pipeline."""
    output = NativeMIAOutput(deliver, clear_playback, pending)
    return await SessionHost.create(
        context,
        adapter,
        tools,
        output,
        turn_timeout=adapter.policy.turn_timeout_ms / 1000 + 1,
    )


def reject_runtime_switch(profile, **config):
    raise AdapterError(
        "runtime_unavailable", "Set the router models in the routing policy"
    )


def public_bridge(
    adapter,
    *,
    public_url,
    ledger,
    transcript_source="deepgram",
    speech_provider="openai",
    **test_dependencies,
):
    voice_settings = (
        {"speech_model": "aura-2-thalia-en"} if speech_provider == "deepgram" else {}
    )
    settings = Settings(
        speech_provider=speech_provider,
        **voice_settings,
        output="voice_and_chat",
        workspace="mia-router",
        public_url=public_url,
        ledger=str(ledger),
        wake_words=["hey mia", "hamia"],
        followup_seconds=45,
        max_sessions=2,
        transcript_source=transcript_source,
        turn_timeout=adapter.policy.turn_timeout_ms / 1000 + 1,
    )
    return create_app(
        settings,
        adapter=adapter,
        adapter_factory=reject_runtime_switch,
        tool_specs=project_tools(),
        **test_dependencies,
    )
