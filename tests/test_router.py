import asyncio
from contextlib import asynccontextmanager

import pytest
from meetstream_agent_adapter.contract import EventType, SessionContext, Turn
from meetstream_agent_adapter.host import SessionHost
from meetstream_agent_adapter.native import NativeMIAOutput
from meetstream_agent_adapter.tools import ToolExecutor

from mia_router.config import load_policy
from mia_router.router import Answer, RouterAdapter


class ScriptedAgent:
    def __init__(self, *responses):
        self.responses = iter(responses)

    async def answer(self, turn, history, tools, usage):
        result = next(self.responses)
        if callable(result):
            return await result(turn, history, tools)
        return result


def turn(text, event_id="t1", timestamp=1):
    return Turn(
        text=text,
        event_id=event_id,
        turn_id=event_id,
        timestamp=timestamp,
        speaker="Maya",
    )


@asynccontextmanager
async def meeting(fast, strong, policy=None, *, specs=(), **options):
    spoken, traces = [], []
    tools = ToolExecutor(list(specs), {spec.name for spec in specs})

    async def deliver(event, active):
        if active() and event.type == EventType.DELTA:
            spoken.append(event.payload["text"])

    async def clear():
        pass

    output = NativeMIAOutput(deliver, clear, lambda: False)
    context = SessionContext(
        session_id="session", bot_id="bot", workspace="eval", profile="router"
    )
    adapter = RouterAdapter(
        policy or load_policy(), fast, strong, traces.append, **options
    )
    host = await SessionHost.create(context, adapter, tools, output)
    try:
        yield host, spoken, traces
    finally:
        await host.close()
        tools.close()


async def submit(host, question):
    assert await host.accept(question)
    async with asyncio.timeout(3):
        await host.run.task


async def test_routine_and_complex_share_committed_history():
    async def plan(turn, history, tools):
        assert history[-1] == {"role": "assistant", "content": "Orion ships Friday."}
        return Answer("Gate Friday's launch on QA signoff.")

    async with meeting(
        ScriptedAgent(Answer("Orion ships Friday.")), ScriptedAgent(plan)
    ) as (host, spoken, traces):
        await submit(host, turn("When does Orion ship?"))
        await submit(
            host, turn("Compare the trade-offs and recommend a rollout plan.", "t2", 2)
        )
        assert spoken == ["Orion ships Friday.", "Gate Friday's launch on QA signoff."]
        assert [(item["initial_route"], item["final_route"]) for item in traces] == [
            ("fast", "fast"),
            ("strong", "strong"),
        ]


async def test_insufficient_context_escalates_without_speaking_fast_draft():
    async with meeting(
        ScriptedAgent(Answer(None)), ScriptedAgent(Answer("Which customer?"))
    ) as (host, spoken, traces):
        await submit(host, turn("Did they approve it?"))
        assert spoken == ["Which customer?"]
        assert traces[0]["escalation_reason"] == "insufficient_context"
        assert [item["route"] for item in traces[0]["attempts"]] == ["fast", "strong"]


async def test_timeout_fallback_is_spoken_once_and_duplicate_cannot_replay():
    policy = load_policy().model_copy(
        update={"strong_timeout_ms": 30, "fallback": "Let's come back to that."}
    )
    async with meeting(
        ScriptedAgent(), ScriptedAgent(), policy, simulate_timeout=lambda _: True
    ) as (host, spoken, traces):
        question = turn("Compare the trade-offs.")
        await submit(host, question)
        assert not await host.accept(question)
        assert spoken == ["Let's come back to that."]
        assert traces[0]["final_route"] == "fallback"
        assert traces[0]["attempts"][0]["outcome"] == "timeout"
        assert traces[0]["estimated_model_cost_usd"] is None


async def test_interruption_has_no_fallback_or_late_speech():
    started = asyncio.Event()

    async def wait(turn, history, tools):
        started.set()
        await asyncio.sleep(20)

    async with meeting(ScriptedAgent(wait), ScriptedAgent()) as (host, spoken, traces):
        assert await host.accept(turn("When is it?"))
        await asyncio.wait_for(started.wait(), 1)
        await host.interrupt()
        assert spoken == []
        assert traces[0]["final_route"] == "cancelled"
        assert [
            e.type
            for e in host.events
            if e.type in {EventType.COMPLETED, EventType.CANCELLED}
        ] == [EventType.CANCELLED]


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Check the rollout registry.", "required_tool"),
        ("Check the rollout register for the canary size.", "required_tool"),
        ("Compare the trade-offs.", "complexity"),
    ],
)
async def test_rule_preflight_skips_fast_agent(question, reason):
    async with meeting(ScriptedAgent(), ScriptedAgent(Answer("Done."))) as (
        host,
        spoken,
        traces,
    ):
        await submit(host, turn(question))
        assert spoken == ["Done."]
        assert traces[0]["initial_reason"] == reason
        assert len(traces[0]["attempts"]) == 1


async def test_fast_escalation_cannot_reset_the_whole_turn_deadline():
    async def missing_context(turn, history, tools):
        await asyncio.sleep(0.09)
        return Answer(None)

    async def blocked(turn, history, tools):
        await asyncio.Future()

    policy = load_policy().model_copy(
        update={
            "turn_timeout_ms": 150,
            "fast_timeout_ms": 125,
            "strong_timeout_ms": 145,
        }
    )
    async with meeting(
        ScriptedAgent(missing_context), ScriptedAgent(blocked), policy
    ) as (host, spoken, traces):
        await submit(host, turn("What did they decide?"))
        trace = traces[0]
        assert spoken == [policy.fallback]
        assert trace["escalation_reason"] == "insufficient_context"
        assert trace["attempts"][1]["outcome"] == "timeout"
        assert trace["attempts"][1]["latency_ms"] < 110


async def test_context_rule_and_model_escalation_switch_are_configurable():
    policy = load_policy().model_copy(
        update={
            "context_patterns": (r"\bfollow.?up\b",),
            "escalate_on_insufficient_context": False,
        }
    )
    async with meeting(
        ScriptedAgent(Answer(None)), ScriptedAgent(Answer("QA is pending.")), policy
    ) as (host, spoken, traces):
        await submit(host, turn("Follow-up from the previous discussion."))
        await submit(host, turn("Did they approve it?", "t2", 2))
        assert spoken == ["QA is pending.", policy.clarification]
        assert traces[0]["initial_reason"] == "context_rule"
        assert len(traces[1]["attempts"]) == 1


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        (
            "Mia. For the project we just discussed, check the rollout registry.",
            "For the project we just discussed, check the rollout registry.",
        ),
        (
            "Mia, for the project we just discussed, check the rollout registry.",
            "for the project we just discussed, check the rollout registry.",
        ),
        (
            "Mia owns the project. Check the rollout registry.",
            "Mia owns the project. Check the rollout registry.",
        ),
    ],
)
async def test_admitted_turn_strips_standalone_voice_address(utterance, expected):
    async def lookup(question, history, tools):
        assert question.text == expected
        return Answer("The registry lists a ten percent canary.")

    async with meeting(ScriptedAgent(), ScriptedAgent(lookup)) as (
        host,
        spoken,
        traces,
    ):
        await submit(host, turn(utterance))
        assert spoken == ["The registry lists a ten percent canary."]
        assert traces[0]["initial_reason"] == "required_tool"
