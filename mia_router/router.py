"""Select one complete answer before it enters the speech pipeline."""

import asyncio
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from time import perf_counter

from meetstream_agent_adapter.adapters.common import StatelessSession, delta
from meetstream_agent_adapter.contract import AdapterError, Turn

from .speech import fits_speech_queue

MIA_ADDRESS = re.compile(r"^\s*mia[.,:]\s+(?=\S)", re.IGNORECASE)


@dataclass(frozen=True)
class Answer:
    text: str | None


@dataclass
class Usage:
    model: str
    route: str
    provider: str = "openai"
    outcome: str = "cancelled"
    latency_ms: float = 0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unknown_usage_requests: int = 0
    estimated_model_cost_usd: float | None = None
    tools: list[str] = field(default_factory=list)
    error_code: str | None = None


def matches(patterns, text):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def matching_tools(policy, text):
    return {
        name
        for name, patterns in policy.tool_patterns.items()
        if matches(patterns, text)
    }


class RouterAdapter:
    def __init__(
        self,
        policy,
        fast,
        strong,
        record,
        *,
        simulate_timeout: Callable[[Turn], bool] | None = None,
    ):
        self.policy, self.fast, self.strong = policy, fast, strong
        self.record, self.simulate_timeout = record, simulate_timeout

    async def open_session(self, context, tools):
        return RouterSession(self, context, tools)


class RouterSession(StatelessSession):
    def __init__(self, adapter, context, tools):
        self.adapter, self.context, self.tools = adapter, context, tools
        self.policy = adapter.policy

    def preflight(self, text):
        # Rules refer to tool capabilities, not to model-generated names or permissions.
        if matching_tools(self.policy, text):
            return "strong", "required_tool"
        if len(text.split()) > self.policy.max_words or matches(
            self.policy.complexity_patterns, text
        ):
            return "strong", "complexity"
        if matches(self.policy.context_patterns, text):
            return "strong", "context_rule"
        return "fast", "routine"

    async def attempt(self, route, turn, history, deadline, attempts):
        agent = getattr(self.adapter, route)
        model = getattr(self.policy, route)
        usage = Usage(model.name, route, model.provider)
        attempts.append(usage)
        started = perf_counter()
        timeout = min(
            deadline,
            asyncio.get_running_loop().time()
            + getattr(self.policy, f"{route}_timeout_ms") / 1000,
        )
        try:
            if timeout <= asyncio.get_running_loop().time():
                raise TimeoutError
            async with asyncio.timeout_at(timeout):
                if (
                    route == "strong"
                    and self.adapter.simulate_timeout
                    and self.adapter.simulate_timeout(turn)
                ):
                    await asyncio.Future()
                result = await agent.answer(turn, history, self.tools, usage)
                # A transport that returns after its deadline still loses the turn.
                if asyncio.get_running_loop().time() >= timeout:
                    raise TimeoutError
            text = result.text.strip() if result.text is not None else ""
            if not fits_speech_queue(text):
                raise AdapterError(
                    "speech_budget", "Answer exceeds the speech queue capacity"
                )
            usage.outcome = "answer" if text else "insufficient_context"
            return text
        except TimeoutError:
            usage.outcome = "timeout"
        except AdapterError as exc:
            usage.outcome, usage.error_code = "error", exc.code
        finally:
            usage.latency_ms = round((perf_counter() - started) * 1000, 2)
            if (
                usage.requests
                and not usage.unknown_usage_requests
                and model.input_usd_per_million is not None
                and model.output_usd_per_million is not None
            ):
                usage.estimated_model_cost_usd = round(
                    (
                        model.input_usd_per_million * usage.input_tokens
                        + model.output_usd_per_million * usage.output_tokens
                    )
                    / 1_000_000,
                    9,
                )
        return ""

    async def run_turn(self, turn, history):
        started = perf_counter()
        deadline = (
            asyncio.get_running_loop().time() + self.policy.turn_timeout_ms / 1000
        )
        # The bridge already accepted this turn. ASR can leave "Mia." after
        # dropping "Hey", which can otherwise be mistaken for a project name.
        text = MIA_ADDRESS.sub("", turn.text, count=1)
        if text != turn.text:
            turn = turn.model_copy(update={"text": text})
        initial, reason = self.preflight(turn.text)
        attempts = []
        escalation = None
        final = "cancelled"
        try:
            route = initial
            text = await self.attempt(route, turn, history, deadline, attempts)
            outcome = attempts[-1].outcome
            if (
                route == "fast"
                and (
                    outcome in {"timeout", "error"}
                    or (
                        outcome == "insufficient_context"
                        and self.policy.escalate_on_insufficient_context
                    )
                )
                and asyncio.get_running_loop().time() < deadline
            ):
                escalation = outcome
                route = "strong"
                text = await self.attempt(route, turn, history, deadline, attempts)
                outcome = attempts[-1].outcome
            if text:
                final = route
            elif outcome == "insufficient_context":
                final, text = "clarification", self.policy.clarification
            else:
                final, text = "fallback", self.policy.fallback
            yield delta(text)
        finally:
            costs = [a.estimated_model_cost_usd for a in attempts if a.requests]
            self.adapter.record(
                {
                    "session_id": self.context.session_id,
                    "turn_id": turn.turn_id,
                    "initial_route": initial,
                    "initial_reason": reason,
                    "escalation_reason": escalation,
                    "final_route": final,
                    "latency_ms": round((perf_counter() - started) * 1000, 2),
                    "estimated_model_cost_usd": round(sum(costs), 9)
                    if costs and None not in costs
                    else None,
                    "unknown_usage_requests": sum(
                        a.unknown_usage_requests for a in attempts
                    ),
                    "attempts": [asdict(a) for a in attempts],
                }
            )
