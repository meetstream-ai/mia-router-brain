import json

import httpx
import pytest
from meetstream_agent_adapter.contract import EventType
from test_router import ScriptedAgent, meeting, submit, turn

from mia_router.config import Model, load_policy
from mia_router.demo_tools import project_tools
from mia_router.provider import OpenAIAgent, model_client
from mia_router.router import Answer


def response(request, message, finish="stop"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-fixture",
            "object": "chat.completion",
            "created": 1,
            "model": json.loads(request.content)["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", **message},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
        },
    )


@pytest.mark.parametrize(
    "provider", ["openai", "gemini", "anthropic", "deepseek", "compatible"]
)
async def test_tool_uses_shared_executor_and_counts_both_model_calls(provider):
    requests = []

    async def transport(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            assert body["tools"][0]["function"]["name"] == "lookup_project"
            if provider == "gemini":
                assert "response_format" not in body
            return response(
                request,
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            **(
                                {
                                    "extra_content": {
                                        "google": {"thought_signature": "fixture"}
                                    }
                                }
                                if provider == "gemini"
                                else {}
                            ),
                            "function": {
                                "name": "lookup_project",
                                "arguments": '{"project":"Orion"}',
                            },
                        }
                    ],
                },
                "tool_calls",
            )
        if provider == "gemini":
            assert (
                body["messages"][-2]["tool_calls"][0]["extra_content"]["google"][
                    "thought_signature"
                ]
                == "fixture"
            )
            assert body["response_format"]["type"] == "json_schema"
        tool_result = body["messages"][-1]
        assert tool_result["role"] == "tool"
        assert tool_result["tool_call_id"] == "call-1"
        assert json.loads(tool_result["content"])["data"]["canary_percent"] == 10
        return response(
            request,
            {"content": '{"status":"answer","text":"Start with a 10% canary."}'},
        )

    policy = load_policy()
    policy = policy.model_copy(
        update={"strong": policy.strong.model_copy(update={"provider": provider})}
    )
    async with httpx.AsyncClient(
        base_url="https://api.openai.com", transport=httpx.MockTransport(transport)
    ) as client:
        agent = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(ScriptedAgent(), agent, policy, specs=project_tools()) as (
            host,
            spoken,
            traces,
        ):
            await submit(host, turn("Check the rollout registry for Orion."))
            assert spoken == ["Start with a 10% canary."]
            assert any(e.type == EventType.TOOL_COMPLETED for e in host.events)
            assert traces[0]["estimated_model_cost_usd"] == 0.00033
            assert traces[0]["attempts"][0]["requests"] == 2


async def test_provider_refusal_has_one_fallback_and_no_raw_output():
    async def transport(request):
        return response(request, {"content": None, "refusal": "Provider refusal"})

    policy = load_policy()
    async with httpx.AsyncClient(
        base_url="https://api.openai.com", transport=httpx.MockTransport(transport)
    ) as client:
        agent = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(ScriptedAgent(), agent, policy) as (host, spoken, traces):
            await submit(host, turn("Compare the trade-offs."))
            assert spoken == [policy.fallback]
            assert traces[0]["attempts"][0]["error_code"] == "model_refusal"


async def test_fast_timeout_escalates_once_and_usage_is_unknown():
    async def transport(request):
        raise httpx.ReadTimeout("provider took too long")

    policy = load_policy().model_copy(update={"strong_timeout_ms": 30})
    async with httpx.AsyncClient(
        base_url="https://api.openai.com", transport=httpx.MockTransport(transport)
    ) as client:
        agent = OpenAIAgent(client, policy.fast, policy, allow_tools=False)
        async with meeting(
            agent, ScriptedAgent(), policy, simulate_timeout=lambda _: True
        ) as (host, spoken, traces):
            await submit(host, turn("What time is it?"))
            assert spoken == [policy.fallback]
            assert traces[0]["unknown_usage_requests"] == 1
            assert traces[0]["estimated_model_cost_usd"] is None
            assert traces[0]["escalation_reason"] == "timeout"


async def test_escalation_for_missing_context_does_not_expose_unrelated_registry():
    async def transport(request):
        body = json.loads(request.content)
        assert "tools" not in body
        return response(
            request, {"content": '{"status":"insufficient_context","text":""}'}
        )

    policy = load_policy()
    async with httpx.AsyncClient(
        base_url="https://api.openai.com", transport=httpx.MockTransport(transport)
    ) as client:
        strong = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(
            ScriptedAgent(Answer(None)), strong, policy, specs=project_tools()
        ) as (host, spoken, traces):
            await submit(host, turn("Did the customer approve the launch?"))
            assert spoken == [policy.clarification]
            assert traces[0]["final_route"] == "clarification"


async def test_registry_answer_without_tool_result_is_withheld():
    async def transport(request):
        return response(
            request,
            {
                "content": '{"status":"answer","text":"The registry lists a 99% canary."}'
            },
        )

    policy = load_policy()
    async with httpx.AsyncClient(
        base_url="https://api.openai.com", transport=httpx.MockTransport(transport)
    ) as client:
        strong = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(ScriptedAgent(), strong, policy, specs=project_tools()) as (
            host,
            spoken,
            _,
        ):
            await submit(host, turn("Check the rollout registry for Orion."))
            assert spoken == [policy.clarification]
            assert all(e.type != EventType.TOOL_COMPLETED for e in host.events)


@pytest.mark.parametrize(
    ("provider", "url", "key"),
    [
        ("openai", "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
        (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "GEMINI_API_KEY",
        ),
        (
            "anthropic",
            "https://api.anthropic.com/v1/chat/completions",
            "ANTHROPIC_API_KEY",
        ),
        ("deepseek", "https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY"),
        ("hermes", "http://127.0.0.1:8642/v1/chat/completions", "HERMES_API_KEY"),
        (
            "compatible",
            "https://example.invalid/custom/v1/chat/completions",
            "TEST_PROVIDER_KEY",
        ),
    ],
)
async def test_provider_uses_its_own_endpoint_and_credential(
    monkeypatch, provider, url, key
):
    monkeypatch.setenv(key, "fixture-provider-token")

    async def transport(request):
        assert str(request.url) == url
        assert request.headers["Authorization"] == "Bearer fixture-provider-token"
        body = json.loads(request.content)
        assert ("response_format" in body) == (
            provider in {"openai", "gemini", "anthropic", "deepseek"}
        )
        if provider == "deepseek":
            assert body["thinking"] == {"type": "disabled"}
        status = "answer"
        if (
            provider == "hermes"
            and 'Use "answer" for a supported answer'
            not in body["messages"][0]["content"]
        ):
            # Observed from the gateway when the prompt omitted the success enum.
            status = "success"
        content = json.dumps({"status": status, "text": "Friday."})
        if (
            provider == "hermes"
            and "For this reply, return only JSON"
            not in body["messages"][-1]["content"]
        ):
            # Some Hermes backends return plain text without a turn-level reminder.
            content = "Friday."
        return response(request, {"content": content})

    policy = load_policy()
    extra = (
        {"base_url": "https://example.invalid/custom/v1", "api_key_env": key}
        if provider == "compatible"
        else {}
    )
    model = Model.model_validate(
        {**policy.fast.model_dump(), "provider": provider, **extra}
    )
    policy = policy.model_copy(update={"fast": model})
    async with model_client(model, transport=httpx.MockTransport(transport)) as client:
        agent = OpenAIAgent(
            client, model, policy, allow_tools=False, endpoint="chat/completions"
        )
        async with meeting(agent, ScriptedAgent(), policy) as (host, spoken, traces):
            await submit(host, turn("When is the launch?"))
            assert spoken == ["Friday."]
            assert traces[0]["attempts"][0]["provider"] == provider


async def test_hermes_gateway_withholds_client_tool_turns_without_calling_gateway():
    async def unexpected(request):
        pytest.fail("Registry turns must stay outside the Hermes gateway")

    policy = load_policy()
    policy = policy.model_copy(
        update={"strong": policy.strong.model_copy(update={"provider": "hermes"})}
    )
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(unexpected)
    ) as client:
        strong = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(ScriptedAgent(), strong, policy, specs=project_tools()) as (
            host,
            spoken,
            traces,
        ):
            await submit(host, turn("Check the rollout registry for Orion."))
            assert spoken == [policy.clarification]
            assert traces[0]["attempts"][0]["requests"] == 0


def test_custom_endpoint_cannot_inherit_the_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    values = load_policy().fast.model_dump()
    with pytest.raises(ValueError, match="explicit api_key_env"):
        Model.model_validate({**values, "base_url": "https://example.invalid"})
    model = Model.model_validate(
        {
            **values,
            "base_url": "http://example.invalid",
            "api_key_env": "OPENAI_API_KEY",
        }
    )
    with pytest.raises(ValueError, match="HTTPS or loopback HTTP"):
        model_client(model)


@pytest.mark.parametrize("change", [{"MODEL": "custom"}, {"PROVIDER": "gemini"}])
def test_model_change_does_not_inherit_previous_prices(change):
    env = {"MIA_FAST_" + key: value for key, value in change.items()}
    model = load_policy(model_env=env).fast
    assert model.input_usd_per_million is None
    assert model.output_usd_per_million is None
    env.update(MIA_FAST_INPUT_USD_PER_MILLION="0", MIA_FAST_OUTPUT_USD_PER_MILLION="4")
    priced = load_policy(model_env=env).fast
    assert (priced.input_usd_per_million, priced.output_usd_per_million) == (0, 4)


async def test_unknown_fast_usage_does_not_become_a_priced_whole_turn():
    policy = load_policy()

    async def transport(request):
        if json.loads(request.content)["model"] == policy.fast.name:
            raise httpx.ReadTimeout("fixture")
        return response(request, {"content": '{"status":"answer","text":"Friday."}'})

    async with httpx.AsyncClient(
        base_url="https://fixture.invalid", transport=httpx.MockTransport(transport)
    ) as client:
        fast = OpenAIAgent(client, policy.fast, policy, allow_tools=False)
        strong = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(fast, strong, policy) as (host, spoken, traces):
            await submit(host, turn("When is the launch?"))
            assert spoken == ["Friday."]
            assert traces[0]["attempts"][1]["estimated_model_cost_usd"] > 0
            assert traces[0]["estimated_model_cost_usd"] is None


async def test_missing_registry_project_cannot_ground_an_answer():
    requests = []

    async def transport(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return response(
                request,
                {
                    "tool_calls": [
                        {
                            "id": "call-unknown",
                            "type": "function",
                            "function": {
                                "name": "lookup_project",
                                "arguments": '{"project":"Unknown"}',
                            },
                        }
                    ]
                },
                "tool_calls",
            )
        return response(
            request,
            {"content": '{"status":"answer","text":"Start with a 10% canary."}'},
        )

    policy = load_policy()
    async with httpx.AsyncClient(
        base_url="https://fixture.invalid", transport=httpx.MockTransport(transport)
    ) as client:
        strong = OpenAIAgent(client, policy.strong, policy, allow_tools=True)
        async with meeting(ScriptedAgent(), strong, policy, specs=project_tools()) as (
            host,
            spoken,
            traces,
        ):
            await submit(host, turn("Check the rollout registry for Unknown."))
            assert spoken == [policy.clarification]
            assert traces[0]["final_route"] == "clarification"
            assert len(requests) == 2
