import io
import json
import re
import struct
import wave

import httpx
import pytest

from mia_router import wiring
from mia_router.config import load_policy
from mia_router.evaluation import CASES, run_evaluation, save_audio


def test_streamed_wav_with_unknown_length_is_saved_as_a_playable_file(tmp_path):
    source = io.BytesIO()
    samples = b"\x01\x00" * 2400
    with wave.open(source, "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(samples)
    streamed = bytearray(source.getvalue())
    struct.pack_into("<I", streamed, 4, 0xFFFFFFFF)
    struct.pack_into("<I", streamed, 40, 0xFFFFFFFF)

    path = tmp_path / "answer.wav"
    record = save_audio(path, bytes(streamed))

    assert record == {"file": "answer.wav", "duration_ms": 100}
    with wave.open(str(path), "rb") as playable:
        assert playable.getnframes() == 2400
        assert playable.readframes(2400) == samples


@pytest.mark.parametrize("escalate", [True, False])
async def test_hermes_demo_can_pass_its_five_cases_with_no_registry_access(
    monkeypatch, tmp_path, escalate
):
    policy = load_policy(
        model_env={"MIA_STRONG_PROVIDER": "hermes", "MIA_STRONG_MODEL": "hermes-agent"}
    )
    policy = policy.model_copy(
        update={"strong_timeout_ms": 150, "escalate_on_insufficient_context": escalate}
    )
    calls = []

    def completion(request):
        body = json.loads(request.content)
        question = body["messages"][-1]["content"]
        calls.append(body["model"])
        if "When is the launch" in question:
            answer = {"status": "answer", "text": "Friday at 10 a.m. UTC."}
        elif "compare whether" in question:
            answer = {"status": "answer", "text": "Launch only after QA signoff."}
        elif "Did the customer" in question:
            answer = {"status": "insufficient_context", "text": ""}
        else:
            raise AssertionError("Unexpected model request")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": json.dumps(answer)},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    monkeypatch.setattr(
        wiring,
        "model_client",
        lambda model: httpx.AsyncClient(
            base_url="https://fixture.invalid",
            transport=httpx.MockTransport(completion),
        ),
    )
    folder = tmp_path / "evaluation"
    assert await run_evaluation(policy, folder)
    report = json.loads((folder / "report.json").read_text())
    assert len(report) == 5
    registry = next(
        row for row in report if row["trace"]["initial_reason"] == "required_tool"
    )
    assert registry["trace"]["final_route"] == "clarification"
    assert registry["trace"]["attempts"][0]["requests"] == 0
    expected = [policy.fast.name, policy.strong.name, policy.fast.name]
    assert calls == (expected + [policy.strong.name] if escalate else expected)


@pytest.mark.parametrize(
    ("answer", "valid"),
    [
        ("Friday at 10 a.m. UTC", True),
        ("Friday at ten AM U.T.C.", True),
        ("Friday at 10:00 UTC", True),
        ("Friday at 10:00 p.m. UTC", False),
        ("Friday at 11:10 a.m. UTC", False),
    ],
)
def test_demo_checks_the_full_launch_time(answer, valid):
    case = next(case for case in CASES if case.name == "routine")
    assert all(re.search(fact, answer, re.I) for fact in case.facts) == valid
