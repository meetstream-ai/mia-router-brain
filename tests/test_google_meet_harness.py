from pathlib import Path

import pytest
from meetstream import DEFAULT_BASE_URL

from mia_router.config import load_policy
from scripts.live_google_meet import (
    PROBE_PROMPT_PATTERN,
    RouterAudio,
    VerificationError,
    configuration,
    confirm_audio_path,
    fallback_count,
    live_platform,
    scenarios_for,
    verify_transcript,
)


def test_live_configuration_comes_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIA_FAST_PROVIDER", "anthropic")
    monkeypatch.setenv("MIA_MEET_TEST_URL", "invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "shell-only")
    Path("router.toml").write_text("invalid toml")
    env = Path(".env")
    env.write_text(
        "MEETSTREAM_API_KEY=fake\nDEEPGRAM_API_KEY=fake\nGOOGLE_API_KEY=fake\n"
        "MIA_FAST_PROVIDER=openai\nMIA_FAST_MODEL=gpt-4.1-mini\n"
        "MIA_STRONG_PROVIDER=gemini\nMIA_STRONG_MODEL=gemini-3.1-flash-lite\n"
        "PUBLIC_BASE_URL=https://tunnel.example.org/\n"
        "MIA_MEET_TEST_URL=https://meet.google.com/qhv-rnzw-ktp\n"
    )
    with pytest.raises(VerificationError, match="Set OPENAI_API_KEY in .env"):
        configuration(env)
    with env.open("a") as stream:
        stream.write("OPENAI_API_KEY=dotenv-only\n")
    origin, room, port, policy, speech, credentials = configuration(env)
    assert (origin, room, port) == (
        "https://tunnel.example.org",
        "https://meet.google.com/qhv-rnzw-ktp",
        8098,
    )
    assert (policy.fast.provider, policy.strong.provider) == ("openai", "gemini")
    assert credentials["OPENAI_API_KEY"] == "dotenv-only"
    assert credentials["GEMINI_API_KEY"] == "fake"
    assert speech == "openai"


@pytest.mark.parametrize(
    ("fast", "strong", "keys", "strong_prompt"),
    [
        (
            "anthropic",
            "deepseek",
            "ANTHROPIC_API_KEY=fake\nDEEPSEEK_API_KEY=fake",
            "registry",
        ),
        (
            "deepseek",
            "hermes",
            "DEEPSEEK_API_KEY=fake\nHERMES_API_KEY=fake",
            "recommend",
        ),
        (
            "hermes",
            "anthropic",
            "HERMES_API_KEY=fake\nANTHROPIC_API_KEY=fake",
            "registry",
        ),
        (
            "compatible",
            "gemini",
            "MIA_FAST_BASE_URL=http://127.0.0.1:8123/v1\n"
            "MIA_FAST_API_KEY_ENV=CUSTOM_KEY\nCUSTOM_KEY=fake\nGOOGLE_API_KEY=fake",
            "registry",
        ),
    ],
)
def test_live_test_accepts_configured_providers_without_openai(
    tmp_path, fast, strong, keys, strong_prompt
):
    env = tmp_path / ".env"
    env.write_text(
        f"MIA_FAST_PROVIDER={fast}\nMIA_STRONG_PROVIDER={strong}\n"
        "MIA_FAST_MODEL=fast-model\nMIA_STRONG_MODEL=strong-model\n"
        "MEETSTREAM_API_KEY=fake\nDEEPGRAM_API_KEY=fake\n"
        "PUBLIC_BASE_URL=https://tunnel.example.org\n"
        "MIA_MEET_TEST_URL=https://meet.google.com/qhv-rnzw-ktp\n"
        f"{keys}\n"
    )
    _, _, _, policy, speech, credentials = configuration(env)
    assert (policy.fast.provider, policy.strong.provider) == (fast, strong)
    assert (policy.fast.name, policy.strong.name) == ("fast-model", "strong-model")
    assert speech == "deepgram"
    assert "OPENAI_API_KEY" not in credentials
    assert strong_prompt in scenarios_for(policy)[1][1]


def test_live_deadline_override_leaves_the_default_policy_intact(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "MIA_FAST_PROVIDER=deepseek\nMIA_FAST_MODEL=fast-model\nDEEPSEEK_API_KEY=fake\n"
        "MIA_STRONG_PROVIDER=hermes\nMIA_STRONG_MODEL=strong-model\nHERMES_API_KEY=fake\n"
        "MEETSTREAM_API_KEY=fake\nDEEPGRAM_API_KEY=fake\n"
        "PUBLIC_BASE_URL=https://tunnel.example.org\n"
        "MIA_MEET_TEST_URL=https://meet.google.com/qhv-rnzw-ktp\n"
        "MIA_MEET_TEST_STRONG_TIMEOUT_MS=18000\n"
    )
    *_, policy, _, _ = configuration(env)
    default = load_policy()
    assert policy.fast_timeout_ms == default.fast_timeout_ms
    assert policy.strong_timeout_ms == 18000
    assert policy.turn_timeout_ms == 19500
    assert default.strong_timeout_ms == 6500


def test_fallback_count_distinguishes_missing_and_duplicate_audio():
    fallback = load_policy().fallback
    assert fallback_count("Unrelated audio", fallback) == 0
    assert fallback_count(fallback.replace("couldn't", "could not"), fallback) == 1
    assert fallback_count(f"{fallback} {fallback}", fallback) == 2


@pytest.mark.parametrize(
    ("registry_case", "transcript"),
    [
        (False, "First get QA approval. Then launch on Friday at 10 a.m. UTC."),
        (True, "The canary size is 10%. Roll back when errors are above 2%."),
    ],
)
def test_strong_audio_is_checked_against_the_selected_scenario(
    registry_case, transcript
):
    item = {"case": "strong", "received_transcript": transcript}
    verify_transcript(
        item, registry_case=registry_case, fallback=load_policy().fallback
    )
    with pytest.raises(VerificationError):
        verify_transcript(
            item, registry_case=not registry_case, fallback=load_policy().fallback
        )


@pytest.mark.parametrize("ready_on", [1, 2, None])
async def test_audio_check_retries_until_the_path_is_confirmed(ready_on):
    sent = 0

    async def probe():
        nonlocal sent
        sent += 1

    def confirmed():
        return sent == ready_on

    if ready_on is None:
        with pytest.raises(VerificationError, match="audio check"):
            await confirm_audio_path(
                probe, confirmed, "the audio check", seconds_per_attempt=0
            )
        assert sent == 3
    else:
        assert (
            await confirm_audio_path(
                probe, confirmed, "the audio check", seconds_per_attempt=0
            )
            == ready_on
        )
        assert sent == ready_on


@pytest.mark.parametrize("time", ["10 a.m.", "10am", "10a.m.", "ten AM"])
def test_launch_time_accepts_compact_transcription(time):
    item = {"case": "fast", "received_transcript": f"Friday at {time} UTC."}
    verify_transcript(item, registry_case=True, fallback=load_policy().fallback)


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("The Orion launch is scheduled for Friday.", "The Orion launch"),
        ("Mia. Recommend a sequence for the launch.", "Recommend a sequence"),
        (
            "Compare the rollout options for timeout verification.",
            "Compare the rollout options",
        ),
        ("This is a microphone check for the meeting test.", None),
    ],
)
def test_synthetic_probe_patterns_rescue_only_the_scored_prompts(transcript, expected):
    match = PROBE_PROMPT_PATTERN.match(transcript)
    if expected is None:
        assert match is None
    else:
        assert match is not None
        assert transcript[match.end() :].startswith(expected)


@pytest.mark.parametrize(
    "time", ["10 p.m.", "10:30 a.m.", "11:10 a.m.", "10 days after noon"]
)
def test_launch_time_rejects_an_incorrect_hour_or_minute(time):
    with pytest.raises(VerificationError):
        verify_transcript(
            {"case": "fast", "received_transcript": f"Friday at {time} UTC."},
            registry_case=True,
            fallback=load_policy().fallback,
        )


def test_only_current_router_audio_can_supply_answer_evidence():
    capture = RouterAudio()
    capture.receive("Adapter SDK Test", b"warmup")
    capture.start()
    capture.receive("Router QA Speaker and Listener", b"the expected facts")
    capture.receive("Adapter SDK Test", b"\x00\x00")
    with pytest.raises(VerificationError):
        capture.finish()
    capture.start()
    capture.receive("Adapter SDK Test", b"answer")
    capture.receive("Guest", b"other")
    assert capture.finish() == b"answer"
    assert capture.frames == 1


def test_listener_fails_when_the_recording_is_incomplete():
    capture = RouterAudio()
    capture.max_bytes = 6
    capture.start()
    capture.receive("Adapter SDK Test", b"answer")
    capture.receive("Adapter SDK Test", b"repeat")
    with pytest.raises(VerificationError, match="audio limit"):
        capture.finish()


async def test_live_platform_uses_the_sdk_origin_even_with_a_shell_override(
    monkeypatch,
):
    monkeypatch.setenv("MEETSTREAM_API_KEY", "fixture")
    monkeypatch.setenv("MEETSTREAM_API_URL", "https://unused.example")
    async with live_platform() as platform:
        assert platform.http.base_url == DEFAULT_BASE_URL
