# Verification

The demo uses a synthetic launch review with real OpenAI completions and TTS. The routine question and the follow-ups share a Universal Agent Adapter session. The comparison and registry cases validate factual answer content. The timeout uses a deliberate delay in the strong adapter and expects the configured fallback.

The bridge tests cover two live paths. One submits finalized turns and checks one audio sequence, one final message, and one terminal event per turn. The other feeds 48 kHz PCM through Deepgram and checks the committed transcript turn, model route and speech output. Both use a loopback MeetStream protocol peer. The live Google Meet evidence is recorded below.

See the [README](../README.md#verification) for repeatable commands.

## Local acceptance run · 2026-11-26

| Case | Final route | Reasoning time | Estimated model cost |
| --- | --- | ---: | ---: |
| Routine launch time | Fast | 0.96 s | $0.000157 |
| Rollout plan and registry | Strong | 3.49 s | $0.000533 |
| QA gate comparison | Strong | 2.22 s | $0.000295 |
| Missing context | Clarification | 1.87 s | $0.000437 |
| Simulated timeout | Fallback | 6.50 s | No model call |

All five cases passed in two consecutive runs of the final policy. The audio run saved five PCM WAVs with validated frame counts. Reasoning times exclude STT and TTS.

The full suite passed 16 tests with the OpenAI and Deepgram loopbacks enabled. Lint, formatting, dependency consistency, wheel build, loopback CLI startup, and unauthenticated session rejection checks passed. The installed Starlette version emitted a deprecation warning about its use of HTTPX in `TestClient`.

Local evidence lives in `runs/demo-evidence/`, `runs/repeat-eval/`, `runs/bridge-loopback.json`, and `runs/speech-loopback.json`.

## Security and reliability retest · 2026-11-26

Source review covered the router and policy, model response and tool handling, bridge authentication and session lifecycle, speech delivery, logs, CLI, configuration and test fixtures. Three failures were reproduced with local fixtures and fixed.

- A registry answer now requires successful lookup results from the current turn.
- The bridge rejects runtime replacement and keeps its configured router active.
- A reply that would exceed the Adapter speech queue triggers escalation or fallback before the bridge receives any answer text. Configured fallback and clarification messages are validated against the same queue limit.

The suite passed 19 tests with both live-provider loopbacks enabled. The live demo passed all five cases and saved one WAV per case. Evidence lives in `runs/hardened-demo/`, `runs/hardened-bridge.json` and `runs/hardened-speech.json`. Chrome automation expired while opening Meet during that retest.

## Google Meet acceptance · 2026-11-26

Two MeetStream bots joined a dedicated Google Meet call. One participant sent the three synthetic questions through its microphone and recorded the router's responses from the room's audio stream. The host's microphone and camera stayed off. The test injected a delay only for the designated timeout question.

| In-room prompt | Verified result | Reasoning time |
| --- | --- | ---: |
| Ask when Orion launches | GPT-4.1 mini answered Friday at 10 a.m. UTC | 1.28 s |
| Ask for the previously discussed project's rollout rules | GPT-5 mini resolved Orion from the shared history, called the registry, and said to use a 10% canary and roll back above 2% errors | 2.65 s |
| Ask for the simulated timeout | The configured fallback played once. The timeout attempt made zero model requests | 6.50 s |

The independent listener received router-attributed PCM in every case. Each turn had one final message and one completion event. Whisper and a separate Deepgram transcription both recognized the configured fallback once. The fallback is audible between 15.4 and 23.5 seconds in the uncut 35.08-second clip. Both test bots reached `Stopped`.

Live retesting led to three changes. The bridge accepts the observed wake transcription “Hamia” and removes a leading “Mia.” address from already-admitted turns. The routing rule accepts “rollout register” as a registry lookup. The fast attempt gets 3.2 seconds to handle observed provider latency, within the existing 8-second total budget.

The local test suite passed all 23 tests with both provider loopbacks enabled. Live evidence is retained in `runs/google-meet-retest/live-confirmed/`, including the report, router trace, and three received WAVs.

## Provider compatibility · 2026-11-27

The live mixed-provider demo passed all five cases with GPT-4.1 mini as the fast model and Gemini 3.1 Flash-Lite as the strong model. Gemini completed a real function call against the shared registry and produced a grounded response. The test used a 12-second strong deadline and a 15-second overall deadline. Evidence is available locally at `runs/provider-mixed-verification/report.json`.

Offline tests verify the request and response contracts for OpenAI, Gemini, Anthropic, DeepSeek, Hermes Agent and a generic compatible endpoint. The Hermes Agent gateway mode leaves shared-tool turns outside the gateway. Anthropic, DeepSeek and Hermes Agent require a separate live smoke test with their own credentials or gateway.
