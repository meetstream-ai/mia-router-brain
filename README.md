# MIA Router Brain

A reference routing layer for MIA, the MeetStream voice agent. Routine turns take a single fast-model call. Multi-step requests and registry lookups go directly to the stronger model. Both use the same meeting history, and only the selected answer enters the speech pipeline.

MIA is the voice agent that [MeetStream](https://meetstream.ai) bots bring into Google Meet, Zoom, and Microsoft Teams. See the [agent setup guide](https://docs.meetstream.ai/guides/mia/create-an-agent) and the [MeetStream dashboard](https://app.meetstream.ai).

## Run the demo

The default demo requires Python 3.12 or 3.13, Git, and an OpenAI API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
# Set OPENAI_API_KEY in .env, or point --env-file at an existing file.
mia-router-brain demo --audio
```

The CLI is installed as `mia-router-brain`. The short command `mia-router` also works.

The demo runs a synthetic launch review through real models. It verifies five turns: routine Q&A, a tool-backed rollout plan, a comparison, an insufficient-context clarification, and a simulated timeout. With Hermes as the strong provider, the registry case checks for a clarification with zero gateway calls. The comparison still requires a strong-model answer. Exit status 1 means at least one expectation failed. The run directory contains `report.json` with assertions and answers, `routes.jsonl` with structured telemetry, and optional playable WAV files. `--output` accepts a new directory. The timeout simulation runs only inside the demo and tests.

## Routing policy

The CLI loads `router.toml` in the current directory when it exists and otherwise uses the [bundled defaults](mia_router/default.toml). Use `--config path/to/policy.toml` before a subcommand to select a different file.

| Condition | Decision |
| --- | --- |
| Required tool phrase, complexity regex, word count, or context regex matches | Start with the configured strong model |
| Routine turn | Start with the configured fast model |
| Fast model signals insufficient context | Try the stronger model once if enabled and time remains |
| Fast model times out or returns a provider error | Try the stronger model once if time remains |
| Selected model needs more information | Use the configured clarification |
| Selected model errors or exhausts its deadline | Use the configured fallback |

The defaults give the fast attempt 3.2 seconds and the strong attempt 6.5 seconds, with an 8-second total reasoning budget. A late result cannot replace the fallback. An interrupted turn is fenced by the Adapter host. The fast agent receives no tool definitions. The stronger agent can access read-only tools whose routing patterns match the current request. The Adapter further applies its allowlist, JSON Schema validation, and invocation scope. A tool-dependent answer requires a successful result from every matched lookup in the current turn. The reference exposes a read-only synthetic rollout registry.

Telemetry records the initial and final route, decision reasons, attempt timings, tools, actual provider tokens and estimated model cost. The estimate applies the configured standard input/output rates to reported tokens and excludes cache discounts, TTS, transcription and meeting fees. A turn’s cost is null when a billed request lacks usage or either rate is missing. Per-attempt estimates remain available for fully priced attempts. Update both prices when changing model IDs. [OpenAI model pricing](https://developers.openai.com/api/docs/pricing)

## Choose reasoning providers

Generate a local policy, then open `router.toml` in your editor.

```bash
mia-router-brain init-config
# Edit provider and name under [fast] and [strong], then set your keys in .env.
mia-router-brain check-config
mia-router-brain demo
```

`init-config` preserves existing files. Use `--output another.toml` to create an additional policy. `check-config` prints the selected providers and models and checks for the required credentials locally. Run `demo` to verify that the providers accept your chosen models.

Set `provider` separately in `[fast]` and `[strong]`. Existing configs use OpenAI by default. Set `name` to a model available from the selected provider and update both per-million-token prices. The strong model needs client-side function calling for registry requests.

| Provider | Key in your local environment | Model or endpoint |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` fast and `gpt-5.4-mini` strong. The strong default uses `reasoning_effort = "none"` for Chat Completions tool calls. |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-3.1-flash-lite` with `reasoning_effort = "minimal"` |
| `anthropic` | `ANTHROPIC_API_KEY` | A Claude model with structured output and function calling |
| `deepseek` | `DEEPSEEK_API_KEY` | A Chat Completions model such as `deepseek-flash`. This integration disables thinking |
| `hermes` | `HERMES_API_KEY` | A dedicated Hermes Agent API gateway, default `http://127.0.0.1:8642/v1`, typically `hermes-agent` |
| `compatible` | Set `api_key_env` | Set `base_url` to the Chat Completions API root, including any prefix such as `/v1` |

Use a dedicated Hermes Agent gateway profile with its server-side tools and memory disabled. The gateway option handles text turns. Pair it with a tool-capable strong provider for registry lookups. For a **Hermes model** served by a Chat Completions endpoint with client-side function calling, select `compatible` instead. An endpoint must return OpenAI-shaped chat completions and follow the router’s JSON answer contract.

Custom API URLs require an explicit `api_key_env`. Use HTTPS or loopback HTTP. A text-only `demo` needs only the selected reasoning providers' keys. `demo --audio` also uses OpenAI TTS. To use the meeting bridge without an OpenAI key, choose non-OpenAI reasoning models and run `mia-router-brain serve --speech-provider deepgram`. Provider-specific delays can be adjusted using the existing per-route and total timeout settings. [Gemini](https://ai.google.dev/gemini-api/docs/openai) · [Anthropic](https://platform.claude.com/docs/en/api/openai-sdk) · [DeepSeek](https://api-docs.deepseek.com/api/create-chat-completion/) · [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server)

### Configure models in `.env`

```dotenv
MIA_FAST_PROVIDER=openai
MIA_FAST_MODEL=gpt-4.1-mini
MIA_STRONG_PROVIDER=gemini
MIA_STRONG_MODEL=gemini-3.1-flash-lite
MIA_STRONG_REASONING_EFFORT=minimal
```

Set the corresponding provider API keys in the same file and run `mia-router-brain check-config`. No `router.toml` is required. For model settings, exported environment variables take precedence over `.env`, which takes precedence over the selected TOML or bundled defaults. Use `--env-file path/to/.env` to select a different file.

Each `MIA_FAST_` and `MIA_STRONG_` prefix also supports `BASE_URL`, `API_KEY_ENV`, `REASONING_EFFORT`, `MAX_COMPLETION_TOKENS`, `INPUT_USD_PER_MILLION`, and `OUTPUT_USD_PER_MILLION`. Changing the provider, endpoint, or model in the environment clears inherited prices. Set both rate overrides to enable cost estimates for that selection. A provider switch starts with its default endpoint and credential. If you override `BASE_URL`, set the matching `API_KEY_ENV` too. An empty `REASONING_EFFORT` override clears the TOML setting.

## Connect to MeetStream

### Public media bridge

`mia-router-brain serve` uses the pinned [Universal Agent Adapter](https://github.com/meetstream-ai/universal-agent-adapter) for meeting admission, speech, interruption and turn IDs. Point an HTTPS tunnel at the loopback listener and use a dedicated test meeting. The bridge uses Deepgram for incoming speech by default and OpenAI for output.

```bash
mia-router-brain serve --port 8097 --public-url https://YOUR-TUNNEL
```

For the default bridge configuration, set `MEETSTREAM_API_KEY`, `OPENAI_API_KEY`, `DEEPGRAM_API_KEY`, and a random `ADAPTER_API_KEY` of at least 32 characters in the environment or env file. Use the management key from a private shell to create the bridge session. The response contains a private session token.

```bash
curl --fail-with-body -sS http://127.0.0.1:8097/v1/sessions \
  -H "Authorization: Bearer ${ADAPTER_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"meeting_link":"https://meet.google.com/qhv-rnzw-ktp"}'
```

Admit the bot and say: “Hey Mia, Orion launches Friday at 10 AM UTC after QA signoff. When is the launch?” Then ask: “For that project, check the rollout registry and recommend a rollout sequence.” Use “Hey Mia” again after the 45-second follow-up window. Watch `runs/bridge-routes.jsonl` for route decisions. The bridge sends voice and an accompanying chat message. Answers that exceed the Adapter's speech queue are rejected before any speech is queued. Change bridge models with the routing policy and restart the service. Stop the session with `POST /v1/sessions/{session_id}/stop` or stop the server to clean up bots it created. [MeetStream bridge architecture](https://docs.meetstream.ai/guides/websockets/bridge-server-architecture)

### Owner-managed MIA speech pipeline

Use the `mia_router.wiring.configured_router` async context manager and `attach_mia` in a backend that already handles finalized transcripts and speech. Pass the existing per-meeting `SessionContext`, shared `ToolExecutor`, and delivery, queue-clear and pending-playback callbacks. Submit finalized inputs with `host.accept(Turn(...))`, call `host.interrupt()` on barge-in, and call `host.close()` at meeting end. Consume `assistant.text.delta` for speech and use `assistant.message.completed` for metadata. Recheck the callback's `active()` guard immediately before media submission. The public docs label hosted `local_agent` support as coming soon. [Adapter owner integration](https://github.com/meetstream-ai/universal-agent-adapter/blob/addd177184eb2b2b709e01e2e1cdce5e91042a1a/docs/native-mia.md) · [MeetStream custom-agent status](https://docs.meetstream.ai/guides/features/mia-screen-sharing-and-custom-agents)

## Verification

```bash
python -m pytest -q
ruff check .
ruff format --check .
MIA_ROUTER_LIVE_TEST_ENV=.env python -m pytest -q tests/test_bridge.py
```

The opt-in test sends finalized transcripts into the Adapter bridge and checks the real TTS PCM on its WebSocket. Platform playback and microphone capture are separate from the loopback test. See [verification results](docs/verification.md) and [design](docs/design.md).

To exercise speech input as well on a Mac, make a synthetic fixture and opt into the Deepgram loopback test.

```bash
mkdir -p runs
say -v Samantha -o runs/stt-input.aiff \
  'Hey Mia. Orion launches Friday at ten A M U T C. When does Orion launch?'
afconvert -f WAVE -d LEI16@48000 -c 1 runs/stt-input.aiff runs/stt-input.wav
MIA_ROUTER_LIVE_TEST_ENV=.env MIA_ROUTER_LIVE_PCM=runs/stt-input.wav \
  python -m pytest -q tests/test_live_audio.py
```

The tests can save JSON evidence to paths supplied in `MIA_ROUTER_BRIDGE_EVIDENCE` and `MIA_ROUTER_STT_EVIDENCE`.

### Live Google Meet acceptance test

Use a fresh Google Meet call with your camera and microphone off. The test uses synthetic questions and admits three MeetStream bots. It verifies the fast and strong models selected in `.env`, shared meeting context, and one spoken fallback after a simulated timeout. The strong case uses a registry lookup for tool-capable models. When `MIA_STRONG_PROVIDER=hermes`, it uses a multi-step question grounded in facts from the first turn.

1. From the repository root, install the test extra in your virtual environment with `python -m pip install -e '.[live-meet]'`. The first run may download Whisper model weights.
2. Start an HTTPS tunnel with WebSocket support to `http://127.0.0.1:8098` and keep it running for the test. For example, with Cloudflare Tunnel installed, run `cloudflared tunnel --url http://127.0.0.1:8098`.
3. Copy `.env.example` to `.env` if needed. Fill in `DEEPGRAM_API_KEY`, `MEETSTREAM_API_KEY`, and the [credentials for your selected models](#configure-models-in-env). Add your fast and strong provider and model names, plus your tunnel and meeting URLs. Here is an OpenAI and Gemini example.

   ```dotenv
   PUBLIC_BASE_URL=https://your-tunnel.example.com
   MIA_MEET_TEST_URL=https://meet.google.com/qhv-rnzw-ktp
   MIA_FAST_PROVIDER=openai
   MIA_FAST_MODEL=gpt-4.1-mini
   MIA_STRONG_PROVIDER=gemini
   MIA_STRONG_MODEL=gemini-3.1-flash-lite
   MIA_STRONG_REASONING_EFFORT=minimal
   MIA_STRONG_MAX_COMPLETION_TOKENS=800
   ```

4. Run `python scripts/live_google_meet.py`. When prompted, admit **Adapter SDK Test**, **Router QA Speaker and Listener**, and **Router QA Independent Listener**. The second bot supplies the prompts and the third records the room audio. The harness confirms the independent listener can hear the router and the speaker can reach transcription before sending the scored prompts. Leave the call open until the test finishes. Stop the tunnel afterward.

The script reads the meeting, tunnel and model settings from `.env` and uses the bundled routing policy. Speech synthesis uses OpenAI when its key is in `.env` and Deepgram otherwise. Set `MIA_MEET_TEST_SPEECH_PROVIDER=deepgram` to explicitly use Deepgram speech with any provider pair. A Hermes Agent route uses the configured gateway and its bearer token. Keep its toolsets and memory disabled in a dedicated profile as described above. The bundled deadlines are 3.2 seconds for fast and 6.5 seconds for strong. Use `MIA_MEET_TEST_FAST_TIMEOUT_MS` or `MIA_MEET_TEST_STRONG_TIMEOUT_MS` to change them for the test. The simulated timeout exercises the configured strong deadline. If you change the loopback port, set `MIA_MEET_TEST_PORT` in `.env` and point the tunnel at that port. The script generates a one-run bridge key and tries to remove all three bots on exit. If departure is unconfirmed, end the test meeting from Meet.

A successful run exits with code 0. The ignored `runs/google-meet-*/` directory holds a report, route traces, and the three WAVs containing only router-attributed audio received by the independent listener after each answer was selected. The report includes router latency, estimated model cost, the received transcripts, and fallback word timestamps. The script requests live audio streaming with bot audio and video recording disabled. It transcribes the saved WAVs locally with Whisper. MeetStream streams audio during the call, Deepgram transcribes incoming speech, and the chosen speech provider synthesizes the spoken replies. GitHub CI runs the offline checks without live credentials or meeting artifacts. [MeetStream bot media settings](https://docs.meetstream.ai/api-reference/api-endpoints/bot-endpoints/create-bot)

## License

[MIT](LICENSE)
