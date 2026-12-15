# Design

Build a Universal Agent Adapter runtime that receives a finalized turn, the shared history and an authorized tool executor. The host retains session lifecycle, interruption and speech delivery.

A rule-based preflight adds no model call to the routine path and can send known hard turns straight to the stronger model. An LLM classifier adds latency to every turn. Routing entirely by rules misses ambiguous follow-ups. The reference uses rules followed by an explicit insufficient-context result from the fast model when needed.

Allow at most one escalation and enforce both per-agent and whole-turn budgets. The runtime emits one final text event after selecting the answer or fallback. The test suite exercises the host with a fake model transport and checks that interrupted or duplicate turns cannot submit a second answer. Live evaluation uses synthetic meeting content, real models, known answer facts and a forced deadline. The public bridge reuses the same runtime, and the owner integration reuses the SDK's finalized-turn and speech callbacks.

## Implementation and checks

1. Validate the TOML policy and use the Adapter host to test route priority, context sharing, cancellation, deduplication and the shared deadline.
2. Share an HTTP client across routes with the same provider, endpoint and credential. Use structured answers and the Adapter tool executor. Record reported token counts and how many requests have unknown usage without meeting text.
3. Wire the owner-managed callback and public bridge. Run a provider-backed five-case evaluation, confirm audio payloads on the bridge, and test Deepgram with synthetic 48 kHz input.
4. Verify the wheel includes the default policy, run the automated suite and retain evidence in the local run directory.

The reference uses the public bridge described by MeetStream and the in-process adapter boundary for a MIA owner who controls speech. [MeetStream voice architecture](https://meetstream.ai/blog/real-time-audio-streaming-meetings/) · [Adapter architecture](https://github.com/meetstream-ai/universal-agent-adapter/blob/addd177184eb2b2b709e01e2e1cdce5e91042a1a/docs/architecture.md)
