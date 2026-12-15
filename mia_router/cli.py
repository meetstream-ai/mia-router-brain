"""Command-line demo and bridge entry points."""

import argparse
import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv

from .config import DEFAULT_POLICY_PATH, LOCAL_POLICY_PATH, load_policy
from .evaluation import run_evaluation
from .wiring import configured_router, jsonl_recorder, public_bridge


async def run(args):
    config_path = args.config
    if config_path is None and LOCAL_POLICY_PATH.exists():
        config_path = LOCAL_POLICY_PATH
    policy = load_policy(config_path, model_env=os.environ)

    if args.command == "check-config":
        async with configured_router(policy, lambda trace: None):
            print(f"Config: {(config_path or DEFAULT_POLICY_PATH).resolve()}")
            print(f"Fast: {policy.fast.provider}/{policy.fast.name}")
            print(f"Strong: {policy.strong.provider}/{policy.strong.name}")
        return 0
    if args.command == "demo":
        directory = args.output or Path("runs") / datetime.now(timezone.utc).strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        success = await run_evaluation(policy, directory, audio=args.audio)
        print(f"Evidence saved to {directory.resolve()}")
        return 0 if success else 1

    public_url = args.public_url or os.getenv("PUBLIC_BASE_URL")
    if not public_url:
        raise ValueError("Set PUBLIC_BASE_URL or pass --public-url")
    if args.transcript_source == "deepgram" and not os.getenv("DEEPGRAM_API_KEY"):
        raise ValueError(
            "Set DEEPGRAM_API_KEY or select --transcript-source meetstream"
        )
    speech_key = {"openai": "OPENAI_API_KEY", "deepgram": "DEEPGRAM_API_KEY"}[
        args.speech_provider
    ]
    if not (os.getenv("SPEECH_API_KEY") or os.getenv(speech_key)):
        raise ValueError(f"Set {speech_key} for speech synthesis")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    async with configured_router(policy, jsonl_recorder(args.metrics)) as adapter:
        app = public_bridge(
            adapter,
            public_url=public_url,
            ledger=args.ledger,
            transcript_source=args.transcript_source,
            speech_provider=args.speech_provider,
        )
        server = uvicorn.Server(
            # WebSocket handshake INFO logs include the private callback URL.
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=args.port,
                access_log=False,
                log_level="warning",
            )
        )
        await server.serve()
        return 0


def main():
    parser = argparse.ArgumentParser(prog="mia-router-brain", description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="Use this policy instead of router.toml or the bundled defaults",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    setup = subparsers.add_parser(
        "init-config", help="Create an editable router.toml from the bundled defaults"
    )
    setup.add_argument("--output", type=Path, default=LOCAL_POLICY_PATH)
    subparsers.add_parser(
        "check-config", help="Validate local configuration and credential availability"
    )
    demo = subparsers.add_parser(
        "demo", help="Run the 5-case synthetic meeting with real models"
    )
    demo.add_argument(
        "--audio",
        action="store_true",
        help="Save a real TTS WAV for each committed response",
    )
    demo.add_argument("--output", type=Path, help="New directory for audio and metrics")
    bridge = subparsers.add_parser(
        "serve", help="Run the Universal Agent Adapter media bridge on loopback"
    )
    bridge.add_argument("--port", type=int, default=8097)
    bridge.add_argument(
        "--public-url", help="Public HTTPS origin for MeetStream callbacks"
    )
    bridge.add_argument(
        "--transcript-source", choices=["deepgram", "meetstream"], default="deepgram"
    )
    bridge.add_argument(
        "--speech-provider", choices=["openai", "deepgram"], default="openai"
    )
    bridge.add_argument("--ledger", type=Path, default=Path("runs/bridge.sqlite"))
    bridge.add_argument(
        "--metrics", type=Path, default=Path("runs/bridge-routes.jsonl")
    )
    args = parser.parse_args()
    try:
        if args.command == "init-config":
            with args.output.open("xb") as destination:
                destination.write(DEFAULT_POLICY_PATH.read_bytes())
            print(
                f"Created {args.output.resolve()}. Edit the [fast] and [strong] sections."
            )
            return
        load_dotenv(args.env_file, override=False)
        raise SystemExit(asyncio.run(run(args)))
    except FileExistsError as exc:
        if args.command == "init-config":
            parser.exit(
                1,
                f"mia-router-brain: {args.output} already exists. Edit it or choose --output.\n",
            )
        parser.exit(1, f"mia-router-brain: {exc}\n")
    except (ValueError, OSError, httpx.HTTPError, TimeoutError) as exc:
        parser.exit(1, f"mia-router-brain: {exc}\n")


if __name__ == "__main__":
    main()
