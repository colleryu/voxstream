#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import secrets
import time
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure LLM tool-call and TTS streaming phases through "
            "VoxStream /api/chat/stream."
        )
    )
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument("--text", default="你好，用一句话介绍一下你自己。")
    text_group.add_argument(
        "--prompt-template",
        help=(
            "Format a fresh user prompt for each request; {nonce} is replaced "
            "with an uppercase random token to avoid TTS prefix-cache reuse."
        ),
    )
    parser.add_argument("--name", default="agent-stream")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--save-pcm", type=Path)
    return parser.parse_args()


async def run_once(
    client: httpx.AsyncClient,
    *,
    url: str,
    text: str,
    name: str,
) -> tuple[dict[str, Any], bytes]:
    payload = {"messages": [{"role": "user", "content": text}]}
    started = time.perf_counter()
    headers_at: float | None = None
    event_times: dict[str, float] = {}
    audio_parts: list[bytes] = []
    reply_text: str | None = None
    tool_arguments: dict[str, Any] | None = None
    audio_start_streaming: bool | None = None
    audio_start_segment_count: int | None = None
    complete = False
    error: dict[str, Any] | None = None

    async with client.stream(
        "POST",
        url.rstrip("/") + "/api/chat/stream",
        json=payload,
    ) as response:
        response.raise_for_status()
        headers_at = time.perf_counter()
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            now = time.perf_counter()
            event = json.loads(line)
            event_type = str(event.get("type", ""))
            event_times.setdefault(event_type, now)

            if event_type == "tool_call":
                arguments = event.get("arguments")
                if isinstance(arguments, dict):
                    tool_arguments = arguments
                    value = arguments.get("text")
                    if isinstance(value, str):
                        reply_text = value
            elif event_type == "audio":
                data = event.get("data")
                if isinstance(data, str):
                    audio_parts.append(base64.b64decode(data))
            elif event_type == "audio_start":
                streaming = event.get("streaming")
                if isinstance(streaming, bool):
                    audio_start_streaming = streaming
                segment_count = event.get("segment_count")
                if isinstance(segment_count, int):
                    audio_start_segment_count = segment_count
            elif event_type == "error":
                error = event
            elif event_type == "done" and error is None and audio_parts:
                complete = True

    finished = time.perf_counter()

    def elapsed_ms(event_type: str) -> float | None:
        timestamp = event_times.get(event_type)
        if timestamp is None:
            return None
        return round((timestamp - started) * 1000, 1)

    def interval_ms(start_type: str, end_type: str) -> float | None:
        start_time = event_times.get(start_type)
        end_time = event_times.get(end_type)
        if start_time is None or end_time is None:
            return None
        return round((end_time - start_time) * 1000, 1)

    audio = b"".join(audio_parts)
    audio_seconds = round(len(audio) / 2 / 24_000, 3)
    result = {
        "scenario": name,
        "url": url,
        "complete": complete,
        "user_prompt": text,
        "response_headers_ms": (
            round((headers_at - started) * 1000, 1) if headers_at else None
        ),
        "turn_start_ms": elapsed_ms("turn_start"),
        "tool_call_start_ms": elapsed_ms("tool_call_start"),
        "tool_call_ms": elapsed_ms("tool_call"),
        "audio_start_ms": elapsed_ms("audio_start"),
        "audio_end_ms": elapsed_ms("audio_end"),
        "done_ms": elapsed_ms("done"),
        "audio_start_streaming": audio_start_streaming,
        "audio_start_segment_count": audio_start_segment_count,
        "tool_arguments_generation_ms": interval_ms(
            "tool_call_start",
            "tool_call",
        ),
        "tool_call_to_audio_start_ms": interval_ms(
            "tool_call",
            "audio_start",
        ),
        "tool_call_start_to_audio_start_ms": interval_ms(
            "tool_call_start",
            "audio_start",
        ),
        "audio_stream_seconds": round((finished - started), 3),
        "audio_seconds": audio_seconds,
        "audio_bytes": len(audio),
        "audio_chunks": len(audio_parts),
        "reply_text": reply_text,
        "tool_arguments": tool_arguments,
        "error": error,
    }
    return result, audio


async def run(args: argparse.Namespace) -> None:
    def next_prompt() -> str:
        if args.prompt_template is None:
            return args.text
        nonce = secrets.token_hex(3).upper()
        return args.prompt_template.format(nonce=nonce)

    timeout = httpx.Timeout(args.timeout, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        for index in range(args.warmup):
            result, _ = await run_once(
                client,
                url=args.url,
                text=next_prompt(),
                name=f"{args.name}-warmup-{index + 1}",
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)

        all_complete = True
        for index in range(args.repeat):
            suffix = f"-{index + 1}" if args.repeat > 1 else ""
            result, audio = await run_once(
                client,
                url=args.url,
                text=next_prompt(),
                name=f"{args.name}{suffix}",
            )
            all_complete = all_complete and result["complete"]
            if args.save_pcm is not None:
                save_path = args.save_pcm
                if args.repeat > 1:
                    save_path = save_path.with_name(
                        f"{save_path.stem}-{index + 1}{save_path.suffix}"
                    )
                save_path.write_bytes(audio)
                result["saved_pcm"] = str(save_path)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        raise SystemExit(0 if all_complete else 1)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
