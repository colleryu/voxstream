#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import statistics
import time
from pathlib import Path

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure first-audio latency and RTF for Qwen3-TTS streaming PCM."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    )
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument(
        "--text",
        default="今天天气很好，我们一起去公园散步吧。",
    )
    text_group.add_argument(
        "--text-template",
        help=(
            "Format a fresh text for each request; {nonce} is replaced with an "
            "uppercase random token to avoid exact TTS prefix-cache hits."
        ),
    )
    parser.add_argument("--voice", default="Ryan")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--name", default="tts")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--save-pcm", type=Path)
    return parser.parse_args()


async def run_once(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    *,
    scenario: str,
    text: str,
) -> None:
    payload = {
        "model": args.model,
        "input": text,
        "voice": args.voice,
        "language": args.language,
        "response_format": "pcm",
        "stream": True,
        "stream_format": "audio",
    }
    chunks: list[bytes] = []
    chunk_times: list[float] = []
    started = time.perf_counter()
    first_audio_at: float | None = None
    sample_rate = 24_000

    async with client.stream(
        "POST",
        args.url.rstrip("/") + "/v1/audio/speech",
        json=payload,
    ) as response:
        response.raise_for_status()
        sample_rate = int(response.headers.get("X-Sample-Rate", "24000"))
        async for chunk in response.aiter_bytes(chunk_size=1920):
            if not chunk:
                continue
            now = time.perf_counter()
            if first_audio_at is None:
                first_audio_at = now
            chunks.append(chunk)
            chunk_times.append(now)

    finished = time.perf_counter()
    pcm = b"".join(chunks)
    audio_seconds = len(pcm) / (sample_rate * 2)
    total_seconds = finished - started
    intervals_ms = [
        round((later - earlier) * 1000, 1)
        for earlier, later in zip(chunk_times, chunk_times[1:])
    ]
    result = {
        "scenario": scenario,
        "text": text,
        "sample_rate": sample_rate,
        "chunks": len(chunks),
        "audio_bytes": len(pcm),
        "audio_seconds": round(audio_seconds, 3),
        "ttfa_ms": (
            round((first_audio_at - started) * 1000, 1)
            if first_audio_at is not None
            else None
        ),
        "total_seconds": round(total_seconds, 3),
        "rtf": round(total_seconds / audio_seconds, 3) if audio_seconds else None,
        "chunk_interval_median_ms": (
            statistics.median(intervals_ms) if intervals_ms else None
        ),
        "chunk_interval_max_ms": max(intervals_ms) if intervals_ms else None,
    }
    if args.save_pcm is not None:
        args.save_pcm.write_bytes(pcm)
        result["saved_pcm"] = str(args.save_pcm)
    print(json.dumps(result, ensure_ascii=False), flush=True)


async def run(args: argparse.Namespace) -> None:
    def next_text() -> str:
        if args.text_template is None:
            return args.text
        nonce = secrets.token_hex(3).upper()
        return args.text_template.format(nonce=nonce)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout, connect=5.0),
        trust_env=False,
    ) as client:
        for index in range(args.warmup):
            await run_once(
                client,
                args,
                scenario=f"{args.name}-warmup-{index + 1}",
                text=next_text(),
            )
        for index in range(args.repeat):
            suffix = f"-{index + 1}" if args.repeat > 1 else ""
            await run_once(
                client,
                args,
                scenario=f"{args.name}{suffix}",
                text=next_text(),
            )


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
