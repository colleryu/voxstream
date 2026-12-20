#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import io
import json
import wave
from pathlib import Path

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wrap mono PCM16 files as WAV and compare their Qwen3-ASR transcripts."
    )
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--url", default="http://asr:8001")
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--sample-rate", type=int, default=24_000)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def pcm_to_wav(pcm: bytes, *, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return output.getvalue()


async def run(args: argparse.Namespace) -> None:
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout, connect=5.0),
        trust_env=False,
    ) as client:
        for path in args.paths:
            wav = pcm_to_wav(path.read_bytes(), sample_rate=args.sample_rate)
            response = await client.post(
                args.url.rstrip("/") + "/v1/audio/transcriptions",
                data={
                    "model": args.model,
                    "language": args.language,
                    "response_format": "json",
                },
                files={"file": (f"{path.stem}.wav", wav, "audio/wav")},
            )
            response.raise_for_status()
            payload = response.json()
            print(
                json.dumps(
                    {
                        "path": str(path),
                        "text": payload.get("text"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
