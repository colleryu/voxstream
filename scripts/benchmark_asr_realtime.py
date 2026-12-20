#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import json
import math
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    chunk_ms: int
    decode_interval_ms: int
    silence_duration_ms: int
    prefix_padding_ms: int


@dataclass(frozen=True, slots=True)
class Observation:
    event_type: str
    at: float
    payload: dict[str, Any]


def load_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Input WAV must be mono PCM16")
        source_rate = source.getframerate()
        pcm = source.readframes(source.getnframes())

    if source_rate == 16_000:
        return pcm
    converted, _ = audioop.ratecv(pcm, 2, 1, source_rate, 16_000, None)
    return converted


def repeat_audio(pcm: bytes, repeat: int, gap_ms: int) -> bytes:
    if repeat <= 1:
        return pcm
    gap = b"\x00\x00" * (gap_ms * 16)
    return gap.join(pcm for _ in range(repeat))


async def wait_for_event(
    websocket: Any,
    event_type: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    async with asyncio.timeout(timeout):
        while True:
            raw = await websocket.recv()
            event = json.loads(raw)
            if event.get("type") == event_type:
                return event


async def run_scenario(
    *,
    url: str,
    model: str,
    language: str,
    pcm: bytes,
    scenario: Scenario,
    tail_ms: int,
    timeout: float,
    fast: bool,
) -> dict[str, Any]:
    async with connect(
        f"{url}?intent=transcription",
        proxy=None,
        open_timeout=10,
        max_size=16 * 1024 * 1024,
    ) as websocket:
        created = await wait_for_event(
            websocket,
            "session.created",
            timeout=10,
        )
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "language": language,
                        "decode_interval_ms": scenario.decode_interval_ms,
                        "input_audio_format": "pcm16",
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": scenario.prefix_padding_ms,
                            "silence_duration_ms": scenario.silence_duration_ms,
                        },
                    },
                }
            )
        )
        await wait_for_event(websocket, "session.updated", timeout=10)

        chunk_bytes = max(2, scenario.chunk_ms * 16) * 2
        chunks = [
            pcm[offset : offset + chunk_bytes]
            for offset in range(0, len(pcm), chunk_bytes)
        ]
        tail = b"\x00\x00" * (tail_ms * 16)
        chunks.extend(
            tail[offset : offset + chunk_bytes]
            for offset in range(0, len(tail), chunk_bytes)
        )

        observations: list[Observation] = []
        first_partial: Observation | None = None
        first_final: Observation | None = None
        first_error: Observation | None = None
        speech_stopped: Observation | None = None
        stream_end = 0.0
        stop_event = asyncio.Event()

        async def receiver() -> None:
            nonlocal first_partial, first_final, first_error, speech_stopped
            while not stop_event.is_set():
                try:
                    raw = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                except TimeoutError:
                    continue
                except Exception:
                    break
                now = time.perf_counter()
                event = json.loads(raw)
                observation = Observation(
                    event_type=str(event.get("type", "")),
                    at=now,
                    payload=event,
                )
                observations.append(observation)
                if (
                    observation.event_type == "transcription.segment"
                    and not observation.payload.get("is_final")
                    and observation.payload.get("text")
                    and first_partial is None
                ):
                    first_partial = observation
                elif observation.event_type == "input_audio_buffer.speech_stopped":
                    speech_stopped = observation
                elif (
                    observation.event_type == "transcription.segment"
                    and observation.payload.get("is_final")
                    and observation.payload.get("text")
                    and first_final is None
                ):
                    first_final = observation
                    stop_event.set()
                elif observation.event_type == "error" and first_error is None:
                    first_error = observation
                    stop_event.set()

        receiver_task = asyncio.create_task(receiver())
        try:
            stream_start = time.perf_counter()
            deadline = stream_start
            for chunk in chunks:
                if stop_event.is_set():
                    break
                await websocket.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(chunk).decode("ascii"),
                        }
                    )
                )
                if not fast:
                    deadline += scenario.chunk_ms / 1000
                    delay = deadline - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
            stream_end = time.perf_counter()

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=timeout)
            except TimeoutError:
                pass
        finally:
            stop_event.set()
            receiver_task.cancel()
            await asyncio.gather(receiver_task, return_exceptions=True)

        final_at = first_final.at if first_final else None
        speech_stopped_at = speech_stopped.at if speech_stopped else None
        return {
            "scenario": scenario.name,
            "chunk_ms": scenario.chunk_ms,
            "decode_interval_ms": scenario.decode_interval_ms,
            "silence_duration_ms": scenario.silence_duration_ms,
            "session_model": created.get("session", {}).get("model"),
            "first_partial_ms": (
                round((first_partial.at - stream_start) * 1000, 1)
                if first_partial
                else None
            ),
            "speech_stopped_to_final_ms": (
                round((final_at - speech_stopped_at) * 1000, 1)
                if final_at and speech_stopped_at
                else None
            ),
            "stream_end_to_final_ms": (
                round((final_at - stream_end) * 1000, 1)
                if final_at
                else None
            ),
            "final_text": (
                first_final.payload.get("text") if first_final else None
            ),
            "event_counts": {
                event_type: sum(
                    1
                    for observation in observations
                    if observation.event_type == event_type
                )
                for event_type in sorted(
                    {observation.event_type for observation in observations}
                )
            },
            "error": first_error.payload if first_error else None,
        }


def default_scenarios() -> list[Scenario]:
    return [
        Scenario("baseline", 40, 200, 500, 200),
        Scenario("baseline_warm", 40, 200, 500, 200),
        Scenario("chunk_20ms", 20, 200, 500, 200),
        Scenario("chunk_80ms", 80, 200, 500, 200),
        Scenario("decode_200ms", 40, 200, 500, 200),
        Scenario("decode_600ms", 40, 600, 500, 200),
        Scenario("vad_300ms", 40, 200, 300, 200),
        Scenario("vad_700ms", 40, 200, 700, 200),
    ]


async def run(args: argparse.Namespace) -> None:
    base_pcm = load_pcm16_16k(Path(args.audio))
    pcm = repeat_audio(base_pcm, args.repeat, args.repeat_gap_ms)
    scenarios = (
        default_scenarios()
        if args.matrix
        else [
            Scenario(
                args.name,
                args.chunk_ms,
                args.decode_interval_ms,
                args.silence_duration_ms,
                args.prefix_padding_ms,
            )
        ]
    )
    base_url = args.url.rstrip("/")
    if base_url.startswith("http://"):
        base_url = "ws://" + base_url.removeprefix("http://")
    elif base_url.startswith("https://"):
        base_url = "wss://" + base_url.removeprefix("https://")
    url = base_url + "/v1/realtime"
    print(
        json.dumps(
            {
                "audio_seconds": round(len(pcm) / 2 / 16_000, 3),
                "fast": args.fast,
                "url": url,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    for scenario in scenarios:
        result = await run_scenario(
            url=url,
            model=args.model,
            language=args.language,
            pcm=pcm,
            scenario=scenario,
            tail_ms=args.tail_ms,
            timeout=args.timeout,
            fast=args.fast,
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--audio", default="/tmp/voxstream-tts-test.wav")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--repeat-gap-ms", type=int, default=0)
    parser.add_argument("--tail-ms", type=int, default=1_000)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--name", default="custom")
    parser.add_argument("--chunk-ms", type=int, default=40)
    parser.add_argument("--decode-interval-ms", type=int, default=200)
    parser.add_argument("--silence-duration-ms", type=int, default=500)
    parser.add_argument("--prefix-padding-ms", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
