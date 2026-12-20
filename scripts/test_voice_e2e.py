#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect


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


def websocket_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.startswith("http://"):
        return "ws://" + base_url.removeprefix("http://") + "/api/voice/stream"
    if base_url.startswith("https://"):
        return "wss://" + base_url.removeprefix("https://") + "/api/voice/stream"
    if base_url.startswith(("ws://", "wss://")):
        return base_url
    raise ValueError("URL must use http(s) or ws(s)")


async def receive_event(
    websocket: Any,
    expected_type: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    async with asyncio.timeout(timeout):
        while True:
            raw = await websocket.recv()
            if isinstance(raw, bytes):
                continue
            event = json.loads(raw)
            if event.get("type") == expected_type:
                return event
            if event.get("type") == "error":
                raise RuntimeError(json.dumps(event, ensure_ascii=False))


async def run(args: argparse.Namespace) -> dict[str, Any]:
    pcm = load_pcm16_16k(Path(args.audio))
    url = websocket_url(args.url)
    chunk_samples = max(1, args.chunk_ms * 16)
    chunk_bytes = chunk_samples * 2
    tail = b"\x00\x00" * (args.tail_ms * 16)
    input_chunks = [
        pcm[offset : offset + chunk_bytes]
        for offset in range(0, len(pcm), chunk_bytes)
    ]
    input_chunks.extend(
        tail[offset : offset + chunk_bytes]
        for offset in range(0, len(tail), chunk_bytes)
    )

    observations: list[Observation] = []
    responses: int = 0
    first_partial: Observation | None = None
    speech_stopped: Observation | None = None
    asr_final: Observation | None = None
    tool_call_start: Observation | None = None
    tool_call: Observation | None = None
    audio_start: Observation | None = None
    audio_end: Observation | None = None
    done: Observation | None = None
    first_error: Observation | None = None
    asr_final_seen = asyncio.Event()
    turn_done = asyncio.Event()
    audio_parts: list[bytes] = []
    stream_started = 0.0
    stream_finished = 0.0

    async with connect(
        url,
        proxy=None,
        open_timeout=10,
        max_size=16 * 1024 * 1024,
    ) as websocket:
        ready = await receive_event(websocket, "voice_ready", timeout=15)
        await websocket.send(
            json.dumps(
                {
                    "type": "session.init",
                    "history": [],
                },
                ensure_ascii=False,
            )
        )
        await receive_event(websocket, "session.initialized", timeout=15)

        async def receiver() -> None:
            nonlocal responses
            nonlocal first_partial, speech_stopped, asr_final
            nonlocal tool_call_start, tool_call, audio_start, audio_end
            nonlocal done, first_error
            while True:
                try:
                    raw = await websocket.recv()
                except Exception:
                    break
                if isinstance(raw, bytes):
                    continue
                now = time.perf_counter()
                event = json.loads(raw)
                observation = Observation(
                    event_type=str(event.get("type", "")),
                    at=now,
                    payload=event,
                )
                observations.append(observation)
                event_type = observation.event_type

                if (
                    event_type == "asr_partial"
                    and observation.payload.get("text")
                    and first_partial is None
                ):
                    first_partial = observation
                elif event_type == "voice_speech_stopped" and speech_stopped is None:
                    speech_stopped = observation
                elif event_type == "asr_final" and asr_final is None:
                    asr_final = observation
                    asr_final_seen.set()
                elif event_type == "tool_call_start" and tool_call_start is None:
                    tool_call_start = observation
                elif event_type == "tool_call" and tool_call is None:
                    tool_call = observation
                elif event_type == "audio_start" and audio_start is None:
                    audio_start = observation
                elif event_type == "audio":
                    data = observation.payload.get("data")
                    if isinstance(data, str):
                        audio_parts.append(base64.b64decode(data))
                        responses += 1
                elif event_type == "audio_end":
                    audio_end = observation
                elif event_type == "done" and done is None:
                    done = observation
                    turn_done.set()
                    break
                elif event_type == "error" and first_error is None:
                    first_error = observation
                    turn_done.set()
                    break

        receiver_task = asyncio.create_task(receiver(), name="voice-e2e-receiver")
        try:
            stream_started = time.perf_counter()
            deadline = stream_started
            for chunk in input_chunks:
                if asr_final_seen.is_set():
                    break
                await websocket.send(chunk)
                if not args.fast:
                    deadline += args.chunk_ms / 1000
                    delay = deadline - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
            stream_finished = time.perf_counter()

            try:
                await asyncio.wait_for(turn_done.wait(), timeout=args.timeout)
            except TimeoutError:
                pass
        finally:
            receiver_task.cancel()
            await asyncio.gather(receiver_task, return_exceptions=True)

    audio_bytes = b"".join(audio_parts)
    if args.save_pcm is not None:
        args.save_pcm.write_bytes(audio_bytes)

    def elapsed_ms(start: Observation | None, end: Observation | None) -> float | None:
        if start is None or end is None:
            return None
        return round((end.at - start.at) * 1000, 1)

    return {
        "scenario": args.name,
        "url": url,
        "model": ready.get("model"),
        "input_audio_seconds": round(len(pcm) / 2 / 16_000, 3),
        "fast": args.fast,
        "first_partial_ms": (
            round((first_partial.at - stream_started) * 1000, 1)
            if first_partial
            else None
        ),
        "stream_end_to_asr_final_ms": (
            round((asr_final.at - stream_finished) * 1000, 1)
            if asr_final
            else None
        ),
        "speech_stopped_to_asr_final_ms": elapsed_ms(speech_stopped, asr_final),
        "asr_final_to_tool_call_start_ms": elapsed_ms(asr_final, tool_call_start),
        "asr_final_to_tool_call_ms": elapsed_ms(asr_final, tool_call),
        "asr_final_to_audio_start_ms": elapsed_ms(asr_final, audio_start),
        "audio_start_to_audio_end_ms": elapsed_ms(audio_start, audio_end),
        "asr_final_to_done_ms": elapsed_ms(asr_final, done),
        "asr_text": asr_final.payload.get("text") if asr_final else None,
        "tool_name": tool_call.payload.get("name") if tool_call else None,
        "reply_text": (
            tool_call.payload.get("arguments", {}).get("text")
            if tool_call
            else None
        ),
        "audio_chunks": responses,
        "audio_bytes": len(audio_bytes),
        "audio_seconds": round(len(audio_bytes) / 2 / 24_000, 3),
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
        "complete": bool(
            asr_final
            and tool_call
            and tool_call.payload.get("name") == "speak_reply"
            and audio_start
            and audio_end
            and audio_bytes
            and done
            and first_error is None
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay a WAV through VoxStream as PCM16 and validate "
            "ASR -> Agent -> speak_reply -> TTS end to end."
        )
    )
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--audio", type=Path, default=Path("offline_tts_output.wav"))
    parser.add_argument("--name", default="voice-e2e")
    parser.add_argument("--chunk-ms", type=int, default=40)
    parser.add_argument("--tail-ms", type=int, default=1_200)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--save-pcm", type=Path)
    parser.add_argument("--fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    result = asyncio.run(run(parse_args()))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
