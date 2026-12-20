#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import time
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from voxstream.agent import SYSTEM_PROMPT, build_speech_tool
from voxstream.config import Settings, load_settings
from voxstream.speech import QwenTTSService, TTSError
from voxstream.tool_arguments import StreamingToolArguments


@dataclass(slots=True)
class StreamingRun:
    started: float
    first_tool_delta_at: float | None = None
    first_argument_at: float | None = None
    last_argument_at: float | None = None
    first_segment_released_at: float | None = None
    full_text_at: float | None = None
    stream_first_audio_at: float | None = None
    stream_finished_at: float | None = None
    segment_release_times: list[float] = field(default_factory=list)
    segment_start_times: list[float] = field(default_factory=list)
    segment_first_audio: list[float] = field(default_factory=list)
    segment_texts: list[str] = field(default_factory=list)
    segment_bytes: list[int] = field(default_factory=list)
    audio_bytes: int = 0
    pcm_parts: list[bytes] = field(default_factory=list)
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare buffered speak_reply TTS with first-segment streaming and "
            "coalesced follow-up segments using the same LLM response."
        )
    )
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument("--text", default="你好，用一句话介绍一下你自己。")
    text_group.add_argument(
        "--prompt-template",
        help=(
            "Format a fresh user prompt for each request; {nonce} is replaced "
            "with an uppercase random token to avoid TTS prefix-cache reuse."
        ),
    )
    parser.add_argument("--name", default="stream-pipeline")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--min-segment-chars", type=int, default=12)
    parser.add_argument("--min-soft-chars", type=int, default=12)
    parser.add_argument("--max-segment-chars", type=int, default=120)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--save-pcm-dir", type=Path)
    return parser.parse_args()


async def measure_buffered_ttfa(
    tts_service: QwenTTSService,
    *,
    text: str,
    voice: str,
    language: str,
) -> tuple[float, int, bytes]:
    started = time.perf_counter()
    first_audio_at: float | None = None
    total_bytes = 0
    pcm_parts: list[bytes] = []
    async for chunk in tts_service.stream(
        text=text,
        voice=voice,
        language=language,
    ):
        if first_audio_at is None:
            first_audio_at = time.perf_counter()
        total_bytes += len(chunk)
        pcm_parts.append(chunk)
    if first_audio_at is None:
        raise TTSError("Buffered TTS returned no audio")
    return first_audio_at - started, total_bytes, b"".join(pcm_parts)


def pcm_stats(
    pcm: bytes,
    *,
    sample_rate: int = 24_000,
) -> dict[str, float | int | None]:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    samples = array("h")
    samples.frombytes(pcm)
    if not samples:
        return {
            "audio_seconds": 0.0,
            "first_active_ms": None,
            "active_end_ms": None,
            "trailing_silence_ms": None,
        }

    window = max(1, sample_rate // 50)
    threshold = 300.0
    active_windows: list[int] = []
    active_flags: list[bool] = []
    for start in range(0, len(samples), window):
        block = samples[start : start + window]
        rms = math.sqrt(sum(sample * sample for sample in block) / len(block))
        if rms >= threshold:
            active_windows.append(start)
            active_flags.append(True)
        else:
            active_flags.append(False)

    audio_ms = len(samples) * 1000.0 / sample_rate
    if not active_windows:
        return {
            "audio_seconds": round(audio_ms / 1000.0, 3),
            "first_active_ms": None,
            "active_end_ms": None,
            "trailing_silence_ms": round(audio_ms, 1),
        }

    first_active_ms = active_windows[0] * 1000.0 / sample_rate
    first_active_window = active_windows[0] // window
    last_active_window = active_windows[-1] // window
    active_end = min(len(samples), active_windows[-1] + window)
    active_end_ms = active_end * 1000.0 / sample_rate
    max_internal_silence_windows = 0
    current_silence_windows = 0
    internal_silences: list[int] = []
    for active in active_flags[first_active_window : last_active_window + 1]:
        if active:
            if current_silence_windows:
                internal_silences.append(current_silence_windows)
                max_internal_silence_windows = max(
                    max_internal_silence_windows,
                    current_silence_windows,
                )
                current_silence_windows = 0
        else:
            current_silence_windows += 1
    window_ms = window * 1000.0 / sample_rate
    return {
        "audio_seconds": round(audio_ms / 1000.0, 3),
        "first_active_ms": round(first_active_ms, 1),
        "active_end_ms": round(active_end_ms, 1),
        "trailing_silence_ms": round(audio_ms - active_end_ms, 1),
        "internal_silence_ms": round(sum(internal_silences) * window_ms, 1),
        "internal_silence_ratio": round(
            sum(internal_silences) / max(1, len(active_flags[first_active_window:last_active_window])),
            3,
        ),
        "max_internal_silence_ms": round(
            max_internal_silence_windows * window_ms,
            1,
        ),
    }


async def run_streaming(
    client: AsyncOpenAI,
    tts_service: QwenTTSService,
    settings: Settings,
    *,
    text: str,
    min_segment_chars: int,
    min_soft_chars: int,
    max_segment_chars: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    result = StreamingRun(started=started)
    segment_queue: asyncio.Queue[tuple[float, str] | None] = asyncio.Queue()
    parser = StreamingToolArguments(
        min_segment_chars=min_segment_chars,
        min_soft_chars=min_soft_chars,
        max_segment_chars=max_segment_chars,
    )

    def enqueue_segment(segment: str) -> None:
        released_at = time.perf_counter()
        if result.first_segment_released_at is None:
            result.first_segment_released_at = released_at
        segment_queue.put_nowait((released_at, segment))

    async def tts_worker() -> None:
        while True:
            item = await segment_queue.get()
            if item is None:
                return
            released_at, segment = item
            result.segment_texts.append(segment)
            result.segment_release_times.append(released_at)
            segment_started = time.perf_counter()
            result.segment_start_times.append(segment_started)
            segment_first_at: float | None = None
            segment_bytes = 0
            try:
                async for chunk in tts_service.stream(
                    text=segment,
                    voice=settings.tts_default_voice,
                    language=settings.tts_default_language,
                ):
                    now = time.perf_counter()
                    if result.stream_first_audio_at is None:
                        result.stream_first_audio_at = now
                    if segment_first_at is None:
                        segment_first_at = now
                    result.audio_bytes += len(chunk)
                    segment_bytes += len(chunk)
                    result.pcm_parts.append(chunk)
            except TTSError as exc:
                result.error = str(exc)
                return
            finally:
                if segment_first_at is not None:
                    result.segment_first_audio.append(segment_first_at)
                result.segment_bytes.append(segment_bytes)
                segment_queue.task_done()

    worker_task = asyncio.create_task(tts_worker())
    stream = await client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        tools=[build_speech_tool()],
        tool_choice="auto",
        temperature=0.6,
        stream=True,
    )
    try:
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            for tool_delta in delta.tool_calls or []:
                if result.first_tool_delta_at is None:
                    result.first_tool_delta_at = time.perf_counter()
                function = tool_delta.function
                if function and function.arguments:
                    now = time.perf_counter()
                    if result.first_argument_at is None:
                        result.first_argument_at = now
                    result.last_argument_at = now
                    parser.feed(function.arguments)
                    for segment in parser.drain_segments():
                        enqueue_segment(segment)
    finally:
        await stream.close()

    result.full_text_at = time.perf_counter()
    parser.finish()
    for segment in parser.drain_segments():
        enqueue_segment(segment)
    await segment_queue.put(None)
    await worker_task
    result.stream_finished_at = time.perf_counter()

    final_text = parser.fields.get("text") or parser.text
    final_voice = parser.fields.get("voice") or settings.tts_default_voice
    final_language = parser.fields.get("language") or settings.tts_default_language
    buffered_ttfa, buffered_bytes, buffered_pcm = await measure_buffered_ttfa(
        tts_service,
        text=final_text,
        voice=final_voice,
        language=final_language,
    )
    stream_pcm = b"".join(result.pcm_parts)

    def elapsed_ms(timestamp: float | None) -> float | None:
        if timestamp is None:
            return None
        return round((timestamp - started) * 1000, 1)

    def interval_ms(start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return round((end - start) * 1000, 1)

    full_text_ms = elapsed_ms(result.full_text_at)
    stream_audio_ready_ms = elapsed_ms(result.stream_first_audio_at)
    # The Agent validates the completed tool call before it emits audio events.
    # Therefore the earliest event-visible audio is the later of full argument
    # generation and first-audio readiness, even when TTS already has PCM queued.
    stream_event_first_audio_ms = (
        round(max(full_text_ms, stream_audio_ready_ms), 1)
        if full_text_ms is not None and stream_audio_ready_ms is not None
        else None
    )
    first_segment_ttfa_ms = interval_ms(
        result.first_segment_released_at,
        result.segment_first_audio[0] if result.segment_first_audio else None,
    )
    modeled_buffered_audio_ms = (
        round(full_text_ms + first_segment_ttfa_ms, 1)
        if full_text_ms is not None and first_segment_ttfa_ms is not None
        else None
    )
    savings_ms = (
        round(modeled_buffered_audio_ms - stream_event_first_audio_ms, 1)
        if modeled_buffered_audio_ms is not None
        and stream_event_first_audio_ms is not None
        else None
    )
    return {
        "scenario": "streaming",
        "user_prompt": text,
        "first_tool_delta_ms": elapsed_ms(result.first_tool_delta_at),
        "first_argument_ms": elapsed_ms(result.first_argument_at),
        "last_argument_ms": elapsed_ms(result.last_argument_at),
        "argument_generation_ms": interval_ms(
            result.first_argument_at,
            result.last_argument_at,
        ),
        "first_segment_release_ms": elapsed_ms(result.first_segment_released_at),
        "full_text_ms": full_text_ms,
        "llm_tail_after_first_segment_ms": interval_ms(
            result.first_segment_released_at,
            result.full_text_at,
        ),
        "first_segment_ttfa_ms": first_segment_ttfa_ms,
        "stream_audio_ready_ms": stream_audio_ready_ms,
        "stream_event_first_audio_ms": stream_event_first_audio_ms,
        "stream_finished_ms": elapsed_ms(result.stream_finished_at),
        "modeled_buffered_first_audio_ms": modeled_buffered_audio_ms,
        "estimated_savings_ms": savings_ms,
        "segments": result.segment_texts,
        "segment_count": len(result.segment_texts),
        "segment_release_ms": [
            round((timestamp - started) * 1000, 1)
            for timestamp in result.segment_release_times
        ],
        "segment_start_ms": [
            round((timestamp - started) * 1000, 1)
            for timestamp in result.segment_start_times
        ],
        "segment_queue_wait_ms": [
            round((start - release) * 1000, 1)
            for release, start in zip(
                result.segment_release_times,
                result.segment_start_times,
            )
        ],
        "segment_first_audio_ms": [
            round((timestamp - started) * 1000, 1)
            for timestamp in result.segment_first_audio
        ],
        "segment_ttfa_ms": [
            round((audio - start) * 1000, 1)
            for start, audio in zip(
                result.segment_start_times,
                result.segment_first_audio,
            )
        ],
        "segment_bytes": result.segment_bytes,
        "segment_audio_seconds": [
            round(byte_count / 48_000, 3) for byte_count in result.segment_bytes
        ],
        "cache_warmed_buffered_ttfa_ms": round(buffered_ttfa * 1000, 1),
        "stream_audio_bytes": result.audio_bytes,
        "buffered_audio_bytes": buffered_bytes,
        "stream_pcm_stats": pcm_stats(stream_pcm),
        "buffered_pcm_stats": pcm_stats(buffered_pcm),
        "voice_used": settings.tts_default_voice,
        "language_used": settings.tts_default_language,
        "final_voice": final_voice,
        "final_language": final_language,
        "voice_mismatch": final_voice != settings.tts_default_voice,
        "language_mismatch": final_language != settings.tts_default_language,
        "error": result.error,
        "_stream_pcm": stream_pcm,
        "_buffered_pcm": buffered_pcm,
    }


async def run(args: argparse.Namespace) -> None:
    settings = load_settings()
    if not settings.llm_api_key or not settings.llm_model:
        raise SystemExit("LLM_API_KEY and LLM_MODEL must be configured")

    def next_prompt() -> str:
        if args.prompt_template is None:
            return args.text
        nonce = secrets.token_hex(3).upper()
        return args.prompt_template.format(nonce=nonce)

    tts_service = QwenTTSService(
        base_url=settings.tts_base_url,
        model=settings.tts_model,
        default_voice=settings.tts_default_voice,
        default_language=settings.tts_default_language,
        timeout_seconds=settings.tts_timeout_seconds,
        max_concurrency=settings.tts_max_concurrency,
    )
    try:
        async with AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=args.timeout,
        ) as client:
            for index in range(args.warmup):
                result = await run_streaming(
                    client,
                    tts_service,
                    settings,
                    text=next_prompt(),
                    min_segment_chars=args.min_segment_chars,
                    min_soft_chars=args.min_soft_chars,
                    max_segment_chars=args.max_segment_chars,
                )
                result["scenario"] = f"{args.name}-warmup-{index + 1}"
                save_audio(args.save_pcm_dir, result["scenario"], result)
                print(json.dumps(result, ensure_ascii=False), flush=True)

            for index in range(args.repeat):
                result = await run_streaming(
                    client,
                    tts_service,
                    settings,
                    text=next_prompt(),
                    min_segment_chars=args.min_segment_chars,
                    min_soft_chars=args.min_soft_chars,
                    max_segment_chars=args.max_segment_chars,
                )
                result["scenario"] = f"{args.name}-{index + 1}"
                save_audio(args.save_pcm_dir, result["scenario"], result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        await tts_service.aclose()


def save_audio(
    directory: Path | None,
    scenario: str,
    result: dict[str, Any],
) -> None:
    stream_pcm = result.pop("_stream_pcm", b"")
    buffered_pcm = result.pop("_buffered_pcm", b"")
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    if stream_pcm:
        (directory / f"{scenario}.stream.pcm").write_bytes(stream_pcm)
    if buffered_pcm:
        (directory / f"{scenario}.buffered.pcm").write_bytes(buffered_pcm)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
