from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .speech import QwenTTSService, TTSError, split_speech_text
from .tool_arguments import StreamingToolArguments

logger = logging.getLogger(__name__)

ToolEvent = dict[str, object]

VoiceName = Literal[
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Dylan",
    "Eric",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
]

LanguageName = Literal[
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
]

SYSTEM_PROMPT = """\
You are the conversation engine for a real-time voice assistant.
For every user turn, you MUST call the speak_reply tool with the exact answer the user
should hear. Do not write the answer as normal assistant text.

Tool usage rules:
- Call speak_reply exactly once per turn.
- Match the language used by the user. Default to Chinese if the language is unclear.
- Keep the spoken answer warm, direct, and concise: usually one or two short sentences.
- The `text` argument must be plain text without Markdown, lists, emoji, or code blocks.
- Prefer the default voice Ryan and language Chinese unless the user asks otherwise.
- When supplying voice or language, emit those arguments before text.
- The tool streams audio to the user immediately and ends the turn. Never call it twice.
"""


class SpeakReplyArgs(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "The exact natural-language answer to speak to the user, in plain text. "
            "Prefer one or two short sentences and no more than 120 Chinese characters."
        ),
    )
    voice: VoiceName = Field(
        default="Ryan",
        description="A built-in Qwen3-TTS voice. Use Ryan unless the user requests another voice.",
    )
    language: LanguageName = Field(
        default="Chinese",
        description="Language for pronunciation. Use the user's language.",
    )


def build_speech_tool() -> dict[str, object]:
    schema = SpeakReplyArgs.model_json_schema()
    properties = schema.get("properties", {})
    schema["properties"] = {
        name: properties[name]
        for name in ("voice", "language", "text")
        if name in properties
    }
    schema["additionalProperties"] = False
    return {
        "type": "function",
        "function": {
            "name": "speak_reply",
            "description": (
                "Speak the final answer to the user through the local Qwen3-TTS engine. "
                "This is the only way to reply in this voice assistant. It streams PCM "
                "audio immediately and finishes the current user turn."
            ),
            "parameters": schema,
        },
    }


@dataclass(slots=True)
class _PendingToolCall:
    index: int = 0
    call_id: str = ""
    name: str = ""
    argument_fragments: list[str] = field(default_factory=list)
    parsed_fragment_count: int = 0

    @property
    def arguments_json(self) -> str:
        return "".join(self.argument_fragments)


class _StreamingSpeech:
    def __init__(self, *, settings: Settings, tts_service: QwenTTSService) -> None:
        self.settings = settings
        self.tts_service = tts_service
        self.parser = StreamingToolArguments(
            min_segment_chars=settings.streaming_tts_min_chars,
            min_soft_chars=settings.streaming_tts_min_soft_chars,
            max_segment_chars=settings.streaming_tts_max_chars,
        )
        self.voice: str | None = None
        self.language: str | None = None
        self.segment_count = 0
        self._segments: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        self._events: asyncio.Queue[tuple[str, object] | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._parser_failed = False
        self._closed = False

    def feed(self, fragment: str) -> None:
        if self._closed or self._parser_failed:
            return
        try:
            self.parser.feed(fragment)
        except ValueError:
            self._parser_failed = True
            self._cancel_task()
            return
        for segment in self.parser.drain_segments():
            self._enqueue_segment(segment)

    def finish(self) -> None:
        if not self._closed and not self._parser_failed:
            try:
                self.parser.finish()
            except ValueError:
                self._parser_failed = True
                self._cancel_task()
            else:
                for segment in self.parser.drain_segments():
                    self._enqueue_segment(segment)
        if self._task is not None:
            self._segments.put_nowait(None)

    def can_reuse(self, args: SpeakReplyArgs) -> bool:
        return (
            self._task is not None
            and not self._closed
            and not self._parser_failed
            and not self.parser.duplicate_keys
            and self.segment_count > 0
            and self.parser.text == args.text
            and self.voice == args.voice
            and self.language == args.language
        )

    async def events(self) -> AsyncIterator[tuple[str, object]]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    async def close(self, *, cancel: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        task = self._task
        if task is None:
            return
        if cancel and not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    def _enqueue_segment(self, segment: str) -> None:
        if not segment:
            return
        if self._task is None:
            self.voice = self.parser.fields.get(
                "voice",
                self.settings.tts_default_voice,
            )
            self.language = self.parser.fields.get(
                "language",
                self.settings.tts_default_language,
            )
            self._task = asyncio.create_task(self._tts_worker())
        self._segments.put_nowait((self.segment_count, segment))
        self.segment_count += 1

    async def _tts_worker(self) -> None:
        try:
            while True:
                item = await self._segments.get()
                if item is None:
                    self._events.put_nowait(None)
                    return
                segment_index, text = item
                assert self.voice is not None
                assert self.language is not None
                try:
                    async for chunk in self.tts_service.stream(
                        text=text,
                        voice=self.voice,
                        language=self.language,
                    ):
                        self._events.put_nowait(
                            ("audio", (segment_index, chunk)),
                        )
                except TTSError as exc:
                    self._events.put_nowait(("tts_error", exc))
                    return
                except Exception as exc:
                    logger.exception("Unexpected streaming TTS failure")
                    self._events.put_nowait(("unexpected_error", exc))
                    return
        except asyncio.CancelledError:
            raise

    def _cancel_task(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()


class VoiceAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        llm_client: AsyncOpenAI,
        tts_service: QwenTTSService,
        owns_llm_client: bool = True,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.tts_service = tts_service
        self._owns_llm_client = owns_llm_client
        self.tools = [build_speech_tool()]

    async def aclose(self) -> None:
        if self._owns_llm_client:
            await self.llm_client.close()

    async def stream_turn(
        self,
        history: Sequence[dict[str, str]],
        *,
        turn_id: str,
    ) -> AsyncIterator[ToolEvent]:
        messages: list[dict[str, object]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
        ]
        yield {
            "type": "turn_start",
            "turn_id": turn_id,
            "model": self.settings.llm_model,
        }
        yield {"type": "status", "stage": "thinking"}

        content_parts: list[str] = []
        pending_calls: dict[int, _PendingToolCall] = {}
        announced_calls: set[int] = set()
        speculative: _StreamingSpeech | None = None
        speculative_index: int | None = None

        try:
            try:
                stream = await self.llm_client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                    temperature=0.6,
                    stream=True,
                )
                try:
                    async for chunk in stream:
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        if delta.content:
                            content_parts.append(delta.content)
                            yield {
                                "type": "llm_text",
                                "delta": delta.content,
                            }

                        for tool_delta in delta.tool_calls or []:
                            pending = pending_calls.setdefault(
                                tool_delta.index,
                                _PendingToolCall(index=tool_delta.index),
                            )
                            if tool_delta.id:
                                pending.call_id = tool_delta.id
                            if tool_delta.function:
                                if tool_delta.function.name:
                                    name_delta = tool_delta.function.name
                                    if name_delta.startswith(pending.name):
                                        pending.name = name_delta
                                    elif not pending.name.endswith(name_delta):
                                        pending.name += name_delta
                                if tool_delta.function.arguments:
                                    pending.argument_fragments.append(
                                        tool_delta.function.arguments
                                    )

                            if (
                                pending.name
                                and tool_delta.index not in announced_calls
                            ):
                                announced_calls.add(tool_delta.index)
                                yield {
                                    "type": "tool_call_start",
                                    "call_id": pending.call_id,
                                    "name": pending.name,
                                }

                            if (
                                self.settings.streaming_tts_enabled
                                and speculative_index is None
                                and pending.name == "speak_reply"
                            ):
                                speculative_index = tool_delta.index
                                speculative = _StreamingSpeech(
                                    settings=self.settings,
                                    tts_service=self.tts_service,
                                )

                            if (
                                speculative is not None
                                and speculative_index == tool_delta.index
                            ):
                                new_fragments = pending.argument_fragments[
                                    pending.parsed_fragment_count :
                                ]
                                pending.parsed_fragment_count = len(
                                    pending.argument_fragments
                                )
                                if new_fragments:
                                    speculative.feed("".join(new_fragments))

                    if speculative is not None:
                        speculative.finish()
                finally:
                    await stream.close()
            except Exception as exc:
                if speculative is not None:
                    await speculative.close(cancel=True)
                logger.exception("OpenAI request failed for turn %s", turn_id)
                yield {
                    "type": "error",
                    "code": "llm_request_failed",
                    "message": _llm_error_message(exc),
                }
                yield {"type": "done", "turn_id": turn_id}
                return

            calls = [pending_calls[index] for index in sorted(pending_calls)]
            if calls:
                async for event in self._emit_tool_calls(
                    calls,
                    turn_id=turn_id,
                    speculative=speculative,
                    speculative_index=speculative_index,
                ):
                    yield event
                yield {"type": "done", "turn_id": turn_id}
                return

            fallback_text = "".join(content_parts).strip()
            if not fallback_text:
                yield {
                    "type": "error",
                    "code": "empty_llm_response",
                    "message": "OpenAI returned neither a tool call nor text.",
                }
                yield {"type": "done", "turn_id": turn_id}
                return

            # Some OpenAI-compatible providers occasionally ignore tool_choice="auto".
            # Preserve the voice UX by treating that text as a fallback speak_reply call.
            fallback = _PendingToolCall(
                call_id=f"fallback-{turn_id}",
                name="speak_reply",
                argument_fragments=[
                    json.dumps(
                        {
                            "text": fallback_text,
                            "voice": self.settings.tts_default_voice,
                            "language": self.settings.tts_default_language,
                        },
                        ensure_ascii=False,
                    )
                ],
            )
            yield {
                "type": "tool_call_start",
                "call_id": fallback.call_id,
                "name": fallback.name,
                "fallback": True,
            }
            async for event in self._emit_tool_calls(
                [fallback],
                turn_id=turn_id,
                fallback=True,
            ):
                yield event
            yield {"type": "done", "turn_id": turn_id}
        finally:
            if speculative is not None:
                await speculative.close(cancel=True)

    async def _emit_tool_calls(
        self,
        calls: Sequence[_PendingToolCall],
        *,
        turn_id: str,
        fallback: bool = False,
        speculative: _StreamingSpeech | None = None,
        speculative_index: int | None = None,
    ) -> AsyncIterator[ToolEvent]:
        for call_index, call in enumerate(calls):
            if call.name != "speak_reply":
                if call.index == speculative_index and speculative is not None:
                    await speculative.close(cancel=True)
                yield {
                    "type": "error",
                    "code": "unknown_tool",
                    "message": f"Model requested unsupported tool: {call.name or '<empty>'}",
                }
                continue

            try:
                raw_args = json.loads(call.arguments_json)
                if not isinstance(raw_args, dict):
                    raise ValueError("tool arguments must be a JSON object")
                args = SpeakReplyArgs.model_validate(raw_args)
            except (json.JSONDecodeError, ValueError, ValidationError) as exc:
                if call.index == speculative_index and speculative is not None:
                    await speculative.close(cancel=True)
                yield {
                    "type": "error",
                    "code": "invalid_tool_arguments",
                    "message": f"speak_reply received invalid arguments: {exc}",
                }
                continue

            validated = args.model_dump()
            call_id = call.call_id or f"call-{turn_id}-{call_index}"
            yield {
                "type": "tool_call",
                "call_id": call_id,
                "name": "speak_reply",
                "arguments": validated,
                "fallback": fallback,
            }
            yield {"type": "status", "stage": "synthesizing"}

            if speculative is not None and speculative.can_reuse(args):
                async for event in self._emit_speculative_audio(
                    speculative,
                    turn_id=turn_id,
                ):
                    yield event
                continue

            if call.index == speculative_index and speculative is not None:
                logger.info(
                    "Discarding speculative TTS for turn %s because final "
                    "arguments differed from the streamed defaults",
                    turn_id,
                )
                await speculative.close(cancel=True)

            async for event in self._emit_buffered_audio(args, turn_id=turn_id):
                yield event

    async def _emit_speculative_audio(
        self,
        speculative: _StreamingSpeech,
        *,
        turn_id: str,
    ) -> AsyncIterator[ToolEvent]:
        total_bytes = 0
        total_chunks = 0
        audio_started = False
        completed = False
        try:
            async for kind, payload in speculative.events():
                if kind == "audio":
                    segment_index, pcm_chunk = cast(tuple[int, bytes], payload)
                    if not audio_started:
                        audio_started = True
                        yield {
                            "type": "audio_start",
                            "sample_rate": 24000,
                            "channels": 1,
                            "bit_depth": 16,
                            "segment_count": speculative.segment_count,
                            "streaming": True,
                        }
                        yield {"type": "status", "stage": "playing"}
                    total_bytes += len(pcm_chunk)
                    total_chunks += 1
                    yield {
                        "type": "audio",
                        "data": pcm_chunk,
                        "segment_index": segment_index,
                    }
                elif kind == "tts_error":
                    exc = cast(TTSError, payload)
                    logger.warning(
                        "Qwen3-TTS failed for turn %s: %s",
                        turn_id,
                        exc,
                    )
                    yield {
                        "type": "error",
                        "code": "tts_failed",
                        "message": str(exc),
                    }
                    return
                elif kind == "unexpected_error":
                    raise cast(Exception, payload)
            completed = True
        finally:
            await speculative.close(cancel=not completed)

        if total_bytes == 0:
            yield {
                "type": "error",
                "code": "empty_tts_audio",
                "message": "Qwen3-TTS completed without returning audio.",
            }
        else:
            yield {
                "type": "audio_end",
                "bytes": total_bytes,
                "chunks": total_chunks,
            }

    async def _emit_buffered_audio(
        self,
        args: SpeakReplyArgs,
        *,
        turn_id: str,
    ) -> AsyncIterator[ToolEvent]:
        segments = split_speech_text(args.text)
        total_bytes = 0
        total_chunks = 0
        audio_started = False

        try:
            for segment_index, segment in enumerate(segments):
                async for pcm_chunk in self.tts_service.stream(
                    text=segment,
                    voice=args.voice,
                    language=args.language,
                ):
                    if not audio_started:
                        audio_started = True
                        yield {
                            "type": "audio_start",
                            "sample_rate": 24000,
                            "channels": 1,
                            "bit_depth": 16,
                            "segment_count": len(segments),
                            "streaming": False,
                        }
                        yield {"type": "status", "stage": "playing"}
                    total_bytes += len(pcm_chunk)
                    total_chunks += 1
                    yield {
                        "type": "audio",
                        "data": pcm_chunk,
                        "segment_index": segment_index,
                    }
        except TTSError as exc:
            logger.warning("Qwen3-TTS failed for turn %s: %s", turn_id, exc)
            yield {
                "type": "error",
                "code": "tts_failed",
                "message": str(exc),
            }
        else:
            if total_bytes == 0:
                yield {
                    "type": "error",
                    "code": "empty_tts_audio",
                    "message": "Qwen3-TTS completed without returning audio.",
                }
            else:
                yield {
                    "type": "audio_end",
                    "bytes": total_bytes,
                    "chunks": total_chunks,
                }


def _llm_error_message(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    if status_code == 401:
        return "LLM authentication failed. Check LLM_API_KEY and LLM_BASE_URL."
    if status_code:
        return f"LLM request failed with HTTP {status_code}."
    return f"LLM request failed: {exc}"
