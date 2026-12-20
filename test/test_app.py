from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from voxstream.agent import SpeakReplyArgs, VoiceAgent, build_speech_tool
from voxstream.app import create_app
from voxstream.config import Settings
from voxstream.speech import QwenTTSService, TTSError, split_speech_text
from voxstream.tool_arguments import StreamingToolArguments


class FakeAsyncStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def close(self):
        self.closed = True


class GatedAsyncStream(FakeAsyncStream):
    def __init__(self, chunks, gate: asyncio.Event):
        super().__init__(chunks)
        self.gate = gate
        self.paused = asyncio.Event()

    async def _iterate(self):
        yield self._chunks[0]
        self.paused.set()
        await self.gate.wait()
        for chunk in self._chunks[1:]:
            yield chunk


def make_chunk(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=None)
    return SimpleNamespace(choices=[choice])


def make_tool_delta(
    *,
    index: int = 0,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=function,
    )


class FakeCompletions:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls: list[dict[str, object]] = []
        self.stream = FakeAsyncStream(chunks)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.stream


class FakeLLMClient:
    def __init__(self, chunks):
        self.completions = FakeCompletions(chunks)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self):
        self.closed = True


class FakeTTSService:
    def __init__(
        self,
        chunks=None,
        error: Exception | None = None,
        started: asyncio.Event | None = None,
    ):
        self.chunks = chunks or [b"\x01\x02" * 960]
        self.error = error
        self.started = started
        self.calls: list[dict[str, str | None]] = []

    async def stream(self, *, text, voice=None, language=None):
        self.calls.append(
            {
                "text": text,
                "voice": voice,
                "language": language,
            }
        )
        if self.started is not None:
            self.started.set()
        if self.error:
            raise self.error
        for chunk in self.chunks:
            yield chunk

    async def health(self):
        return {
            "ok": True,
            "status": "healthy",
            "running": True,
            "stages": ["preprocessing", "vocoder", "tts_engine"],
        }

    async def aclose(self):
        return None


def test_tool_schema_has_documented_parameters_and_enums():
    tool = build_speech_tool()
    function = tool["function"]
    parameters = function["parameters"]

    assert function["name"] == "speak_reply"
    assert "Qwen3-TTS" in function["description"]
    assert parameters["required"] == ["text"]
    assert parameters["additionalProperties"] is False
    assert list(parameters["properties"]) == ["voice", "language", "text"]
    assert parameters["properties"]["text"]["maxLength"] == 500
    assert "Ryan" in parameters["properties"]["voice"]["enum"]
    assert "Chinese" in parameters["properties"]["language"]["enum"]


def test_speak_reply_args_defaults_and_validation():
    args = SpeakReplyArgs.model_validate({"text": "你好"})

    assert args.voice == "Ryan"
    assert args.language == "Chinese"
    with pytest.raises(ValidationError):
        SpeakReplyArgs.model_validate({"text": "你好", "voice": "Not_A_Voice"})
    with pytest.raises(ValidationError):
        SpeakReplyArgs.model_validate({"text": ""})


def test_split_speech_text_keeps_chunks_within_budget():
    chinese = "你好。" * 80
    chunks = split_speech_text(chinese, max_chars=120)

    assert len(chunks) == 2
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert "".join(chunks) == chinese

    english = split_speech_text("Hello! World! " * 10, max_chars=30)
    assert all(len(chunk) <= 30 for chunk in english)
    assert all("Hello! World!" in chunk or "Hello!" in chunk for chunk in english)


def test_streaming_tool_arguments_parses_fragments_and_flushes_segments():
    parser = StreamingToolArguments(
        min_segment_chars=12,
        min_soft_chars=12,
        max_segment_chars=120,
    )
    raw = json.dumps(
        {
            "voice": "Serena",
            "text": "这是第一段足够长度的回复，后续内容也可以继续合成。",
            "language": "Chinese",
        },
        ensure_ascii=True,
    )

    for start in range(0, len(raw), 3):
        parser.feed(raw[start : start + 3])
    parser.finish()

    assert parser.fields == {
        "voice": "Serena",
        "text": "这是第一段足够长度的回复，后续内容也可以继续合成。",
        "language": "Chinese",
    }
    assert parser.text == parser.fields["text"]
    assert parser.drain_segments() == [
        "这是第一段足够长度的回复，",
        "后续内容也可以继续合成。",
    ]


def test_streaming_tool_arguments_coalesces_followup_clauses():
    parser = StreamingToolArguments(
        min_segment_chars=12,
        min_soft_chars=12,
        max_segment_chars=120,
    )
    text = (
        "这是第一段足够长度的回复，后续这一整句应当尽量合并，"
        "而不是遇到逗号就单独送到语音服务，避免增加无意义的段落。"
        "最后这一句继续补充完整内容。"
    )
    raw = json.dumps({"text": text}, ensure_ascii=False)

    for char in raw:
        parser.feed(char)
    parser.finish()
    segments = parser.drain_segments()

    assert segments[0] == "这是第一段足够长度的回复，"
    assert len(segments) == 2
    assert all(len(segment) <= 120 for segment in segments)
    assert "".join(segments) == text
    assert all(not segment.endswith(("，", ",", "、", "：", ":")) for segment in segments[1:])


def test_streaming_tool_arguments_splits_long_followup_at_last_boundary():
    parser = StreamingToolArguments(
        min_segment_chars=12,
        min_soft_chars=12,
        max_segment_chars=120,
    )
    text = "这是第一段足够长的开场白，" + ("甲" * 70) + "，" + ("乙" * 60) + "。"
    raw = json.dumps({"text": text}, ensure_ascii=False)

    for start in range(0, len(raw), 7):
        parser.feed(raw[start : start + 7])
    parser.finish()
    segments = parser.drain_segments()

    assert segments == [
        "这是第一段足够长的开场白，",
        ("甲" * 70) + "，",
        ("乙" * 60) + "。",
    ]
    assert all(len(segment) <= 120 for segment in segments)
    assert "".join(segments) == text


def test_streaming_tool_arguments_tracks_duplicates_and_rejects_non_strings():
    duplicate = StreamingToolArguments()
    duplicate.feed('{"text":"第一段","text":"第二段"}')
    assert duplicate.duplicate_keys is True

    non_string = StreamingToolArguments()
    with pytest.raises(ValueError, match="values must be strings"):
        non_string.feed('{"text":123}')


def test_qwen_tts_stream_builds_payload_and_yields_pcm():
    async def run():
        requests: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(
                {
                    "path": request.url.path,
                    "payload": json.loads(request.content),
                }
            )
            return httpx.Response(
                200,
                headers={
                    "X-Sample-Rate": "24000",
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                },
                content=b"\x10\x20" * 480,
            )

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://tts.test",
        ) as client:
            service = QwenTTSService(
                base_url="http://tts.test",
                model="qwen-test",
                default_voice="Ryan",
                default_language="Chinese",
                client=client,
            )
            chunks = [
                chunk
                async for chunk in service.stream(
                    text="你好",
                    voice="Serena",
                    language="Chinese",
                )
            ]

        assert b"".join(chunks) == b"\x10\x20" * 480
        assert requests == [
            {
                "path": "/v1/audio/speech",
                "payload": {
                    "model": "qwen-test",
                    "input": "你好",
                    "voice": "Serena",
                    "language": "Chinese",
                    "response_format": "pcm",
                    "stream": True,
                    "stream_format": "audio",
                },
            }
        ]

    asyncio.run(run())


def test_qwen_tts_rejects_unexpected_audio_format():
    async def run():
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={
                    "X-Sample-Rate": "16000",
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                },
                content=b"\x00\x00",
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://tts.test",
        ) as client:
            service = QwenTTSService(
                base_url="http://tts.test",
                model="qwen-test",
                default_voice="Ryan",
                default_language="Chinese",
                client=client,
            )
            with pytest.raises(TTSError, match="Unexpected Qwen3-TTS audio format"):
                async for _ in service.stream(text="你好"):
                    pass

    asyncio.run(run())


def test_agent_streams_tool_call_into_tts_audio():
    async def run():
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_123",
                        name="speak_",
                        arguments='{"text":"你好，",',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        name="reply",
                        arguments='"voice":"Serena","language":"Chinese"}',
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        tts = FakeTTSService(chunks=[b"\x01\x02" * 480, b"\x03\x04" * 480])
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        events = [
            event
            async for event in agent.stream_turn(
                [{"role": "user", "content": "你好"}],
                turn_id="turn-1",
            )
        ]

        assert llm.completions.calls[0]["tools"][0]["function"]["name"] == "speak_reply"
        assert llm.completions.calls[0]["tool_choice"] == "auto"
        assert llm.completions.calls[0]["stream"] is True
        assert llm.completions.stream.closed is True
        assert tts.calls == [
            {
                "text": "你好，",
                "voice": "Serena",
                "language": "Chinese",
            }
        ]

        tool_event = next(event for event in events if event["type"] == "tool_call")
        assert tool_event["arguments"] == {
            "text": "你好，",
            "voice": "Serena",
            "language": "Chinese",
        }
        audio_events = [event for event in events if event["type"] == "audio"]
        assert [event["data"] for event in audio_events] == [
            b"\x01\x02" * 480,
            b"\x03\x04" * 480,
        ]
        assert events[-1] == {"type": "done", "turn_id": "turn-1"}

    asyncio.run(run())


def test_agent_starts_speculative_tts_before_tool_arguments_finish():
    async def run():
        gate = asyncio.Event()
        tts_started = asyncio.Event()
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_stream",
                        name="speak_reply",
                        arguments='{"text":"这是第一段足够长度的回复，',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        arguments=(
                            '后续内容也可以继续合成。",'
                            '"voice":"Ryan","language":"Chinese"}'
                        )
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        llm.completions.stream = GatedAsyncStream(chunks, gate)
        tts = FakeTTSService(started=tts_started)
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        async def collect():
            return [
                event
                async for event in agent.stream_turn(
                    [{"role": "user", "content": "你好"}],
                    turn_id="turn-stream",
                )
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(tts_started.wait(), timeout=1)

        assert tts.calls == [
            {
                "text": "这是第一段足够长度的回复，",
                "voice": "Ryan",
                "language": "Chinese",
            }
        ]
        assert task.done() is False

        gate.set()
        events = await task

        assert tts.calls == [
            {
                "text": "这是第一段足够长度的回复，",
                "voice": "Ryan",
                "language": "Chinese",
            },
            {
                "text": "后续内容也可以继续合成。",
                "voice": "Ryan",
                "language": "Chinese",
            },
        ]
        tool_index = next(
            index for index, event in enumerate(events) if event["type"] == "tool_call"
        )
        audio_start_index = next(
            index
            for index, event in enumerate(events)
            if event["type"] == "audio_start"
        )
        assert tool_index < audio_start_index
        assert events[audio_start_index]["streaming"] is True
        assert events[audio_start_index]["segment_count"] == 2
        assert events[-1] == {"type": "done", "turn_id": "turn-stream"}

    asyncio.run(run())


def test_agent_streaming_tts_can_be_disabled_for_baseline_ab():
    async def run():
        gate = asyncio.Event()
        text = "这是第一段足够长度的回复，后续内容也可以继续合成。"
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_buffered",
                        name="speak_reply",
                        arguments='{"text":"这是第一段足够长度的回复，',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        arguments=(
                            '后续内容也可以继续合成。",'
                            '"voice":"Ryan","language":"Chinese"}'
                        )
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
            streaming_tts_enabled=False,
        )
        llm = FakeLLMClient(chunks)
        stream = GatedAsyncStream(chunks, gate)
        llm.completions.stream = stream
        tts = FakeTTSService()
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        async def collect():
            return [
                event
                async for event in agent.stream_turn(
                    [{"role": "user", "content": "你好"}],
                    turn_id="turn-buffered",
                )
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(stream.paused.wait(), timeout=1)
        await asyncio.sleep(0)
        assert tts.calls == []

        gate.set()
        events = await task

        assert tts.calls == [
            {
                "text": text,
                "voice": "Ryan",
                "language": "Chinese",
            }
        ]
        audio_start = next(
            event for event in events if event["type"] == "audio_start"
        )
        assert audio_start["streaming"] is False
        assert audio_start["segment_count"] == 1

    asyncio.run(run())


def test_agent_replaces_speculative_audio_when_voice_differs():
    class VoiceTaggedTTS:
        def __init__(self, started: asyncio.Event):
            self.started = started
            self.calls: list[dict[str, str | None]] = []

        async def stream(self, *, text, voice=None, language=None):
            self.calls.append(
                {
                    "text": text,
                    "voice": voice,
                    "language": language,
                }
            )
            self.started.set()
            yield f"{voice}:{text}".encode("utf-8")

    async def run():
        gate = asyncio.Event()
        tts_started = asyncio.Event()
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_voice",
                        name="speak_reply",
                        arguments='{"text":"这是第一段足够长度的回复，',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        arguments=(
                            '后续内容也可以继续合成。",'
                            '"voice":"Serena","language":"Chinese"}'
                        )
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        llm.completions.stream = GatedAsyncStream(chunks, gate)
        tts = VoiceTaggedTTS(tts_started)
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        async def collect():
            return [
                event
                async for event in agent.stream_turn(
                    [{"role": "user", "content": "用 Serena 说"}],
                    turn_id="turn-voice",
                )
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(tts_started.wait(), timeout=1)
        assert tts.calls[0]["voice"] == "Ryan"

        gate.set()
        events = await task

        assert [call["voice"] for call in tts.calls] == ["Ryan", "Serena"]
        audio_events = [event for event in events if event["type"] == "audio"]
        assert [event["data"] for event in audio_events] == [
            "Serena:这是第一段足够长度的回复，后续内容也可以继续合成。".encode(
                "utf-8"
            )
        ]
        audio_start = next(
            event for event in events if event["type"] == "audio_start"
        )
        assert audio_start["streaming"] is False

    asyncio.run(run())


def test_agent_matches_speculative_tts_with_sparse_tool_call_index():
    class VoiceTaggedTTS:
        def __init__(self, started: asyncio.Event):
            self.started = started
            self.calls: list[dict[str, str | None]] = []

        async def stream(self, *, text, voice=None, language=None):
            self.calls.append(
                {
                    "text": text,
                    "voice": voice,
                    "language": language,
                }
            )
            self.started.set()
            yield f"{voice}:{text}".encode("utf-8")

    async def run():
        gate = asyncio.Event()
        tts_started = asyncio.Event()
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        index=3,
                        call_id="call_sparse",
                        name="speak_reply",
                        arguments='{"text":"这是第一段足够长度的回复，',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        index=3,
                        arguments=(
                            '后续内容也可以继续合成。",'
                            '"voice":"Serena","language":"Chinese"}'
                        ),
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        llm.completions.stream = GatedAsyncStream(chunks, gate)
        tts = VoiceTaggedTTS(tts_started)
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        async def collect():
            return [
                event
                async for event in agent.stream_turn(
                    [{"role": "user", "content": "用 Serena 说"}],
                    turn_id="turn-sparse",
                )
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(tts_started.wait(), timeout=1)
        assert tts.calls[0]["voice"] == "Ryan"

        gate.set()
        events = await task

        assert [call["voice"] for call in tts.calls] == ["Ryan", "Serena"]
        audio_events = [event for event in events if event["type"] == "audio"]
        assert [event["data"] for event in audio_events] == [
            "Serena:这是第一段足够长度的回复，后续内容也可以继续合成。".encode(
                "utf-8"
            )
        ]

    asyncio.run(run())


def test_agent_discards_speculative_audio_for_invalid_json():
    async def run():
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_invalid",
                        name="speak_reply",
                        arguments=(
                            '{"text":"这是第一段足够长度的回复，'
                            '后续内容也可以继续合成。","voice":"Ryan"'
                        ),
                    )
                ]
            )
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        tts = FakeTTSService()
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        events = [
            event
            async for event in agent.stream_turn(
                [{"role": "user", "content": "你好"}],
                turn_id="turn-invalid",
            )
        ]

        assert any(
            event["type"] == "error"
            and event["code"] == "invalid_tool_arguments"
            for event in events
        )
        assert not any(event["type"] == "tool_call" for event in events)
        assert not any(event["type"] == "audio" for event in events)
        assert events[-1] == {"type": "done", "turn_id": "turn-invalid"}

    asyncio.run(run())


def test_agent_reports_speculative_tts_failure_after_tool_validation():
    async def run():
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_tts_error",
                        name="speak_reply",
                        arguments=json.dumps(
                            {
                                "text": "这是第一段足够长度的回复。",
                                "voice": "Ryan",
                                "language": "Chinese",
                            },
                            ensure_ascii=False,
                        ),
                    )
                ]
            )
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        tts = FakeTTSService(error=TTSError("tts unavailable"))
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        events = [
            event
            async for event in agent.stream_turn(
                [{"role": "user", "content": "你好"}],
                turn_id="turn-tts-error",
            )
        ]

        assert any(event["type"] == "tool_call" for event in events)
        assert any(
            event["type"] == "error" and event["code"] == "tts_failed"
            for event in events
        )
        assert not any(event["type"] == "audio" for event in events)
        assert events[-1] == {"type": "done", "turn_id": "turn-tts-error"}

    asyncio.run(run())


def test_agent_cancellation_closes_stream_and_speculative_tts():
    class BlockingTTS:
        def __init__(self, started: asyncio.Event, closed: asyncio.Event):
            self.started = started
            self.closed = closed

        async def stream(self, *, text, voice=None, language=None):
            self.started.set()
            try:
                await asyncio.Event().wait()
                yield b""
            finally:
                self.closed.set()

    async def run():
        gate = asyncio.Event()
        tts_started = asyncio.Event()
        tts_closed = asyncio.Event()
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_cancel",
                        name="speak_reply",
                        arguments='{"text":"这是第一段足够长度的回复，',
                    )
                ]
            ),
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        arguments=(
                            '后续内容也可以继续合成。",'
                            '"voice":"Ryan","language":"Chinese"}'
                        )
                    )
                ]
            ),
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        stream = GatedAsyncStream(chunks, gate)
        llm.completions.stream = stream
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=BlockingTTS(tts_started, tts_closed),
            owns_llm_client=False,
        )

        async def consume():
            async for _ in agent.stream_turn(
                [{"role": "user", "content": "你好"}],
                turn_id="turn-cancel",
            ):
                pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(tts_started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(tts_closed.wait(), timeout=1)

        assert stream.closed is True

    asyncio.run(run())


def test_agent_unknown_tool_does_not_start_tts():
    async def run():
        chunks = [
            make_chunk(
                tool_calls=[
                    make_tool_delta(
                        call_id="call_weather",
                        name="weather",
                        arguments='{"city":"Shanghai"}',
                    )
                ]
            )
        ]
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
        )
        llm = FakeLLMClient(chunks)
        tts = FakeTTSService()
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        events = [
            event
            async for event in agent.stream_turn(
                [{"role": "user", "content": "天气"}],
                turn_id="turn-unknown",
            )
        ]

        assert tts.calls == []
        assert any(
            event["type"] == "error" and event["code"] == "unknown_tool"
            for event in events
        )
        assert not any(event["type"] == "audio" for event in events)

    asyncio.run(run())


def test_agent_falls_back_to_speech_when_model_returns_plain_text():
    async def run():
        settings = Settings(
            llm_model="test-model",
            llm_api_key="test-key",
            llm_base_url="https://llm.test/v1",
            tts_default_voice="Aiden",
            tts_default_language="Chinese",
        )
        llm = FakeLLMClient([make_chunk(content="你好"), make_chunk(content="呀。")])
        tts = FakeTTSService()
        agent = VoiceAgent(
            settings=settings,
            llm_client=llm,
            tts_service=tts,
            owns_llm_client=False,
        )

        events = [
            event
            async for event in agent.stream_turn(
                [{"role": "user", "content": "你好"}],
                turn_id="turn-2",
            )
        ]

        tool_event = next(event for event in events if event["type"] == "tool_call")
        assert tool_event["fallback"] is True
        assert tool_event["arguments"]["text"] == "你好呀。"
        assert tts.calls[0]["text"] == "你好呀。"
        assert tts.calls[0]["voice"] == "Aiden"

    asyncio.run(run())


def test_api_stream_encodes_pcm_as_base64_ndjson():
    class ApiAgent:
        async def stream_turn(self, history, *, turn_id):
            assert history == [{"role": "user", "content": "你好"}]
            yield {
                "type": "turn_start",
                "turn_id": turn_id,
                "model": "test-model",
            }
            yield {
                "type": "tool_call",
                "call_id": "call_1",
                "name": "speak_reply",
                "arguments": {
                    "text": "你好。",
                    "voice": "Ryan",
                    "language": "Chinese",
                },
                "fallback": False,
            }
            yield {
                "type": "audio_start",
                "sample_rate": 24000,
                "channels": 1,
                "bit_depth": 16,
                "segment_count": 1,
            }
            yield {"type": "audio", "data": b"\x11\x22" * 4}
            yield {"type": "audio_end", "bytes": 8, "chunks": 1}
            yield {"type": "done", "turn_id": turn_id}

    settings = replace(
        Settings(),
        llm_api_key="test-key",
        llm_model="test-model",
    )
    app = create_app(
        settings,
        agent=ApiAgent(),
        tts_service=FakeTTSService(),
    )

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "你好"}]},
            )

    response = asyncio.run(run())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert [event["type"] for event in events] == [
        "turn_start",
        "tool_call",
        "audio_start",
        "audio",
        "audio_end",
        "done",
    ]
    assert base64.b64decode(events[3]["data"]) == b"\x11\x22" * 4


def test_api_rejects_history_that_does_not_end_with_user():
    settings = replace(
        Settings(),
        llm_api_key="test-key",
        llm_model="test-model",
    )
    app = create_app(
        settings,
        agent=SimpleNamespace(),
        tts_service=FakeTTSService(),
    )

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.post(
                "/api/chat/stream",
                json={
                    "messages": [
                        {"role": "assistant", "content": "你好。"},
                    ]
                },
            )

    response = asyncio.run(run())
    assert response.status_code == 422
    assert "final message must be from the user" in response.text
