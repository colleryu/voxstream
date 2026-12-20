from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from types import SimpleNamespace

import httpx
import pytest

import voxstream.asr as asr_module
from voxstream.app import create_app
from voxstream.asr import (
    ASRError,
    QwenASRRealtimeSession,
    QwenASRService,
    _realtime_url,
)
from voxstream.config import Settings
from voxstream.voice_session import VoiceWebSocketSession


def make_realtime_session(**overrides) -> QwenASRRealtimeSession:
    values = {
        "base_url": "http://asr.test",
        "model": "qwen-asr-test",
        "language": "Chinese",
        "decode_interval_ms": 200,
        "threshold": 0.5,
        "prefix_padding_ms": 200,
        "silence_duration_ms": 500,
        "connect_timeout_seconds": 5.0,
        "max_message_bytes": 16 * 1024 * 1024,
    }
    values.update(overrides)
    return QwenASRRealtimeSession(**values)


class FakeASRWebSocket:
    def __init__(self, events: list[dict[str, object]]):
        self.events = deque(events)
        self.actions: list[tuple[str, str]] = []
        self.closed = False

    async def send(self, raw: str) -> None:
        payload = json.loads(raw)
        self.actions.append(("send", str(payload["type"])))

    async def recv(self) -> str:
        if not self.events:
            raise AssertionError("fake ASR websocket ran out of events")
        event = self.events.popleft()
        self.actions.append(("recv", str(event["type"])))
        return json.dumps(event)

    async def close(self) -> None:
        self.closed = True


class FakeClientWebSocket:
    def __init__(self):
        self.sent: list[dict[str, object]] = []
        self.closed = False

    async def send_json(self, payload: dict[str, object]) -> None:
        self.sent.append(payload)

    async def close(self) -> None:
        self.closed = True


class FakeRealtimeASR:
    def __init__(self, events: list[dict[str, object]] | None = None):
        self.events = deque(events or [])
        self.appended: list[bytes] = []
        self.clear_calls = 0

    async def append_audio(self, pcm: bytes) -> None:
        self.appended.append(pcm)

    async def clear(self) -> None:
        self.clear_calls += 1

    async def receive_event(self) -> dict[str, object]:
        if not self.events:
            raise AssertionError("fake realtime ASR ran out of events")
        return self.events.popleft()


class FailingRealtimeASR:
    def __init__(self, error: Exception):
        self.error = error

    async def receive_event(self) -> dict[str, object]:
        raise self.error


class FakeAgent:
    def __init__(
        self,
        events: list[dict[str, object]] | None = None,
        *,
        block: bool = False,
    ):
        self.events = events or []
        self.block = block
        self.calls: list[list[dict[str, str]]] = []
        self.started = asyncio.Event()

    async def stream_turn(self, history, *, turn_id):
        self.calls.append(history)
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        for event in self.events:
            yield event


def make_session(*, agent=None, asr=None):
    websocket = FakeClientWebSocket()
    realtime_asr = asr or FakeRealtimeASR()
    session = VoiceWebSocketSession(
        websocket=websocket,
        agent=agent or FakeAgent(),
        asr_service=SimpleNamespace(),
        settings=Settings(),
    )
    session.asr = realtime_asr
    return session, websocket, realtime_asr


def test_realtime_url_convert_and_validate():
    assert _realtime_url("http://127.0.0.1:8001") == (
        "ws://127.0.0.1:8001/v1/realtime?intent=transcription"
    )
    assert _realtime_url("https://asr.example/base/") == (
        "wss://asr.example/base/v1/realtime?intent=transcription"
    )
    assert _realtime_url("ws://asr.example") == (
        "ws://asr.example/v1/realtime?intent=transcription"
    )
    with pytest.raises(ASRError, match="URL"):
        _realtime_url("ftp://asr.example")


def test_realtime_session_update_payload():
    session = make_realtime_session(
        language="English",
        decode_interval_ms=300,
        threshold=0.35,
        prefix_padding_ms=160,
        silence_duration_ms=640,
    )

    assert session.session_update_payload() == {
        "type": "session.update",
        "session": {
            "language": "English",
            "decode_interval_ms": 300,
            "input_audio_format": "pcm16",
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.35,
                "prefix_padding_ms": 160,
                "silence_duration_ms": 640,
            },
        },
    }


def test_realtime_connect_establishes_protocol_in_order(monkeypatch):
    async def run():
        websocket = FakeASRWebSocket(
            [
                {"type": "session.created"},
                {"type": "session.updated"},
            ]
        )
        connection_calls: list[tuple[str, dict[str, object]]] = []

        async def fake_connect(url: str, **kwargs):
            connection_calls.append((url, kwargs))
            return websocket

        monkeypatch.setattr(asr_module, "connect", fake_connect)
        session = make_realtime_session()

        await session.connect()

        assert connection_calls[0][0] == (
            "ws://asr.test/v1/realtime?intent=transcription"
        )
        assert connection_calls[0][1] == {
            "proxy": None,
            "open_timeout": 5.0,
            "max_size": 16 * 1024 * 1024,
        }
        assert websocket.actions == [
            ("recv", "session.created"),
            ("send", "session.update"),
            ("recv", "session.updated"),
        ]

    asyncio.run(run())


def test_realtime_connect_surfaces_server_error_and_closes(monkeypatch):
    async def run():
        websocket = FakeASRWebSocket(
            [
                {
                    "type": "error",
                    "error": {
                        "code": "bad_session",
                        "message": "session rejected",
                    },
                }
            ]
        )

        async def fake_connect(url: str, **kwargs):
            return websocket

        monkeypatch.setattr(asr_module, "connect", fake_connect)
        session = make_realtime_session()

        with pytest.raises(ASRError, match="session rejected") as exc_info:
            await session.connect()

        assert exc_info.value.code == "bad_session"
        assert websocket.closed is True

    asyncio.run(run())


def test_realtime_append_audio_base64_and_clear(monkeypatch):
    async def run():
        websocket = FakeASRWebSocket([])
        sent: list[str] = []

        async def fake_connect(url: str, **kwargs):
            return websocket

        async def fake_send(raw: str) -> None:
            sent.append(raw)

        monkeypatch.setattr(asr_module, "connect", fake_connect)
        session = make_realtime_session()
        session._websocket = websocket
        websocket.send = fake_send

        pcm = b"\x01\x00\x02\x00"
        await session.append_audio(pcm)
        await session.clear()

        assert json.loads(sent[0]) == {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm).decode("ascii"),
        }
        assert json.loads(sent[1]) == {"type": "input_audio_buffer.clear"}
        with pytest.raises(ASRError) as exc_info:
            await session.append_audio(b"\x00")
        assert exc_info.value.code == "invalid_audio"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"decode_interval_ms": 199}, "decode_interval_ms"),
        ({"threshold": -0.1}, "threshold"),
        ({"threshold": 1.1}, "threshold"),
        ({"prefix_padding_ms": -1}, "prefix_padding_ms"),
        ({"silence_duration_ms": 0}, "silence_duration_ms"),
        ({"prefix_padding_ms": 480, "silence_duration_ms": 500}, "prefix_padding_ms"),
    ],
)
def test_asr_service_rejects_invalid_realtime_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        QwenASRService(
            base_url="http://asr.test",
            model="qwen-asr-test",
            **overrides,
        )


def test_qwen_asr_service_health_and_transcription():
    async def run():
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "healthy",
                        "running": True,
                        "stages": ["asr"],
                        "total_requests": 7,
                        "pending_completions": 1,
                    },
                )
            return httpx.Response(200, json={"text": "你好", "language": "English"})

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://asr.test",
        ) as client:
            service = QwenASRService(
                base_url="http://asr.test",
                model="qwen-asr-test",
                client=client,
            )
            health = await service.health()
            result = await service.transcribe(
                b"RIFF-test-audio",
                filename="hello.wav",
                language="English",
            )

        assert health == {
            "ok": True,
            "status": "healthy",
            "running": True,
            "stages": ["asr"],
            "total_requests": 7,
            "pending_completions": 1,
        }
        assert result == {"text": "你好", "language": "English"}
        transcription = requests[1]
        assert transcription.method == "POST"
        assert transcription.url.path == "/v1/audio/transcriptions"
        assert transcription.headers["content-type"].startswith("multipart/form-data")
        body = transcription.content
        assert b"qwen-asr-test" in body
        assert b"English" in body
        assert b"hello.wav" in body
        assert b"RIFF-test-audio" in body

    asyncio.run(run())


def test_voice_session_forwards_pcm_and_rejects_partial_samples():
    async def run():
        session, websocket, asr = make_session()
        pcm = b"\x01\x00\x02\x00"

        await session._handle_audio_bytes(pcm)
        await session._handle_audio_bytes(b"\x00")
        await session._handle_audio_bytes(b"\x00\x01")

        assert asr.appended == [pcm, b"\x00\x01"]
        assert websocket.sent == [
            {
                "type": "error",
                "source": "client",
                "code": "invalid_audio",
                "message": "PCM16 audio must contain complete 16-bit samples.",
            }
        ]

    asyncio.run(run())


def test_empty_asr_final_does_not_start_agent():
    async def run():
        agent = FakeAgent()
        session, websocket, _ = make_session(agent=agent)

        await session._handle_asr_event(
            {
                "type": "transcription.segment",
                "text": "   ",
                "is_final": True,
            }
        )

        assert agent.calls == []
        assert session.agent_task is None
        assert websocket.sent == []

    asyncio.run(run())


def test_asr_final_starts_agent_and_encodes_audio():
    async def run():
        agent = FakeAgent(
            [
                {"type": "turn_start", "turn_id": "turn-1", "model": "test"},
                {
                    "type": "tool_call",
                    "name": "speak_reply",
                    "arguments": {
                        "text": "你好。",
                        "voice": "Ryan",
                        "language": "Chinese",
                    },
                },
                {"type": "audio", "data": b"\x01\x02\x03\x04"},
                {"type": "done", "turn_id": "turn-1"},
            ]
        )
        session, websocket, _ = make_session(agent=agent)

        await session._handle_asr_event(
            {
                "type": "transcription.segment",
                "text": " 你好 ",
                "is_final": True,
                "language": "Chinese",
            }
        )
        assert session.processing is True
        assert session.awaiting_resume is True
        assert session.agent_task is not None
        await session.agent_task

        assert agent.calls == [[{"role": "user", "content": "你好"}]]
        assert session.history == [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好。"},
        ]
        assert session.processing is False
        assert session.awaiting_resume is True
        assert websocket.sent[0] == {
            "type": "asr_final",
            "text": "你好",
            "segment_id": None,
            "audio_start_ms": None,
            "audio_end_ms": None,
            "language": "Chinese",
        }
        audio_event = next(
            event for event in websocket.sent if event["type"] == "audio"
        )
        assert base64.b64decode(audio_event["data"]) == b"\x01\x02\x03\x04"
        assert websocket.sent[-1] == {"type": "done", "turn_id": "turn-1"}

    asyncio.run(run())


def test_voice_resume_during_processing_is_deferred_until_agent_finishes():
    async def run():
        agent = FakeAgent([{"type": "done", "turn_id": "turn-1"}])
        session, websocket, asr = make_session(agent=agent)
        session.processing = True
        session.awaiting_resume = True
        session.agent_task = asyncio.create_task(
            session._run_agent_turn([], "turn-1")
        )

        await session._handle_client_event({"type": "voice.resume"})

        assert session.resume_after_processing is True
        assert asr.clear_calls == 0

        await session.agent_task

        assert asr.clear_calls == 1
        assert session.awaiting_resume is True
        assert session.clear_in_flight is True
        assert {"type": "voice_resumed"} not in websocket.sent

        await session._handle_asr_event({"type": "input_audio_buffer.cleared"})

        assert websocket.sent[-1] == {"type": "voice_resumed"}

    asyncio.run(run())


def test_voice_clear_clears_history_and_resumes_audio():
    async def run():
        session, websocket, asr = make_session()
        session.history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好。"},
        ]

        await session._handle_client_event({"type": "voice.clear"})

        assert session.history == []
        assert asr.clear_calls == 1
        assert websocket.sent == [{"type": "voice_cleared"}]

        await session._handle_asr_event({"type": "input_audio_buffer.cleared"})
        assert websocket.sent[-1] == {"type": "voice_resumed"}

        pcm = b"\x03\x00\x04\x00"
        await session._handle_audio_bytes(pcm)
        assert asr.appended == [pcm]

    asyncio.run(run())


def test_voice_cancel_cancels_agent_and_resets_asr():
    async def run():
        agent = FakeAgent(block=True)
        session, websocket, asr = make_session(agent=agent)
        session.processing = True
        session.awaiting_resume = True
        session.agent_task = asyncio.create_task(
            session._run_agent_turn([], "turn-cancel")
        )
        await agent.started.wait()

        await session._handle_client_event({"type": "voice.cancel"})

        assert session.agent_task is None
        assert session.processing is False
        assert asr.clear_calls == 1
        assert websocket.sent == [{"type": "voice_cancelled"}]

        await session._handle_asr_event({"type": "input_audio_buffer.cleared"})
        assert websocket.sent[-1] == {"type": "voice_resumed"}

    asyncio.run(run())


def test_asr_disconnect_is_reported_to_browser():
    async def run():
        failing = FailingRealtimeASR(
            ASRError("realtime connection closed", code="asr_disconnected")
        )
        session, websocket, _ = make_session(asr=failing)

        await session._receive_asr()

        assert websocket.sent == [
            {
                "type": "error",
                "source": "asr",
                "code": "asr_disconnected",
                "message": "realtime connection closed",
            }
        ]

    asyncio.run(run())


def test_health_endpoint_includes_asr_status():
    class HealthTTS:
        async def health(self):
            return {"ok": True, "status": "healthy", "running": True}

    class HealthASR:
        async def health(self):
            return {
                "ok": True,
                "status": "healthy",
                "running": True,
                "stages": ["asr"],
            }

    settings = Settings(
        llm_api_key="test-key",
        llm_model="test-model",
        llm_base_url="https://llm.test/v1",
    )
    app = create_app(
        settings,
        agent=SimpleNamespace(),
        tts_service=HealthTTS(),
        asr_service=HealthASR(),
    )

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.get("/api/health")

    response = asyncio.run(run())

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["asr"]["ok"] is True
    assert payload["asr"]["model"] == "Qwen/Qwen3-ASR-0.6B"
    assert payload["asr"]["sample_rate"] == 16000
    assert payload["asr"]["decode_interval_ms"] == 200
