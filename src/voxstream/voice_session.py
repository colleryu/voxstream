from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from .agent import VoiceAgent
from .asr import ASRError, PCM_BIT_DEPTH, PCM_CHANNELS, PCM_SAMPLE_RATE, QwenASRService
from .config import Settings

logger = logging.getLogger(__name__)

MAX_CLIENT_AUDIO_CHUNK_BYTES = 64 * 1024
MAX_HISTORY_MESSAGES = 100


def _wire_event(event: dict[str, object]) -> dict[str, object]:
    public_event = dict(event)
    if public_event.get("type") == "audio":
        data = public_event.get("data")
        if not isinstance(data, bytes):
            raise TypeError("audio events must carry PCM bytes")
        public_event["data"] = base64.b64encode(data).decode("ascii")
    return public_event


class VoiceWebSocketSession:
    """Bridges browser microphone PCM to Qwen3-ASR and Agent/TTS back to the browser."""

    def __init__(
        self,
        *,
        websocket: WebSocket,
        agent: VoiceAgent,
        asr_service: QwenASRService,
        settings: Settings,
    ) -> None:
        self.websocket = websocket
        self.agent = agent
        self.asr_service = asr_service
        self.settings = settings
        self.asr = None
        self.history: list[dict[str, str]] = []
        self.processing = False
        self.awaiting_resume = False
        self.resume_requested = False
        self.resume_after_processing = False
        self.clear_in_flight = False
        self.closed = False
        self.agent_task: asyncio.Task[None] | None = None
        self._client_send_lock = asyncio.Lock()
        self._asr_send_lock = asyncio.Lock()

    async def run(self) -> None:
        receiver_task: asyncio.Task[None] | None = None
        try:
            await self.websocket.accept()
            try:
                async with self.asr_service.open_realtime() as asr:
                    self.asr = asr
                    await self._send_client(
                        {
                            "type": "voice_ready",
                            "sample_rate": PCM_SAMPLE_RATE,
                            "channels": PCM_CHANNELS,
                            "bit_depth": PCM_BIT_DEPTH,
                            "language": self.settings.asr_language,
                            "decode_interval_ms": self.settings.asr_decode_interval_ms,
                            "silence_duration_ms": self.settings.asr_silence_duration_ms,
                        }
                    )
                    receiver_task = asyncio.create_task(
                        self._receive_asr(),
                        name="voice-asr-receiver",
                    )
                    await self._receive_client()
            except ASRError as exc:
                logger.warning("Qwen3-ASR voice session failed: %s", exc)
                await self._send_error(
                    source="asr",
                    code=exc.code or "asr_unavailable",
                    message=str(exc),
                )
            except WebSocketDisconnect:
                pass
        finally:
            self.closed = True
            await self._cancel_agent()
            if receiver_task is not None:
                receiver_task.cancel()
                await asyncio.gather(receiver_task, return_exceptions=True)
            if (
                self.websocket.application_state == WebSocketState.CONNECTED
                and self.websocket.client_state == WebSocketState.CONNECTED
            ):
                try:
                    await self.websocket.close()
                except Exception:
                    pass

    async def _send_client(self, payload: dict[str, object]) -> None:
        async with self._client_send_lock:
            if self.closed:
                return
            try:
                await self.websocket.send_json(payload)
            except (RuntimeError, WebSocketDisconnect, OSError):
                self.closed = True

    async def _send_error(self, *, source: str, code: str, message: str) -> None:
        await self._send_client(
            {
                "type": "error",
                "source": source,
                "code": code,
                "message": message,
            }
        )

    async def _receive_client(self) -> None:
        while not self.closed:
            message = await self.websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                await self._handle_audio_bytes(message["bytes"])
                continue
            text = message.get("text")
            if text is None:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                await self._send_error(
                    source="client",
                    code="invalid_json",
                    message="Voice control messages must be valid JSON.",
                )
                continue
            if not isinstance(event, dict):
                continue
            await self._handle_client_event(event)

    async def _handle_audio_bytes(self, pcm: bytes) -> None:
        if self.processing or self.awaiting_resume or self.closed or self.asr is None:
            return
        if not pcm:
            return
        if len(pcm) > MAX_CLIENT_AUDIO_CHUNK_BYTES:
            await self._send_error(
                source="client",
                code="audio_chunk_too_large",
                message=(
                    f"Audio chunks must be at most {MAX_CLIENT_AUDIO_CHUNK_BYTES} bytes."
                ),
            )
            return
        if len(pcm) % 2:
            await self._send_error(
                source="client",
                code="invalid_audio",
                message="PCM16 audio must contain complete 16-bit samples.",
            )
            return

        try:
            async with self._asr_send_lock:
                await self.asr.append_audio(pcm)
        except ASRError as exc:
            await self._send_error(
                source="asr",
                code=exc.code or "asr_audio_failed",
                message=str(exc),
            )

    async def _handle_client_event(self, event: dict[str, object]) -> None:
        event_type = event.get("type")
        if event_type == "session.init":
            self._replace_history(event.get("history"))
            await self._send_client({"type": "session.initialized"})
            return
        if event_type == "voice.cancel":
            await self._cancel_and_reset()
            return
        if event_type == "voice.resume":
            if self.processing:
                self.resume_after_processing = True
            else:
                await self._request_asr_resume(notify=True)
            return
        if event_type == "voice.clear":
            await self._clear_and_reset()
            return
        if event_type == "ping":
            await self._send_client({"type": "pong"})

    def _replace_history(self, raw_history: object) -> None:
        if self.processing or not isinstance(raw_history, list):
            return
        history: list[dict[str, str]] = []
        for item in raw_history[-self.settings.max_history_messages :]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role not in {"user", "assistant"} or not isinstance(content, str):
                continue
            content = content.strip()
            if not content or len(content) > self.settings.max_message_chars:
                continue
            history.append({"role": role, "content": content})
        self.history = history[-self.settings.max_history_messages :]

    async def _request_asr_resume(self, *, notify: bool = True) -> None:
        if self.asr is None:
            return
        if self.clear_in_flight:
            self.resume_requested = self.resume_requested or notify
            return
        self.awaiting_resume = True
        self.resume_requested = notify
        self.clear_in_flight = True
        try:
            async with self._asr_send_lock:
                await self.asr.clear()
        except ASRError as exc:
            self.awaiting_resume = False
            self.resume_requested = False
            self.clear_in_flight = False
            await self._send_error(
                source="asr",
                code=exc.code or "asr_clear_failed",
                message=str(exc),
            )

    async def _cancel_agent(self) -> None:
        task = self.agent_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.processing = False
        self.resume_after_processing = False
        self.agent_task = None

    async def _cancel_and_reset(self) -> None:
        await self._cancel_agent()
        await self._send_client({"type": "voice_cancelled"})
        await self._request_asr_resume(notify=True)

    async def _clear_and_reset(self) -> None:
        self.history.clear()
        await self._cancel_agent()
        await self._send_client({"type": "voice_cleared"})
        await self._request_asr_resume(notify=True)

    async def _receive_asr(self) -> None:
        try:
            while not self.closed:
                event = await self.asr.receive_event()
                await self._handle_asr_event(event)
        except asyncio.CancelledError:
            raise
        except ASRError as exc:
            if not self.closed:
                logger.warning("Qwen3-ASR realtime receive failed: %s", exc)
                await self._send_error(
                    source="asr",
                    code=exc.code or "asr_disconnected",
                    message=str(exc),
                )
        except Exception:
            if not self.closed:
                logger.exception("Unhandled Qwen3-ASR realtime receive error")
                await self._send_error(
                    source="asr",
                    code="asr_internal_error",
                    message="The ASR stream failed unexpectedly.",
                )

    async def _handle_asr_event(self, event: dict[str, object]) -> None:
        event_type = event.get("type")
        if event_type == "input_audio_buffer.cleared":
            self.clear_in_flight = False
            self.awaiting_resume = False
            notify = self.resume_requested
            self.resume_requested = False
            if notify:
                await self._send_client({"type": "voice_resumed"})
            return

        if event_type == "error":
            error = event.get("error")
            error = error if isinstance(error, dict) else {}
            await self._send_error(
                source="asr",
                code=str(error.get("code") or "asr_error"),
                message=str(error.get("message") or "Qwen3-ASR reported an error."),
            )
            return

        if self.awaiting_resume:
            return

        if event_type == "input_audio_buffer.speech_started":
            await self._send_client(
                {
                    "type": "voice_speech_started",
                    "segment_id": event.get("segment_id"),
                    "audio_start_ms": event.get("audio_start_ms"),
                }
            )
            return

        if event_type == "input_audio_buffer.speech_stopped":
            await self._send_client(
                {
                    "type": "voice_speech_stopped",
                    "segment_id": event.get("segment_id"),
                    "audio_end_ms": event.get("audio_end_ms"),
                }
            )
            return

        if event_type == "input_audio_buffer.committed":
            await self._send_client(
                {
                    "type": "voice_committed",
                    "segment_id": event.get("segment_id"),
                }
            )
            return

        if event_type != "transcription.segment":
            return

        text = str(event.get("text") or "").strip()
        is_final = bool(event.get("is_final"))
        if not is_final:
            if text:
                await self._send_client(
                    {
                        "type": "asr_partial",
                        "text": text,
                        "segment_id": event.get("segment_id"),
                        "audio_start_ms": event.get("audio_start_ms"),
                        "audio_end_ms": event.get("audio_end_ms"),
                        "language": event.get("language"),
                    }
                )
            return

        if not text or self.processing or self.awaiting_resume:
            return

        # Block more PCM before yielding to the client and starting the Agent turn.
        # The browser still has in-flight worklet messages when the final arrives.
        self.processing = True
        self.awaiting_resume = True
        self.resume_requested = False
        self.resume_after_processing = False
        await self._send_client(
            {
                "type": "asr_final",
                "text": text,
                "segment_id": event.get("segment_id"),
                "audio_start_ms": event.get("audio_start_ms"),
                "audio_end_ms": event.get("audio_end_ms"),
                "language": event.get("language"),
            }
        )
        if self.closed:
            return
        self._append_history("user", text)
        await self._start_agent_turn()

    def _append_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        self.history = self.history[-self.settings.max_history_messages :]

    async def _start_agent_turn(self) -> None:
        self.processing = True
        turn_id = uuid.uuid4().hex[:12]
        request_history = [dict(message) for message in self.history]
        self.agent_task = asyncio.create_task(
            self._run_agent_turn(request_history, turn_id),
            name=f"voice-agent-{turn_id}",
        )

    async def _run_agent_turn(
        self,
        history: list[dict[str, str]],
        turn_id: str,
    ) -> None:
        assistant_text: str | None = None
        cancelled = False
        try:
            async for event in self.agent.stream_turn(history, turn_id=turn_id):
                if event.get("type") == "tool_call":
                    arguments = event.get("arguments")
                    if isinstance(arguments, dict):
                        text = arguments.get("text")
                        if isinstance(text, str) and text.strip():
                            assistant_text = text.strip()
                await self._send_client(_wire_event(event))
            if assistant_text:
                self._append_history("assistant", assistant_text)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            logger.exception("Unhandled error in voice agent turn %s", turn_id)
            await self._send_error(
                source="agent",
                code="internal_error",
                message="The voice agent failed unexpectedly.",
            )
            await self._send_client({"type": "done", "turn_id": turn_id})
        finally:
            self.processing = False
            if self.agent_task is asyncio.current_task():
                self.agent_task = None
            if not cancelled and self.resume_after_processing and not self.closed:
                self.resume_after_processing = False
                await self._request_asr_resume(notify=True)


async def serve_voice_websocket(
    websocket: WebSocket,
    *,
    agent: VoiceAgent,
    asr_service: QwenASRService,
    settings: Settings,
) -> None:
    session = VoiceWebSocketSession(
        websocket=websocket,
        agent=agent,
        asr_service=asr_service,
        settings=settings,
    )
    await session.run()
