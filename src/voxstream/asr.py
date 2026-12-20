from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

PCM_SAMPLE_RATE = 16_000
PCM_CHANNELS = 1
PCM_BIT_DEPTH = 16
MIN_DECODE_INTERVAL_MS = 200
VAD_FRAME_MS = 32


class ASRError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _realtime_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.startswith("http://"):
        base_url = "ws://" + base_url.removeprefix("http://")
    elif base_url.startswith("https://"):
        base_url = "wss://" + base_url.removeprefix("https://")
    elif not base_url.startswith(("ws://", "wss://")):
        raise ASRError("Qwen3-ASR URL must use http(s) or ws(s)")

    parts = urlsplit(base_url)
    path = f"{parts.path.rstrip('/')}/v1/realtime"
    query = urlencode({"intent": "transcription"})
    return urlunsplit((parts.scheme, parts.netloc, path, query, ""))


class QwenASRRealtimeSession:
    """Persistent OpenAI Realtime transcription session backed by Qwen3-ASR."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        language: str,
        decode_interval_ms: int,
        threshold: float,
        prefix_padding_ms: int,
        silence_duration_ms: int,
        connect_timeout_seconds: float,
        max_message_bytes: int,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.language = language
        self.decode_interval_ms = decode_interval_ms
        self.threshold = threshold
        self.prefix_padding_ms = prefix_padding_ms
        self.silence_duration_ms = silence_duration_ms
        self.connect_timeout_seconds = connect_timeout_seconds
        self.max_message_bytes = max_message_bytes
        self._websocket = None
        self._send_lock = asyncio.Lock()

    def session_update_payload(self) -> dict[str, object]:
        return {
            "type": "session.update",
            "session": {
                "language": self.language,
                "decode_interval_ms": self.decode_interval_ms,
                "input_audio_format": "pcm16",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": self.threshold,
                    "prefix_padding_ms": self.prefix_padding_ms,
                    "silence_duration_ms": self.silence_duration_ms,
                },
            },
        }

    async def connect(self) -> None:
        if self._websocket is not None:
            return
        try:
            self._websocket = await connect(
                _realtime_url(self.base_url),
                proxy=None,
                open_timeout=self.connect_timeout_seconds,
                max_size=self.max_message_bytes,
            )
        except Exception as exc:
            raise ASRError(
                f"Could not connect to Qwen3-ASR at {self.base_url}: {exc}",
                code="asr_unavailable",
            ) from exc

        try:
            await self._wait_for_event("session.created")
            await self._send_json(self.session_update_payload())
            await self._wait_for_event("session.updated")
        except Exception:
            await self.close()
            raise

    async def _wait_for_event(self, expected_type: str) -> dict[str, object]:
        while True:
            event = await self.receive_event()
            event_type = event.get("type")
            if event_type == expected_type:
                return event
            if event_type == "error":
                error = event.get("error")
                message = (
                    error.get("message")
                    if isinstance(error, dict)
                    else "Qwen3-ASR rejected the session."
                )
                code = error.get("code") if isinstance(error, dict) else None
                raise ASRError(
                    str(message),
                    code=str(code) if code else "asr_session_failed",
                )

    async def _send_json(self, payload: dict[str, object]) -> None:
        if self._websocket is None:
            raise ASRError("Qwen3-ASR realtime session is not connected")
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        async with self._send_lock:
            try:
                await self._websocket.send(raw)
            except ConnectionClosed as exc:
                raise ASRError(
                    f"Qwen3-ASR realtime connection closed: {exc}",
                    code="asr_disconnected",
                ) from exc

    async def append_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        if len(pcm16) % 2:
            raise ASRError(
                "PCM16 audio must contain complete 16-bit samples.",
                code="invalid_audio",
            )
        await self._send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm16).decode("ascii"),
            }
        )

    async def clear(self) -> None:
        await self._send_json({"type": "input_audio_buffer.clear"})

    async def receive_event(self) -> dict[str, object]:
        if self._websocket is None:
            raise ASRError("Qwen3-ASR realtime session is not connected")
        try:
            raw = await self._websocket.recv()
        except ConnectionClosed as exc:
            raise ASRError(
                f"Qwen3-ASR realtime connection closed: {exc}",
                code="asr_disconnected",
            ) from exc

        try:
            event = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ASRError(
                "Qwen3-ASR returned invalid JSON.",
                code="invalid_asr_response",
            ) from exc
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ASRError(
                "Qwen3-ASR returned an invalid realtime event.",
                code="invalid_asr_response",
            )
        return event

    async def close(self) -> None:
        websocket = self._websocket
        self._websocket = None
        if websocket is not None:
            try:
                await websocket.close()
            except Exception:
                pass


class QwenASRService:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        language: str = "Chinese",
        decode_interval_ms: int = 200,
        threshold: float = 0.5,
        prefix_padding_ms: int = 200,
        silence_duration_ms: int = 500,
        timeout_seconds: float = 120.0,
        connect_timeout_seconds: float = 5.0,
        health_timeout_seconds: float = 1.5,
        max_message_bytes: int = 16 * 1024 * 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if decode_interval_ms < MIN_DECODE_INTERVAL_MS:
            raise ValueError(
                f"decode_interval_ms must be at least {MIN_DECODE_INTERVAL_MS}"
            )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if prefix_padding_ms < 0:
            raise ValueError("prefix_padding_ms must not be negative")
        if silence_duration_ms <= 0:
            raise ValueError("silence_duration_ms must be positive")
        if prefix_padding_ms + VAD_FRAME_MS > silence_duration_ms:
            raise ValueError(
                "prefix_padding_ms must be at most silence_duration_ms minus "
                f"{VAD_FRAME_MS} ms"
            )

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.language = language
        self.decode_interval_ms = decode_interval_ms
        self.threshold = threshold
        self.prefix_padding_ms = prefix_padding_ms
        self.silence_duration_ms = silence_duration_ms
        self.timeout_seconds = timeout_seconds
        self.connect_timeout_seconds = connect_timeout_seconds
        self.health_timeout_seconds = health_timeout_seconds
        self.max_message_bytes = max_message_bytes
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            trust_env=False,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> dict[str, object]:
        try:
            response = await self._client.get(
                "/health",
                timeout=self.health_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            return {
                "ok": payload.get("status") == "healthy"
                and payload.get("running") is True
                and "asr" in payload.get("stages", []),
                "status": payload.get("status", "unknown"),
                "running": payload.get("running"),
                "stages": payload.get("stages", []),
                "total_requests": payload.get("total_requests"),
                "pending_completions": payload.get("pending_completions"),
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "ok": False,
                "status": "unavailable",
                "error": str(exc),
            }

    async def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "audio.wav",
        content_type: str = "audio/wav",
        language: str | None = None,
    ) -> dict[str, object]:
        if not audio:
            raise ASRError("ASR audio must not be empty", code="empty_audio")
        try:
            response = await self._client.post(
                "/v1/audio/transcriptions",
                data={
                    "model": self.model,
                    "response_format": "json",
                    "language": language or self.language,
                },
                files={"file": (filename, audio, content_type)},
            )
            if response.is_error:
                detail = response.text[:500] or response.reason_phrase
                raise ASRError(
                    f"Qwen3-ASR returned HTTP {response.status_code}: {detail}",
                    code="asr_request_failed",
                    status_code=response.status_code,
                )
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("transcription response must be a JSON object")
            return payload
        except httpx.HTTPError as exc:
            raise ASRError(
                f"Could not reach Qwen3-ASR at {self.base_url}: {exc}",
                code="asr_unavailable",
            ) from exc
        except ValueError as exc:
            raise ASRError(
                "Qwen3-ASR returned an invalid transcription response.",
                code="invalid_asr_response",
            ) from exc

    @asynccontextmanager
    async def open_realtime(self) -> AsyncIterator[QwenASRRealtimeSession]:
        session = QwenASRRealtimeSession(
            base_url=self.base_url,
            model=self.model,
            language=self.language,
            decode_interval_ms=self.decode_interval_ms,
            threshold=self.threshold,
            prefix_padding_ms=self.prefix_padding_ms,
            silence_duration_ms=self.silence_duration_ms,
            connect_timeout_seconds=self.connect_timeout_seconds,
            max_message_bytes=self.max_message_bytes,
        )
        await session.connect()
        try:
            yield session
        finally:
            await session.close()
