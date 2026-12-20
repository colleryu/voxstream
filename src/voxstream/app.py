from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from .agent import VoiceAgent
from .asr import QwenASRService
from .config import Settings, load_settings
from .speech import LANGUAGES, VOICES, QwenTTSService
from .voice_session import serve_voice_websocket

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1, max_length=100)


def create_app(
    settings: Settings | None = None,
    *,
    agent: VoiceAgent | None = None,
    tts_service: QwenTTSService | None = None,
    asr_service: QwenASRService | None = None,
) -> FastAPI:
    app_settings = settings or load_settings()
    owns_agent = agent is None
    owns_tts = tts_service is None and agent is None
    owns_asr = asr_service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime_tts = tts_service
        runtime_agent = agent
        runtime_asr = asr_service

        if runtime_asr is None:
            runtime_asr = QwenASRService(
                base_url=app_settings.asr_base_url,
                model=app_settings.asr_model,
                language=app_settings.asr_language,
                decode_interval_ms=app_settings.asr_decode_interval_ms,
                threshold=app_settings.asr_vad_threshold,
                prefix_padding_ms=app_settings.asr_prefix_padding_ms,
                silence_duration_ms=app_settings.asr_silence_duration_ms,
                timeout_seconds=app_settings.asr_timeout_seconds,
                connect_timeout_seconds=app_settings.asr_connect_timeout_seconds,
                health_timeout_seconds=app_settings.asr_health_timeout_seconds,
            )

        if runtime_tts is None and runtime_agent is None:
            runtime_tts = QwenTTSService(
                base_url=app_settings.tts_base_url,
                model=app_settings.tts_model,
                default_voice=app_settings.tts_default_voice,
                default_language=app_settings.tts_default_language,
                timeout_seconds=app_settings.tts_timeout_seconds,
                max_concurrency=app_settings.tts_max_concurrency,
                health_timeout_seconds=app_settings.tts_health_timeout_seconds,
            )

        if runtime_agent is None:
            if not app_settings.llm_api_key:
                raise RuntimeError("LLM_API_KEY is not configured")
            if not app_settings.llm_model:
                raise RuntimeError("LLM_MODEL is not configured")
            llm_client = AsyncOpenAI(
                api_key=app_settings.llm_api_key,
                base_url=app_settings.llm_base_url,
                timeout=app_settings.llm_timeout_seconds,
            )
            runtime_agent = VoiceAgent(
                settings=app_settings,
                llm_client=llm_client,
                tts_service=runtime_tts,
                owns_llm_client=True,
            )

        app.state.settings = app_settings
        app.state.tts_service = runtime_tts
        app.state.asr_service = runtime_asr
        app.state.agent = runtime_agent
        yield
        if owns_tts and runtime_tts is not None:
            await runtime_tts.aclose()
        if owns_asr and runtime_asr is not None:
            await runtime_asr.aclose()
        if owns_agent and runtime_agent is not None:
            await runtime_agent.aclose()

    app = FastAPI(
        title="VoxStream",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.agent = agent
    app.state.tts_service = tts_service
    app.state.asr_service = asr_service

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, object]:
        current_settings: Settings = request.app.state.settings
        current_tts: QwenTTSService | None = request.app.state.tts_service
        current_asr: QwenASRService | None = request.app.state.asr_service
        tts_health = (
            await current_tts.health()
            if current_tts is not None
            else {"ok": False, "status": "unavailable"}
        )
        asr_health = (
            await current_asr.health()
            if current_asr is not None
            else {"ok": False, "status": "unavailable"}
        )
        llm_ready = bool(current_settings.llm_api_key and current_settings.llm_model)
        return {
            "ok": llm_ready
            and bool(tts_health.get("ok"))
            and bool(asr_health.get("ok")),
            "llm": {
                "configured": llm_ready,
                "model": current_settings.llm_model,
                "base_url": current_settings.llm_base_url,
                "tool": "speak_reply",
            },
            "tts": {
                "url": current_settings.tts_base_url,
                "model": current_settings.tts_model,
                "default_voice": current_settings.tts_default_voice,
                "default_language": current_settings.tts_default_language,
                "voices": VOICES,
                "languages": LANGUAGES,
                **tts_health,
            },
            "asr": {
                "url": current_settings.asr_base_url,
                "model": current_settings.asr_model,
                "language": current_settings.asr_language,
                "realtime": True,
                "input_audio_format": "pcm16",
                "sample_rate": 16000,
                "decode_interval_ms": current_settings.asr_decode_interval_ms,
                "threshold": current_settings.asr_vad_threshold,
                "prefix_padding_ms": current_settings.asr_prefix_padding_ms,
                "silence_duration_ms": current_settings.asr_silence_duration_ms,
                **asr_health,
            },
        }

    @app.websocket("/api/voice/stream")
    async def voice_stream(websocket: WebSocket) -> None:
        runtime_agent: VoiceAgent | None = websocket.app.state.agent
        runtime_asr: QwenASRService | None = websocket.app.state.asr_service
        if runtime_agent is None or runtime_asr is None:
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "error",
                    "source": "server",
                    "code": "service_unavailable",
                    "message": "The voice pipeline is not ready.",
                }
            )
            await websocket.close(code=1011)
            return
        await serve_voice_websocket(
            websocket,
            agent=runtime_agent,
            asr_service=runtime_asr,
            settings=websocket.app.state.settings,
        )

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        current_settings: Settings = request.app.state.settings
        history = prepare_history(payload, current_settings)
        runtime_agent: VoiceAgent | None = request.app.state.agent
        if runtime_agent is None:
            raise HTTPException(status_code=503, detail="Agent is not ready")

        turn_id = uuid.uuid4().hex[:12]

        async def event_stream():
            done_sent = False
            try:
                async for event in runtime_agent.stream_turn(
                    history,
                    turn_id=turn_id,
                ):
                    if event.get("type") == "done":
                        done_sent = True
                    yield encode_event(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error while streaming turn %s", turn_id)
                yield encode_event(
                    {
                        "type": "error",
                        "code": "internal_error",
                        "message": "The voice stream failed unexpectedly.",
                    }
                )
                if not done_sent:
                    yield encode_event({"type": "done", "turn_id": turn_id})

        return StreamingResponse(
            event_stream(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def prepare_history(
    payload: ChatRequest,
    settings: Settings,
) -> list[dict[str, str]]:
    if not payload.messages or payload.messages[-1].role != "user":
        raise HTTPException(
            status_code=422,
            detail="The final message must be from the user.",
        )

    messages = payload.messages[-settings.max_history_messages :]
    history: list[dict[str, str]] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="Messages cannot be blank.")
        if len(content) > settings.max_message_chars:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Each message must be at most {settings.max_message_chars} "
                    "characters."
                ),
            )
        history.append({"role": message.role, "content": content})
    return history


def encode_event(event: dict[str, object]) -> str:
    public_event = dict(event)
    if public_event.get("type") == "audio":
        data = public_event.get("data")
        if not isinstance(data, bytes):
            raise TypeError("audio events must carry PCM bytes")
        public_event["data"] = base64.b64encode(data).decode("ascii")
    return json.dumps(public_event, ensure_ascii=False, separators=(",", ":")) + "\n"


app = create_app()
