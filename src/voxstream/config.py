from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    app_host: str = "127.0.0.1"
    app_port: int = 8010

    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = 90.0

    tts_base_url: str = "http://127.0.0.1:8000"
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    tts_default_voice: str = "Ryan"
    tts_default_language: str = "Chinese"
    tts_timeout_seconds: float = 120.0
    tts_max_concurrency: int = 1
    tts_health_timeout_seconds: float = 1.5
    streaming_tts_enabled: bool = True
    streaming_tts_min_chars: int = 12
    streaming_tts_min_soft_chars: int = 12
    streaming_tts_max_chars: int = 120

    asr_base_url: str = "http://127.0.0.1:8001"
    asr_model: str = "Qwen/Qwen3-ASR-0.6B"
    asr_language: str = "Chinese"
    asr_decode_interval_ms: int = 200
    asr_vad_threshold: float = 0.5
    asr_prefix_padding_ms: int = 200
    asr_silence_duration_ms: int = 500
    asr_timeout_seconds: float = 120.0
    asr_connect_timeout_seconds: float = 5.0
    asr_health_timeout_seconds: float = 1.5

    max_history_messages: int = 24
    max_message_chars: int = 4000


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def load_settings() -> Settings:
    load_dotenv()
    streaming_tts_min_chars = max(
        1,
        _env_int("VOXSTREAM_STREAMING_TTS_MIN_CHARS", 12),
    )
    return Settings(
        app_host=os.getenv("VOXSTREAM_HOST", "127.0.0.1"),
        app_port=_env_int("VOXSTREAM_PORT", 8010),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL") or None,
        llm_model=os.getenv("LLM_MODEL", ""),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 90.0),
        tts_base_url=os.getenv("QWEN3_TTS_URL", "http://127.0.0.1:8000").rstrip("/"),
        tts_model=os.getenv(
            "QWEN3_TTS_MODEL",
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        ),
        tts_default_voice=os.getenv("QWEN3_TTS_VOICE", "Ryan"),
        tts_default_language=os.getenv("QWEN3_TTS_LANGUAGE", "Chinese"),
        tts_timeout_seconds=_env_float("QWEN3_TTS_TIMEOUT_SECONDS", 120.0),
        tts_max_concurrency=max(1, _env_int("QWEN3_TTS_MAX_CONCURRENCY", 1)),
        tts_health_timeout_seconds=_env_float(
            "QWEN3_TTS_HEALTH_TIMEOUT_SECONDS",
            1.5,
        ),
        streaming_tts_enabled=_env_bool("VOXSTREAM_STREAMING_TTS", True),
        streaming_tts_min_chars=streaming_tts_min_chars,
        streaming_tts_min_soft_chars=max(
            1,
            _env_int("VOXSTREAM_STREAMING_TTS_MIN_SOFT_CHARS", 12),
        ),
        streaming_tts_max_chars=max(
            streaming_tts_min_chars,
            _env_int("VOXSTREAM_STREAMING_TTS_MAX_CHARS", 120),
        ),
        asr_base_url=os.getenv("QWEN3_ASR_URL", "http://127.0.0.1:8001").rstrip("/"),
        asr_model=os.getenv("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"),
        asr_language=os.getenv("QWEN3_ASR_LANGUAGE", "Chinese"),
        asr_decode_interval_ms=_env_int("QWEN3_ASR_DECODE_INTERVAL_MS", 200),
        asr_vad_threshold=_env_float("QWEN3_ASR_VAD_THRESHOLD", 0.5),
        asr_prefix_padding_ms=_env_int("QWEN3_ASR_PREFIX_PADDING_MS", 200),
        asr_silence_duration_ms=_env_int("QWEN3_ASR_SILENCE_DURATION_MS", 500),
        asr_timeout_seconds=_env_float("QWEN3_ASR_TIMEOUT_SECONDS", 120.0),
        asr_connect_timeout_seconds=_env_float(
            "QWEN3_ASR_CONNECT_TIMEOUT_SECONDS",
            5.0,
        ),
        asr_health_timeout_seconds=_env_float(
            "QWEN3_ASR_HEALTH_TIMEOUT_SECONDS",
            1.5,
        ),
        max_history_messages=_env_int("VOXSTREAM_MAX_HISTORY_MESSAGES", 24),
        max_message_chars=_env_int("VOXSTREAM_MAX_MESSAGE_CHARS", 4000),
    )


def get_settings() -> Settings:
    return load_settings()
