from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

import httpx


VOICES = (
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Dylan",
    "Eric",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
)

LANGUAGES = (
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
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?；;])")
_SOFT_BOUNDARY = re.compile(r"(?<=[，,、：:])")


class TTSError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def split_speech_text(text: str, max_chars: int = 120) -> list[str]:
    """Split long replies at punctuation so each request stays inside the KV budget."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    sentences = [part.strip() for part in _SENTENCE_BOUNDARY.split(normalized)]
    segments: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            segments.append(current)
            current = ""

    def append_piece(piece: str) -> None:
        nonlocal current
        piece = piece.strip()
        if not piece:
            return
        if current and len(current) + len(piece) > max_chars:
            flush()
        if len(piece) <= max_chars:
            separator = (
                " "
                if current
                and current[-1].isascii()
                and piece[0].isascii()
                else ""
            )
            current = f"{current}{separator}{piece}"
            return

        clauses = [item.strip() for item in _SOFT_BOUNDARY.split(piece)]
        for clause in clauses:
            if not clause:
                continue
            if current and len(current) + len(clause) > max_chars:
                flush()
            if len(clause) <= max_chars:
                separator = (
                    " "
                    if current
                    and current[-1].isascii()
                    and clause[0].isascii()
                    else ""
                )
                current = f"{current}{separator}{clause}"
                continue
            while len(clause) > max_chars:
                if current:
                    flush()
                segments.append(clause[:max_chars])
                clause = clause[max_chars:]
            current = clause

    for sentence in sentences:
        append_piece(sentence)
    flush()
    return segments


class QwenTTSService:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        default_voice: str,
        default_language: str,
        timeout_seconds: float = 120.0,
        max_concurrency: int = 1,
        health_timeout_seconds: float = 1.5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.default_voice = default_voice
        self.default_language = default_language
        self.health_timeout_seconds = health_timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            trust_env=False,
        )
        self._semaphore = asyncio.Semaphore(max_concurrency)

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
                and payload.get("running") is True,
                "status": payload.get("status", "unknown"),
                "running": payload.get("running"),
                "stages": payload.get("stages", []),
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "ok": False,
                "status": "unavailable",
                "error": str(exc),
            }

    async def stream(
        self,
        *,
        text: str,
        voice: str | None = None,
        language: str | None = None,
    ) -> AsyncIterator[bytes]:
        if not text.strip():
            raise TTSError("TTS text must not be empty")

        payload = {
            "model": self.model,
            "input": text.strip(),
            "voice": voice or self.default_voice,
            "language": language or self.default_language,
            "response_format": "pcm",
            "stream": True,
            "stream_format": "audio",
        }

        async with self._semaphore:
            try:
                async with self._client.stream("POST", "/v1/audio/speech", json=payload) as response:
                    if response.is_error:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        detail = body[:500] or response.reason_phrase
                        raise TTSError(
                            f"Qwen3-TTS returned HTTP {response.status_code}: {detail}",
                            status_code=response.status_code,
                        )

                    sample_rate = int(response.headers.get("X-Sample-Rate", "24000"))
                    channels = int(response.headers.get("X-Channels", "1"))
                    bit_depth = int(response.headers.get("X-Bit-Depth", "16"))
                    if (sample_rate, channels, bit_depth) != (24000, 1, 16):
                        raise TTSError(
                            "Unexpected Qwen3-TTS audio format: "
                            f"{sample_rate}Hz/{channels}ch/{bit_depth}bit"
                        )

                    async for chunk in response.aiter_bytes(chunk_size=1920):
                        if chunk:
                            yield chunk
            except httpx.HTTPError as exc:
                raise TTSError(f"Could not reach Qwen3-TTS at {self.base_url}: {exc}") from exc
