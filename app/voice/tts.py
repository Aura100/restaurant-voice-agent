import asyncio
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.agent.prompt import detect_language
from app.core.config import Settings
from app.voice.audio import (
    DEFAULT_SAMPLE_RATE,
    chunk_pcm_frames,
    resample_pcm16_mono,
    strip_wav_header_if_present,
    synthesize_speech_like_pcm,
)

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟\n])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,،;؛:])\s+")


def split_into_speakable_chunks(
    text: str, min_chars: int = 18, max_chars: int = 150
) -> list[str]:
    """Split bilingual Arabic/English replies into low-TTFB, natural prosody speech segments."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    pieces: list[str] = []
    for sent in raw_sentences:
        if len(sent) <= max_chars:
            pieces.append(sent)
        else:
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
            for cl in clauses:
                pieces.append(cl)

    merged: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) < min_chars or (len(buf) + 1 + len(piece) <= min_chars + 16):
            buf = f"{buf} {piece}"
        else:
            merged.append(buf)
            buf = piece
    if buf:
        merged.append(buf)
    return merged


@dataclass(slots=True)
class TTSChunk:
    audio_pcm: bytes
    sample_rate: int = DEFAULT_SAMPLE_RATE
    segment_index: int = 0
    text_segment: str = ""


class StreamingTTSProvider(Protocol):
    name: str

    def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncIterator[TTSChunk]: ...


class HamsaStreamingTTS:
    """Streaming Egyptian Arabic ('egy') & English TTS via Hamsa (/v1/realtime/tts-stream)."""

    name = "hamsa"

    def __init__(
        self,
        api_key: str,
        voice_ar: str = "Mariam",
        voice_en: str = "Emma",
        model: str = "",
        endpoint: str = "https://api.tryhamsa.com/v1/realtime/tts-stream",
    ) -> None:
        if not api_key:
            raise ValueError("TTS_API_KEY is required when TTS_PROVIDER=hamsa")
        self._api_key = api_key
        self._voice_ar = voice_ar or "Mariam"
        self._voice_en = voice_en or "Emma"
        self._model = model
        self._endpoint = endpoint

    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncIterator[TTSChunk]:
        segments = split_into_speakable_chunks(text)
        if not segments:
            return

        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=20.0) as client:
            for seg_idx, segment in enumerate(segments):
                seg_lang = (
                    "ar"
                    if detect_language(segment) == "ar" or language.startswith("ar")
                    else "en"
                )
                if not any("\u0600" <= c <= "\u06ff" for c in segment) and language.startswith(
                    "en"
                ):
                    seg_lang = "en"

                if seg_lang == "ar":
                    payload = {
                        "text": segment,
                        "speaker": self._voice_ar,
                        "dialect": "egy",
                        "languageId": "ar",
                        "model": self._model or "default",
                        "mulaw": False,
                        "sampleRate": "16k",
                    }
                else:
                    payload = {
                        "text": segment,
                        "speaker": self._voice_en,
                        "dialect": "en",
                        "languageId": "en",
                        "model": self._model or "hamsa-tts-en",
                        "mulaw": False,
                        "sampleRate": "16k",
                    }

                async with client.stream(
                    "POST", self._endpoint, headers=headers, json=payload
                ) as resp:
                    resp.raise_for_status()
                    first_chunk = True
                    header_buf = bytearray()
                    carry = b""

                    async for raw in resp.aiter_bytes(chunk_size=2560):
                        if not raw:
                            continue
                        if first_chunk:
                            header_buf.extend(raw)
                            if len(header_buf) < 44:
                                continue
                            first_chunk = False
                            data = strip_wav_header_if_present(bytes(header_buf))
                            header_buf.clear()
                        else:
                            data = raw

                        data = carry + data
                        if len(data) % 2 == 1:
                            carry = data[-1:]
                            data = data[:-1]
                        else:
                            carry = b""

                        if not data:
                            continue
                        if sample_rate != 16000:
                            data = resample_pcm16_mono(data, src_rate=16000, dst_rate=sample_rate)
                        yield TTSChunk(
                            audio_pcm=data,
                            sample_rate=sample_rate,
                            segment_index=seg_idx,
                            text_segment=segment,
                        )

                    if header_buf:
                        data = strip_wav_header_if_present(bytes(header_buf))
                        even = len(data) & ~1
                        if even > 0:
                            pcm = data[:even]
                            if sample_rate != 16000:
                                pcm = resample_pcm16_mono(pcm, 16000, sample_rate)
                            yield TTSChunk(
                                audio_pcm=pcm,
                                sample_rate=sample_rate,
                                segment_index=seg_idx,
                                text_segment=segment,
                            )


class ElevenLabsStreamingTTS:
    """Ultra-low-latency multilingual streaming TTS via ElevenLabs Flash v2.5 (pcm_16000)."""

    name = "elevenlabs"

    def __init__(
        self,
        api_key: str,
        voice_id_ar: str = "JBFqnCBsd6RMkjVDRZzb",
        voice_id_en: str = "JBFqnCBsd6RMkjVDRZzb",
        model: str = "eleven_flash_v2_5",
    ) -> None:
        if not api_key:
            raise ValueError("TTS_API_KEY is required when TTS_PROVIDER=elevenlabs")
        self._api_key = api_key
        self._voice_id_ar = voice_id_ar
        self._voice_id_en = voice_id_en
        self._model = model or "eleven_flash_v2_5"

    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncIterator[TTSChunk]:
        segments = split_into_speakable_chunks(text)
        if not segments:
            return

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            for seg_idx, segment in enumerate(segments):
                is_ar = detect_language(segment) == "ar" or (
                    language.startswith("ar")
                    and not any("a" <= c.lower() <= "z" for c in segment)
                )
                voice_id = self._voice_id_ar if is_ar else self._voice_id_en
                url = (
                    f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
                    "?output_format=pcm_16000&optimize_streaming_latency=3"
                )
                payload = {
                    "text": segment,
                    "model_id": self._model,
                    "language_code": "ar" if is_ar else "en",
                }
                carry = b""
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    async for raw in resp.aiter_bytes(chunk_size=2560):
                        if not raw:
                            continue
                        data = carry + raw
                        if len(data) % 2 == 1:
                            carry = data[-1:]
                            data = data[:-1]
                        else:
                            carry = b""
                        if not data:
                            continue
                        if sample_rate != 16000:
                            data = resample_pcm16_mono(data, 16000, sample_rate)
                        yield TTSChunk(
                            audio_pcm=data,
                            sample_rate=sample_rate,
                            segment_index=seg_idx,
                            text_segment=segment,
                        )


class OpenAIStreamingTTS:
    """Streaming Arabic & English TTS via OpenAI gpt-4o-mini-tts (24kHz PCM -> target PCM)."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        voice: str = "alloy",
        model: str = "gpt-4o-mini-tts",
    ) -> None:
        if not api_key:
            raise ValueError("TTS_API_KEY or OPENAI_API_KEY is required when TTS_PROVIDER=openai")
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._voice = voice or "alloy"
        self._model = model or "gpt-4o-mini-tts"

    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncIterator[TTSChunk]:
        segments = split_into_speakable_chunks(text)
        if not segments:
            return

        instructions = (
            "Speak in warm, natural polite Egyptian Arabic as a helpful Cairo restaurant assistant."
            if language.startswith("ar")
            else "Speak warmly, clearly, and naturally as a restaurant voice assistant."
        )
        for seg_idx, segment in enumerate(segments):
            carry = b""
            async with self._client.audio.speech.with_streaming_response.create(
                model=self._model,
                voice=self._voice,
                input=segment,
                instructions=instructions,
                response_format="pcm",
            ) as response:
                async for raw in response.iter_bytes(chunk_size=3840):
                    if not raw:
                        continue
                    data = carry + raw
                    if len(data) % 2 == 1:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if not data:
                        continue
                    pcm = resample_pcm16_mono(data, src_rate=24000, dst_rate=sample_rate)
                    if pcm:
                        yield TTSChunk(
                            audio_pcm=pcm,
                            sample_rate=sample_rate,
                            segment_index=seg_idx,
                            text_segment=segment,
                        )


class MockStreamingTTS:
    """Offline streaming TTS emitting 40ms voice-cadenced PCM frames with cancellable pacing."""

    name = "mock"

    def __init__(self, chunk_delay_ms: float = 4.0, frame_ms: int = 40) -> None:
        self._chunk_delay_ms = max(0.0, chunk_delay_ms)
        self._frame_ms = frame_ms

    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncIterator[TTSChunk]:
        segments = split_into_speakable_chunks(text)
        for seg_idx, segment in enumerate(segments):
            seg_lang = "ar" if detect_language(segment) == "ar" else language
            pcm = synthesize_speech_like_pcm(segment, language=seg_lang, sample_rate=sample_rate)
            frames = chunk_pcm_frames(
                pcm, frame_ms=self._frame_ms, sample_rate=sample_rate, pad_last=True
            )
            for frame in frames:
                if self._chunk_delay_ms > 0:
                    await asyncio.sleep(self._chunk_delay_ms / 1000.0)
                else:
                    await asyncio.sleep(0)
                yield TTSChunk(
                    audio_pcm=frame,
                    sample_rate=sample_rate,
                    segment_index=seg_idx,
                    text_segment=segment,
                )


def resolve_tts_provider_info(settings: Settings) -> tuple[str, bool]:
    """Return (effective_provider, fallback_to_mock_active)."""
    configured = settings.tts_provider
    if configured == "mock":
        return "mock", False
    key = settings.tts_api_key or (
        settings.openai_api_key if configured == "openai" else ""
    )
    if not key and settings.voice_auto_mock_fallback:
        return "mock", True
    return configured, False


def build_tts_provider(settings: Settings, *, mock_chunk_delay_ms: float = 8.0) -> StreamingTTSProvider:
    effective, is_fallback = resolve_tts_provider_info(settings)
    if is_fallback:
        logger.warning(
            "TTS_PROVIDER=%s configured without API key; falling back to MockStreamingTTS",
            settings.tts_provider,
        )
    if effective == "hamsa":
        return HamsaStreamingTTS(
            api_key=settings.tts_api_key,
            voice_ar=settings.tts_voice_ar,
            voice_en=settings.tts_voice_en,
            model=settings.tts_model,
        )
    if effective == "elevenlabs":
        return ElevenLabsStreamingTTS(
            api_key=settings.tts_api_key,
            voice_id_ar=settings.elevenlabs_voice_id_ar,
            voice_id_en=settings.elevenlabs_voice_id_en,
            model=settings.tts_model or "eleven_flash_v2_5",
        )
    if effective == "openai":
        return OpenAIStreamingTTS(
            api_key=settings.tts_api_key or settings.openai_api_key,
            voice=settings.openai_tts_voice,
            model=settings.tts_model or "gpt-4o-mini-tts",
        )
    return MockStreamingTTS(chunk_delay_ms=mock_chunk_delay_ms)
