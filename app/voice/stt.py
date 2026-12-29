import asyncio
import base64
import contextlib
import io
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import websockets

from app.agent.prompt import detect_language
from app.core.config import Settings
from app.voice.audio import DEFAULT_SAMPLE_RATE, pcm16_duration_ms, pcm16_to_wav

logger = logging.getLogger(__name__)

# Restaurant vocabulary biasing terms for Egyptian Arabic & English code-switching
RESTAURANT_CONTEXT_TERMS = [
    "مشويات المحروسة",
    "El-Mahrusa Grill",
    "شاورما فراخ",
    "كفتة مشوية",
    "حواوشي",
    "ريش ضاني",
    "طحينة",
    "ثومية",
    "موتزاريلا",
    "عيش سوري",
    "عيش بلدي",
    "مدينة نصر",
    "المعادي",
    "الزمالك",
    "مصر الجديدة",
    "ربع كيلو",
    "نص كيلو",
]


@dataclass(slots=True)
class STTEvent:
    text: str
    is_final: bool
    language: str
    confidence: float = 1.0
    provider: str = ""


PartialCallback = Callable[[STTEvent], Awaitable[None]]


class STTStreamSession(Protocol):
    async def push_audio(self, pcm_chunk: bytes) -> None: ...

    async def finalize(self) -> STTEvent: ...

    async def cancel(self) -> None: ...


class StreamingSTTProvider(Protocol):
    name: str

    async def open_stream(
        self,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_partial: PartialCallback | None = None,
    ) -> STTStreamSession: ...

    async def transcribe_utterance(
        self,
        pcm_bytes: bytes,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> STTEvent: ...


def _normalize_lang_code(raw: str | None, fallback: str = "ar") -> str:
    if not raw:
        return "ar" if fallback.startswith("ar") else "en"
    low = raw.lower()
    if low.startswith("ar") or low in {"egy", "ar-eg"}:
        return "ar"
    if low.startswith("en"):
        return "en"
    return "ar" if fallback.startswith("ar") else "en"


class _SonioxStreamSession:
    def __init__(
        self,
        *,
        ws_url: str,
        api_key: str,
        model: str,
        language_hint: str,
        sample_rate: int,
        on_partial: PartialCallback | None,
    ) -> None:
        self._ws_url = ws_url
        self._api_key = api_key
        self._model = model
        self._language_hint = language_hint
        self._sample_rate = sample_rate
        self._on_partial = on_partial

        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._final_tokens: list[str] = []
        self._non_final_tokens: list[str] = []
        self._detected_lang: str = _normalize_lang_code(language_hint)
        self._confidences: list[float] = []
        self._finished_event = asyncio.Event()
        self._closed = False

    async def connect(self) -> None:
        self._ws = await websockets.connect(
            self._ws_url,
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            open_timeout=8,
            close_timeout=4,
        )
        hints = ["ar", "en"] if self._language_hint.startswith("ar") else ["en", "ar"]
        start_msg = {
            "model": self._model,
            "audio_format": "pcm_s16le",
            "sample_rate": self._sample_rate,
            "num_channels": 1,
            "language_hints": hints,
            "enable_language_identification": True,
            "enable_endpoint_detection": True,
            "context": {
                "general": [
                    {"key": "domain", "value": "Egyptian Restaurant Ordering"},
                    {"key": "dialect", "value": "Egyptian Arabic (ar-EG) and English"},
                ],
                "terms": RESTAURANT_CONTEXT_TERMS,
            },
        }
        await self._ws.send(json.dumps(start_msg, ensure_ascii=False))
        self._reader_task = asyncio.create_task(self._reader_loop())

    async def _reader_loop(self) -> None:
        try:
            async for raw_msg in self._ws:
                if isinstance(raw_msg, bytes):
                    continue
                payload = json.loads(raw_msg)
                if payload.get("error_code"):
                    logger.warning(
                        "Soniox STT error (%s): %s",
                        payload.get("error_code"),
                        payload.get("error_message"),
                    )
                    break

                self._non_final_tokens.clear()
                for tok in payload.get("tokens", []):
                    txt = tok.get("text", "")
                    if not txt or txt == "<end>":
                        continue
                    tok_lang = tok.get("language")
                    if tok_lang:
                        self._detected_lang = _normalize_lang_code(tok_lang, self._detected_lang)
                    conf = tok.get("confidence")
                    if isinstance(conf, int | float):
                        self._confidences.append(float(conf))
                    if tok.get("is_final"):
                        self._final_tokens.append(txt)
                    else:
                        self._non_final_tokens.append(txt)

                combined = "".join(self._final_tokens + self._non_final_tokens).strip()
                if combined and self._on_partial is not None and not payload.get("finished"):
                    lang = (
                        "ar"
                        if detect_language(combined) == "ar"
                        else self._detected_lang
                    )
                    await self._on_partial(
                        STTEvent(
                            text=combined,
                            is_final=False,
                            language=lang,
                            provider="soniox",
                        )
                    )

                if payload.get("finished"):
                    break
        except Exception as exc:
            logger.debug("Soniox reader finished: %s", exc)
        finally:
            self._finished_event.set()

    async def push_audio(self, pcm_chunk: bytes) -> None:
        if self._closed or self._ws is None or not pcm_chunk:
            return
        await self._ws.send(pcm_chunk)

    async def finalize(self) -> STTEvent:
        if not self._closed and self._ws is not None:
            with contextlib.suppress(Exception):
                # Empty text frame gracefully terminates a Soniox stream
                await self._ws.send("")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._finished_event.wait(), timeout=3.5)

        await self.cancel()
        text = "".join(self._final_tokens + self._non_final_tokens).strip()
        lang = detect_language(text) if text else _normalize_lang_code(self._language_hint)
        avg_conf = (
            round(sum(self._confidences) / len(self._confidences), 3)
            if self._confidences
            else 1.0
        )
        return STTEvent(
            text=text,
            is_final=True,
            language=lang,
            confidence=avg_conf,
            provider="soniox",
        )

    async def cancel(self) -> None:
        self._closed = True
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None


class SonioxStreamingSTT:
    """Real-time WebSocket STT via Soniox (supports Egyptian Arabic + English code-switching)."""

    name = "soniox"

    def __init__(
        self,
        api_key: str,
        model: str = "stt-rt-v6",
        ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket",
    ) -> None:
        if not api_key:
            raise ValueError("STT_API_KEY is required when STT_PROVIDER=soniox")
        self._api_key = api_key
        self._model = model or "stt-rt-v6"
        self._ws_url = ws_url

    async def open_stream(
        self,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_partial: PartialCallback | None = None,
    ) -> STTStreamSession:
        sess = _SonioxStreamSession(
            ws_url=self._ws_url,
            api_key=self._api_key,
            model=self._model,
            language_hint=language_hint,
            sample_rate=sample_rate,
            on_partial=on_partial,
        )
        await sess.connect()
        return sess

    async def transcribe_utterance(
        self,
        pcm_bytes: bytes,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> STTEvent:
        stream = await self.open_stream(language_hint=language_hint, sample_rate=sample_rate)
        try:
            # Send in 64KB blocks
            for offset in range(0, len(pcm_bytes), 65536):
                await stream.push_audio(pcm_bytes[offset : offset + 65536])
            return await stream.finalize()
        finally:
            await stream.cancel()


class _BufferedUtteranceStreamSession:
    """Adapts fast utterance-based HTTP STT engines (Hamsa S4 / OpenAI) to STTStreamSession."""

    def __init__(
        self,
        provider: StreamingSTTProvider,
        *,
        language_hint: str,
        sample_rate: int,
    ) -> None:
        self._provider = provider
        self._language_hint = language_hint
        self._sample_rate = sample_rate
        self._buf = bytearray()
        self._cancelled = False

    async def push_audio(self, pcm_chunk: bytes) -> None:
        if not self._cancelled and pcm_chunk:
            self._buf.extend(pcm_chunk)

    async def finalize(self) -> STTEvent:
        if self._cancelled or not self._buf:
            return STTEvent(
                text="",
                is_final=True,
                language=_normalize_lang_code(self._language_hint),
                provider=self._provider.name,
            )
        pcm = bytes(self._buf)
        self._buf.clear()
        return await self._provider.transcribe_utterance(
            pcm,
            language_hint=self._language_hint,
            sample_rate=self._sample_rate,
        )

    async def cancel(self) -> None:
        self._cancelled = True
        self._buf.clear()


class HamsaStreamingSTT:
    """Arabic dialect & English real-time STT using Hamsa S4 (/v1/realtime/stt)."""

    name = "hamsa"

    def __init__(
        self,
        api_key: str,
        model: str = "s4",
        endpoint: str = "https://api.tryhamsa.com/v1/realtime/stt",
    ) -> None:
        if not api_key:
            raise ValueError("STT_API_KEY is required when STT_PROVIDER=hamsa")
        self._api_key = api_key
        self._model = model or "s4"
        self._endpoint = endpoint

    async def open_stream(
        self,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_partial: PartialCallback | None = None,
    ) -> STTStreamSession:
        return _BufferedUtteranceStreamSession(
            self,
            language_hint=language_hint,
            sample_rate=sample_rate,
        )

    async def transcribe_utterance(
        self,
        pcm_bytes: bytes,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> STTEvent:
        wav_bytes = pcm16_to_wav(pcm_bytes, sample_rate=sample_rate)
        b64_wav = base64.b64encode(wav_bytes).decode("ascii")
        lang_param = "ar" if language_hint.startswith("ar") else "en"

        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "audioBase64": b64_wav,
            "language": lang_param,
            "model": self._model,
            "isEosEnabled": False,
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(self._endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()

        text = str((body.get("data") or {}).get("text") or body.get("text") or "").strip()
        detected = detect_language(text) if text else lang_param
        return STTEvent(text=text, is_final=True, language=detected, provider=self.name)


class OpenAIStreamingSTT:
    """Multilingual (Egyptian Arabic + English) transcription via OpenAI Audio API."""

    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini-transcribe") -> None:
        if not api_key:
            raise ValueError("STT_API_KEY or OPENAI_API_KEY is required when STT_PROVIDER=openai")
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model or "gpt-4o-mini-transcribe"

    async def open_stream(
        self,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_partial: PartialCallback | None = None,
    ) -> STTStreamSession:
        return _BufferedUtteranceStreamSession(
            self,
            language_hint=language_hint,
            sample_rate=sample_rate,
        )

    async def transcribe_utterance(
        self,
        pcm_bytes: bytes,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> STTEvent:
        wav_bytes = pcm16_to_wav(pcm_bytes, sample_rate=sample_rate)
        file_obj = io.BytesIO(wav_bytes)
        file_obj.name = "utterance.wav"
        prompt_bias = (
            "محادثة طلب طعام من مطعم مشويات المحروسة باللهجة المصرية والإنجليزية: "
            "شاورما فراخ، كفتة، حواوشي، ريش ضاني، مدينة نصر، المعادي."
        )
        resp = await self._client.audio.transcriptions.create(
            model=self._model,
            file=file_obj,
            prompt=prompt_bias,
        )
        text = (resp.text or "").strip()
        detected = detect_language(text) if text else _normalize_lang_code(language_hint)
        return STTEvent(text=text, is_final=True, language=detected, provider=self.name)


class _MockStreamSession:
    def __init__(
        self,
        *,
        target_text: str,
        language_hint: str,
        sample_rate: int,
        on_partial: PartialCallback | None,
    ) -> None:
        self._target_text = target_text
        self._language_hint = language_hint
        self._sample_rate = sample_rate
        self._on_partial = on_partial
        self._words = [w for w in target_text.split() if w]
        self._emitted_words = 0
        self._bytes_received = 0
        self._cancelled = False

    async def push_audio(self, pcm_chunk: bytes) -> None:
        if self._cancelled or not pcm_chunk:
            return
        self._bytes_received += len(pcm_chunk)
        if not self._words or self._on_partial is None:
            return

        # Reveal ~1 word every 140ms of streamed audio to emulate real-time partials
        elapsed_ms = pcm16_duration_ms(b"\x00" * self._bytes_received, self._sample_rate)
        should_reveal = min(len(self._words), max(1, int(elapsed_ms // 140)))
        if should_reveal > self._emitted_words:
            self._emitted_words = should_reveal
            partial = " ".join(self._words[: self._emitted_words])
            lang = detect_language(partial) if partial else _normalize_lang_code(self._language_hint)
            await self._on_partial(
                STTEvent(text=partial, is_final=False, language=lang, provider="mock")
            )

    async def finalize(self) -> STTEvent:
        if self._cancelled or self._bytes_received == 0:
            return STTEvent(
                text="",
                is_final=True,
                language=_normalize_lang_code(self._language_hint),
                provider="mock",
            )
        text = self._target_text.strip()
        lang = detect_language(text) if text else _normalize_lang_code(self._language_hint)
        return STTEvent(text=text, is_final=True, language=lang, confidence=0.99, provider="mock")

    async def cancel(self) -> None:
        self._cancelled = True


class MockStreamingSTT:
    """Deterministic offline streaming STT with progressive partials (Egyptian Arabic & English)."""

    name = "mock"

    def __init__(self, scripted_transcripts: list[str] | None = None) -> None:
        self._queue: list[str] = list(scripted_transcripts or [])
        self._hint_override: str | None = None

    def enqueue_transcript(self, text: str) -> None:
        self._queue.append(text)

    def set_next_hint(self, text: str) -> None:
        self._hint_override = text

    def _next_target_text(self, language_hint: str) -> str:
        if self._hint_override is not None:
            val = self._hint_override
            self._hint_override = None
            return val
        if self._queue:
            return self._queue.pop(0)
        if language_hint.startswith("en"):
            return "Do you have chicken shawarma?"
        return "عندكم شاورما فراخ؟"

    async def open_stream(
        self,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_partial: PartialCallback | None = None,
    ) -> STTStreamSession:
        target = self._next_target_text(language_hint)
        return _MockStreamSession(
            target_text=target,
            language_hint=language_hint,
            sample_rate=sample_rate,
            on_partial=on_partial,
        )

    async def transcribe_utterance(
        self,
        pcm_bytes: bytes,
        *,
        language_hint: str = "ar",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> STTEvent:
        if not pcm_bytes:
            return STTEvent(
                text="",
                is_final=True,
                language=_normalize_lang_code(language_hint),
                provider=self.name,
            )
        target = self._next_target_text(language_hint)
        lang = detect_language(target) if target else _normalize_lang_code(language_hint)
        return STTEvent(text=target, is_final=True, language=lang, confidence=0.99, provider=self.name)


def resolve_stt_provider_info(settings: Settings) -> tuple[str, bool]:
    """Return (effective_provider, fallback_to_mock_active)."""
    configured = settings.stt_provider
    if configured == "mock":
        return "mock", False
    key = settings.stt_api_key or (
        settings.openai_api_key if configured == "openai" else ""
    )
    if not key and settings.voice_auto_mock_fallback:
        return "mock", True
    return configured, False


def build_stt_provider(settings: Settings) -> StreamingSTTProvider:
    effective, is_fallback = resolve_stt_provider_info(settings)
    if is_fallback:
        logger.warning(
            "STT_PROVIDER=%s configured without API key; falling back to MockStreamingSTT",
            settings.stt_provider,
        )
    if effective == "soniox":
        return SonioxStreamingSTT(
            api_key=settings.stt_api_key,
            model=settings.stt_model or "stt-rt-v6",
            ws_url=settings.soniox_ws_url,
        )
    if effective == "hamsa":
        return HamsaStreamingSTT(
            api_key=settings.stt_api_key,
            model=settings.stt_model or "s4",
        )
    if effective == "openai":
        return OpenAIStreamingSTT(
            api_key=settings.stt_api_key or settings.openai_api_key,
            model=settings.stt_model or "gpt-4o-mini-transcribe",
        )
    return MockStreamingSTT()
