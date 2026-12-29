import asyncio
import base64
import contextlib
import json
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.llm import LLMClient
from app.api.chat import get_llm_client
from app.core.config import Settings, get_settings
from app.db.models import CallLog
from app.db.session import get_db_session
from app.voice.audio import pcm16_to_wav, wav_to_pcm16
from app.voice.pipeline import VoiceCallSession
from app.voice.stt import (
    MockStreamingSTT,
    StreamingSTTProvider,
    build_stt_provider,
    resolve_stt_provider_info,
)
from app.voice.tts import (
    StreamingTTSProvider,
    build_tts_provider,
    resolve_tts_provider_info,
)
from app.voice.vad import VADConfig

router = APIRouter(tags=["voice-pipeline"])


def get_stt_provider() -> StreamingSTTProvider:
    return build_stt_provider(get_settings())


def get_tts_provider() -> StreamingTTSProvider:
    return build_tts_provider(get_settings())


def _build_vad_config(settings: Settings) -> VADConfig:
    return VADConfig(
        sample_rate=settings.voice_sample_rate,
        frame_ms=settings.voice_frame_ms,
        speech_rms_threshold=settings.vad_speech_rms_threshold,
        barge_in_rms_threshold=settings.vad_barge_in_rms_threshold,
        min_speech_ms=settings.vad_min_speech_ms,
        barge_in_min_speech_ms=settings.vad_barge_in_min_speech_ms,
        max_silence_ms=settings.vad_max_silence_ms,
        pre_roll_ms=settings.vad_pre_roll_ms,
    )


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "ar"
    format: Literal["wav", "pcm"] = "wav"


class TranscribeRequest(BaseModel):
    audio_base64: str
    format: Literal["wav", "pcm"] = "wav"
    language: str = "ar"
    sample_rate: int = 16000


@router.get("/api/voice/config")
async def get_voice_config():
    settings = get_settings()
    stt_eff, stt_fb = resolve_stt_provider_info(settings)
    tts_eff, tts_fb = resolve_tts_provider_info(settings)
    return {
        "sample_rate": settings.voice_sample_rate,
        "frame_ms": settings.voice_frame_ms,
        "audio_format": "pcm_s16le",
        "supported_languages": ["ar-EG", "en-US"],
        "llm_provider": settings.llm_provider,
        "stt_provider": stt_eff,
        "stt_configured_provider": settings.stt_provider,
        "stt_fallback_active": stt_fb,
        "tts_provider": tts_eff,
        "tts_configured_provider": settings.tts_provider,
        "tts_fallback_active": tts_fb,
        "vad": {
            "speech_rms_threshold": settings.vad_speech_rms_threshold,
            "barge_in_rms_threshold": settings.vad_barge_in_rms_threshold,
            "min_speech_ms": settings.vad_min_speech_ms,
            "barge_in_min_speech_ms": settings.vad_barge_in_min_speech_ms,
            "max_silence_ms": settings.vad_max_silence_ms,
            "pre_roll_ms": settings.vad_pre_roll_ms,
        },
    }


@router.post("/api/voice/tts")
async def synthesize_voice(
    body: SynthesizeRequest,
    tts_provider: StreamingTTSProvider = Depends(get_tts_provider),
):
    settings = get_settings()
    sample_rate = settings.voice_sample_rate
    t0 = time.perf_counter()

    if body.format == "pcm":
        async def _pcm_generator():
            async for chunk in tts_provider.stream_synthesize(
                body.text,
                language=body.language,
                sample_rate=sample_rate,
            ):
                yield chunk.audio_pcm

        return StreamingResponse(
            _pcm_generator(),
            media_type="application/octet-stream",
            headers={
                "X-Audio-Sample-Rate": str(sample_rate),
                "X-Audio-Format": "pcm_s16le",
                "X-TTS-Provider": tts_provider.name,
            },
        )

    pcm_buf = bytearray()
    ttfb_ms: float | None = None
    async for chunk in tts_provider.stream_synthesize(
        body.text,
        language=body.language,
        sample_rate=sample_rate,
    ):
        if ttfb_ms is None and chunk.audio_pcm:
            ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pcm_buf.extend(chunk.audio_pcm)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    wav_bytes = pcm16_to_wav(bytes(pcm_buf), sample_rate=sample_rate)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-TTS-Provider": tts_provider.name,
            "X-TTS-TTFB-Ms": str(ttfb_ms if ttfb_ms is not None else total_ms),
            "X-TTS-Total-Ms": str(total_ms),
        },
    )


@router.post("/api/voice/stt")
async def transcribe_voice(
    body: TranscribeRequest,
    stt_provider: StreamingSTTProvider = Depends(get_stt_provider),
):
    try:
        raw_bytes = base64.b64decode(body.audio_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio payload") from exc

    if body.format == "wav":
        try:
            pcm_bytes = wav_to_pcm16(raw_bytes, target_rate=body.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAV data: {exc}") from exc
    else:
        pcm_bytes = raw_bytes

    t0 = time.perf_counter()
    event = await stt_provider.transcribe_utterance(
        pcm_bytes,
        language_hint=body.language,
        sample_rate=body.sample_rate,
    )
    stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "text": event.text,
        "language": event.language,
        "confidence": event.confidence,
        "provider": event.provider or stt_provider.name,
        "stt_ms": stt_ms,
    }


@router.get("/api/voice/sessions/{session_id}/metrics")
async def get_voice_session_metrics(
    session_id: str,
    session: AsyncSession = Depends(get_db_session),
):
    stmt = select(CallLog).where(CallLog.session_id == session_id)
    call_log = (await session.execute(stmt)).scalar_one_or_none()
    if call_log is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    meta = call_log.metadata_json or {}
    return {
        "session_id": call_log.session_id,
        "channel": call_log.channel,
        "status": call_log.status,
        "language_detected": call_log.language_detected,
        "stt_provider": meta.get("stt_provider"),
        "tts_provider": meta.get("tts_provider"),
        "voice_metrics": meta.get("voice_metrics") or {"turn_count": 0, "turns": []},
    }


@router.websocket("/ws/voice")
async def voice_call_websocket(
    websocket: WebSocket,
    lang: str = Query(default="ar"),
    caller_phone: str = Query(default="+201000000000"),
    greeting_tts: bool = Query(default=True),
    audio_transport: Literal["binary", "base64"] = Query(default="binary"),
    db_session: AsyncSession = Depends(get_db_session),
    llm_client: LLMClient = Depends(get_llm_client),
    stt_provider: StreamingSTTProvider = Depends(get_stt_provider),
    tts_provider: StreamingTTSProvider = Depends(get_tts_provider),
):
    await websocket.accept()
    settings = get_settings()
    send_lock = asyncio.Lock()
    sim_tasks: set[asyncio.Task[None]] = set()

    async def _send_event(payload: dict) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def _send_audio(pcm_bytes: bytes) -> None:
        async with send_lock:
            if audio_transport == "base64":
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "tts_audio",
                            "pcm_base64": base64.b64encode(pcm_bytes).decode("ascii"),
                        }
                    )
                )
            else:
                await websocket.send_bytes(pcm_bytes)

    voice_session = VoiceCallSession(
        db_session=db_session,
        llm_client=llm_client,
        stt_provider=stt_provider,
        tts_provider=tts_provider,
        vad_config=_build_vad_config(settings),
        on_event=_send_event,
        on_audio=_send_audio,
        channel="voice_ws",
    )

    try:
        await voice_session.start(
            caller_phone=caller_phone,
            initial_language=lang,
            synthesize_greeting=greeting_tts,
        )

        while True:
            msg = await websocket.receive()
            msg_type = msg.get("type")
            if msg_type == "websocket.disconnect":
                break

            raw_bytes = msg.get("bytes")
            if raw_bytes is not None:
                await voice_session.receive_audio(raw_bytes)
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue

            try:
                ctrl = json.loads(raw_text)
            except json.JSONDecodeError:
                await _send_event({"type": "error", "message": "Invalid JSON control frame"})
                continue

            ctype = ctrl.get("type")
            if ctype == "audio_base64":
                pcm = base64.b64decode(ctrl.get("pcm_base64", ""))
                await voice_session.receive_audio(pcm)
            elif ctype == "end_utterance":
                await voice_session.flush_utterance()
            elif ctype == "barge_in":
                await voice_session.trigger_barge_in()
            elif ctype == "playback_state":
                voice_session.set_client_playback_state(bool(ctrl.get("playing", False)))
            elif ctype == "set_mock_hint":
                if isinstance(stt_provider, MockStreamingSTT):
                    stt_provider.set_next_hint(str(ctrl.get("text", "")))
            elif ctype == "speech_transcript":
                await voice_session.handle_transcribed_speech(
                    str(ctrl.get("text", "")),
                    speech_duration_ms=float(ctrl.get("speech_duration_ms", 0.0)),
                )
            elif ctype == "simulate_utterance":
                text = str(ctrl.get("text", "")).strip()
                if text:
                    task = asyncio.create_task(
                        voice_session.simulate_spoken_utterance(
                            text,
                            realtime_pacing=bool(ctrl.get("realtime", False)),
                        )
                    )
                    sim_tasks.add(task)
                    task.add_done_callback(sim_tasks.discard)
            elif ctype == "ping":
                await _send_event({"type": "pong", "client_ts": ctrl.get("ts")})
    except WebSocketDisconnect:
        pass
    finally:
        for task in list(sim_tasks):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        await voice_session.close()
