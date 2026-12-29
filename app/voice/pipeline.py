import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.engine import ConversationAgent
from app.agent.llm import LLMClient
from app.agent.prompt import detect_language
from app.db.models import CallLog
from app.voice.audio import (
    chunk_pcm_frames,
    generate_silence_pcm,
    pcm16_duration_ms,
    pcm16_rms,
    synthesize_speech_like_pcm,
)
from app.voice.latency import SessionLatencyTracker, TurnTimer
from app.voice.stt import (
    MockStreamingSTT,
    StreamingSTTProvider,
    STTEvent,
    STTStreamSession,
)
from app.voice.tts import StreamingTTSProvider
from app.voice.vad import StreamingVAD, VADConfig, VADEvent, VADEventType

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]
AudioCallback = Callable[[bytes], Awaitable[None]]


class VoiceCallSession:
    """Full-duplex voice session orchestrating VAD, Barge-In, Streaming STT, Agent, TTS, and Latency."""

    def __init__(
        self,
        *,
        db_session: AsyncSession,
        llm_client: LLMClient,
        stt_provider: StreamingSTTProvider,
        tts_provider: StreamingTTSProvider,
        vad_config: VADConfig | None = None,
        on_event: EventCallback | None = None,
        on_audio: AudioCallback | None = None,
        channel: str = "voice_ws",
    ) -> None:
        self.db_session = db_session
        self.agent = ConversationAgent(db_session, llm_client)
        self.stt = stt_provider
        self.tts = tts_provider
        self.vad = StreamingVAD(vad_config or VADConfig())
        self.sample_rate = self.vad.config.sample_rate
        self.channel = channel

        self._on_event = on_event
        self._on_audio = on_audio

        self.session_id: str | None = None
        self.order_number: str | None = None
        self.current_language: str = "ar"
        self.latency = SessionLatencyTracker()

        self._db_lock = asyncio.Lock()
        self._stt_stream: STTStreamSession | None = None
        self._stt_bytes_pushed = 0
        self._response_task: asyncio.Task[None] | None = None
        self._greeting_task: asyncio.Task[None] | None = None

        self._turn_counter = 0
        self._active_turn_id: int = 0
        self._active_turn_timer: TurnTimer | None = None
        self._tts_streaming_active = False
        self._client_playback_active: bool | None = None
        self._playback_until_s: float = 0.0
        self._closed = False

    @property
    def is_agent_speaking(self) -> bool:
        if self._tts_streaming_active:
            return True
        if self._client_playback_active is not None:
            return self._client_playback_active
        return time.perf_counter() < self._playback_until_s

    async def _emit_event(self, payload: dict[str, Any]) -> None:
        if self._closed or self._on_event is None:
            return
        await self._on_event(payload)

    async def _emit_audio(self, pcm_bytes: bytes) -> None:
        if self._closed or self._on_audio is None or not pcm_bytes:
            return
        dur_s = pcm16_duration_ms(pcm_bytes, self.sample_rate) / 1000.0
        now = time.perf_counter()
        self._playback_until_s = max(self._playback_until_s, now) + dur_s
        await self._on_audio(pcm_bytes)

    async def start(
        self,
        *,
        caller_phone: str | None = "+201000000000",
        initial_language: str = "ar",
        synthesize_greeting: bool = True,
    ) -> dict[str, Any]:
        self.current_language = "en" if initial_language.startswith("en") else "ar"
        async with self._db_lock:
            call_log, order, greeting = await self.agent.start_session(
                channel=self.channel,
                caller_phone=caller_phone,
                initial_language=self.current_language,
            )
            self.session_id = call_log.session_id
            self.order_number = order.order_number

        started_evt = {
            "type": "session_started",
            "session_id": self.session_id,
            "order_number": self.order_number,
            "greeting": greeting,
            "language": self.current_language,
            "sample_rate": self.sample_rate,
            "stt_provider": self.stt.name,
            "tts_provider": self.tts.name,
        }
        await self._emit_event(started_evt)

        if synthesize_greeting:
            self._greeting_task = asyncio.create_task(
                self._stream_tts_for_text(turn_id=0, text=greeting, language=self.current_language)
            )
        return started_evt

    def set_client_playback_state(self, playing: bool) -> None:
        self._client_playback_active = playing
        if not playing:
            self._playback_until_s = 0.0

    async def trigger_barge_in(self, *, detected_at_s: float | None = None) -> float:
        """Immediately cancel any active agent TTS/LLM response and notify client to flush audio."""
        t0 = time.perf_counter() if detected_at_s is None else detected_at_s
        interrupted_turn = self._active_turn_id

        tasks_to_cancel = [
            t
            for t in (self._greeting_task, self._response_task)
            if t is not None and not t.done()
        ]
        for task in tasks_to_cancel:
            task.cancel()
        for task in tasks_to_cancel:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

        self._tts_streaming_active = False
        self._client_playback_active = False
        self._playback_until_s = 0.0

        stop_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
        self.latency.record_barge_in(stop_ms)

        if self._active_turn_timer is not None and interrupted_turn > 0:
            self._active_turn_timer.mark_barge_in_stopped(t0)
            for existing in self.latency.turns:
                if existing.turn_index == interrupted_turn:
                    existing.interrupted_by_barge_in = True
                    existing.barge_in_stop_ms = stop_ms

        await self._emit_event(
            {
                "type": "barge_in",
                "interrupted_turn_id": interrupted_turn,
                "stop_latency_ms": stop_ms,
            }
        )
        await self._persist_latency_metadata()
        return stop_ms

    async def _handle_partial_transcript(self, event: STTEvent) -> None:
        if event.text:
            await self._emit_event(
                {
                    "type": "transcript_partial",
                    "text": event.text,
                    "language": event.language,
                }
            )

    async def receive_audio(self, pcm_chunk: bytes) -> list[VADEvent]:
        """Feed incoming 16kHz 16-bit mono PCM audio frames through VAD, Barge-In, and Streaming STT."""
        if self._closed or not pcm_chunk:
            return []

        agent_speaking = self.is_agent_speaking
        events = self.vad.process_audio(pcm_chunk, agent_speaking=agent_speaking)

        for ev in events:
            if ev.type == VADEventType.BARGE_IN:
                await self.trigger_barge_in(detected_at_s=ev.timestamp_s)

            elif ev.type == VADEventType.SPEECH_START:
                await self._emit_event(
                    {
                        "type": "vad_state",
                        "state": "speaking",
                        "rms": round(ev.rms, 1),
                    }
                )
                if self._stt_stream is not None:
                    with contextlib.suppress(Exception):
                        await self._stt_stream.cancel()
                self._stt_stream = await self.stt.open_stream(
                    language_hint=self.current_language,
                    sample_rate=self.sample_rate,
                    on_partial=self._handle_partial_transcript,
                )
                self._stt_bytes_pushed = 0

            elif ev.type == VADEventType.SPEECH_END:
                if (
                    self._stt_stream is not None
                    and ev.utterance_pcm
                    and len(ev.utterance_pcm) > self._stt_bytes_pushed
                ):
                    await self._stt_stream.push_audio(ev.utterance_pcm[self._stt_bytes_pushed :])
                await self._emit_event(
                    {
                        "type": "vad_state",
                        "state": "listening",
                        "speech_duration_ms": round(ev.speech_duration_ms, 1),
                    }
                )
                stream_to_finalize = self._stt_stream
                self._stt_stream = None
                self._stt_bytes_pushed = 0
                self._launch_turn_from_speech_end(ev, stream_to_finalize)

        # Stream continuous audio chunks while user is mid-utterance
        if self.vad.in_speech and self._stt_stream is not None:
            buf_len = len(self.vad._utterance_buf)
            if buf_len > self._stt_bytes_pushed:
                delta = bytes(self.vad._utterance_buf[self._stt_bytes_pushed : buf_len])
                self._stt_bytes_pushed = buf_len
                await self._stt_stream.push_audio(delta)

        return events

    async def flush_utterance(self) -> None:
        """Manually end the current utterance (e.g. push-to-talk release)."""
        ev = self.vad.flush()
        if ev is not None:
            if (
                self._stt_stream is not None
                and ev.utterance_pcm
                and len(ev.utterance_pcm) > self._stt_bytes_pushed
            ):
                await self._stt_stream.push_audio(ev.utterance_pcm[self._stt_bytes_pushed :])
            await self._emit_event(
                {
                    "type": "vad_state",
                    "state": "listening",
                    "speech_duration_ms": round(ev.speech_duration_ms, 1),
                }
            )
            stream_to_finalize = self._stt_stream
            self._stt_stream = None
            self._stt_bytes_pushed = 0
            self._launch_turn_from_speech_end(ev, stream_to_finalize)

    def _launch_turn_from_speech_end(
        self,
        vad_event: VADEvent,
        stt_stream: STTStreamSession | None,
    ) -> None:
        # Cancel any stale uncompleted response before starting the new turn
        if self._response_task is not None and not self._response_task.done():
            self._response_task.cancel()

        self._turn_counter += 1
        turn_id = self._turn_counter
        timer = TurnTimer(
            turn_index=turn_id,
            vad_speech_ms=vad_event.speech_duration_ms,
            vad_endpointing_ms=vad_event.silence_hangover_ms,
            speech_end_at_s=vad_event.timestamp_s,
        )
        self._active_turn_id = turn_id
        self._active_turn_timer = timer
        self._response_task = asyncio.create_task(
            self._process_utterance_turn(
                turn_id=turn_id,
                timer=timer,
                utterance_pcm=vad_event.utterance_pcm or b"",
                stt_stream=stt_stream,
            )
        )

    async def _process_utterance_turn(
        self,
        *,
        turn_id: int,
        timer: TurnTimer,
        utterance_pcm: bytes,
        stt_stream: STTStreamSession | None,
    ) -> None:
        try:
            if stt_stream is not None:
                stt_event = await stt_stream.finalize()
            else:
                stt_event = await self.stt.transcribe_utterance(
                    utterance_pcm,
                    language_hint=self.current_language,
                    sample_rate=self.sample_rate,
                )

            stt_ms = timer.mark_stt_done()
            transcript = stt_event.text.strip()
            if not transcript:
                return

            self.current_language = stt_event.language or detect_language(transcript)
            await self._emit_event(
                {
                    "type": "transcript_final",
                    "turn_id": turn_id,
                    "text": transcript,
                    "language": self.current_language,
                    "confidence": stt_event.confidence,
                    "stt_ms": stt_ms,
                }
            )

            await self._run_agent_and_stream_tts(
                turn_id=turn_id,
                timer=timer,
                transcript=transcript,
            )
        except asyncio.CancelledError:
            if stt_stream is not None:
                with contextlib.suppress(Exception):
                    await stt_stream.cancel()
            raise
        except Exception as exc:
            logger.exception("Voice turn %s failed", turn_id)
            await self._emit_event({"type": "error", "message": str(exc)})

    async def handle_transcribed_speech(
        self,
        text: str,
        *,
        speech_duration_ms: float = 0.0,
    ) -> None:
        """Process a pre-transcribed voice utterance (e.g. Browser SpeechRecognition fallback)."""
        cleaned = text.strip()
        if not cleaned or self._closed:
            return

        if self.is_agent_speaking:
            await self.trigger_barge_in()

        if self._stt_stream is not None:
            with contextlib.suppress(Exception):
                await self._stt_stream.cancel()
            self._stt_stream = None
        self.vad.reset()

        self._turn_counter += 1
        turn_id = self._turn_counter
        timer = TurnTimer(turn_index=turn_id, vad_speech_ms=speech_duration_ms)
        stt_ms = timer.mark_stt_done()
        self.current_language = detect_language(cleaned)
        self._active_turn_id = turn_id
        self._active_turn_timer = timer

        await self._emit_event(
            {
                "type": "transcript_final",
                "turn_id": turn_id,
                "text": cleaned,
                "language": self.current_language,
                "confidence": 1.0,
                "stt_ms": stt_ms,
            }
        )

        if self._response_task is not None and not self._response_task.done():
            self._response_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._response_task

        self._response_task = asyncio.create_task(
            self._run_agent_and_stream_tts(
                turn_id=turn_id,
                timer=timer,
                transcript=cleaned,
            )
        )

    async def simulate_spoken_utterance(
        self,
        text: str,
        *,
        realtime_pacing: bool = False,
        frame_ms: int = 20,
    ) -> None:
        """Synthesize voice-band PCM for `text` and stream it frame-by-frame through VAD + STT."""
        lang = detect_language(text)
        if isinstance(self.stt, MockStreamingSTT):
            self.stt.set_next_hint(text)

        speech_pcm = synthesize_speech_like_pcm(
            text,
            language=lang,
            sample_rate=self.sample_rate,
            amplitude=4600,
        )
        trailing_silence = generate_silence_pcm(
            self.vad.config.max_silence_ms + 80,
            sample_rate=self.sample_rate,
        )
        frames = chunk_pcm_frames(
            speech_pcm + trailing_silence,
            frame_ms=frame_ms,
            sample_rate=self.sample_rate,
            pad_last=True,
        )
        for frame in frames:
            if self._closed:
                break
            await self.receive_audio(frame)
            if realtime_pacing:
                await asyncio.sleep(frame_ms / 1000.0)
            else:
                await asyncio.sleep(0)

    async def _run_agent_and_stream_tts(
        self,
        *,
        turn_id: int,
        timer: TurnTimer,
        transcript: str,
    ) -> None:
        assert self.session_id is not None
        async with self._db_lock:
            turn_res = await self.agent.handle_user_message(self.session_id, transcript)

        llm_ms = timer.mark_llm_done()
        self.current_language = turn_res.language
        await self._emit_event(
            {
                "type": "agent_reply",
                "turn_id": turn_id,
                "text": turn_res.reply,
                "language": turn_res.language,
                "tool_calls_executed": turn_res.tool_calls_executed,
                "order": turn_res.order,
                "call_status": turn_res.call_status,
                "llm_ms": llm_ms,
            }
        )

        interrupted = False
        try:
            await self._stream_tts_for_text(
                turn_id=turn_id,
                text=turn_res.reply,
                language=turn_res.language,
                timer=timer,
            )
        except asyncio.CancelledError:
            interrupted = True
            raise
        finally:
            timer.mark_tts_done(interrupted=interrupted or timer.interrupted)
            metrics = timer.finalize(language=turn_res.language, transcript=transcript)
            self.latency.record_turn(metrics)
            await self._persist_latency_metadata()
            if not self._closed:
                await self._emit_event(
                    {
                        "type": "latency",
                        "turn": metrics.to_dict(),
                        "summary": self.latency.summary(),
                    }
                )

    async def _stream_tts_for_text(
        self,
        *,
        turn_id: int,
        text: str,
        language: str,
        timer: TurnTimer | None = None,
    ) -> None:
        if not text.strip():
            return

        self._tts_streaming_active = True
        self._playback_until_s = time.perf_counter()
        if timer is not None:
            timer.mark_tts_started()

        await self._emit_event(
            {
                "type": "tts_start",
                "turn_id": turn_id,
                "text": text,
                "language": language,
                "sample_rate": self.sample_rate,
            }
        )

        interrupted = False
        first_chunk_seen = False
        try:
            async for chunk in self.tts.stream_synthesize(
                text,
                language=language,
                sample_rate=self.sample_rate,
            ):
                if not chunk.audio_pcm:
                    continue
                if not first_chunk_seen:
                    first_chunk_seen = True
                    if timer is not None:
                        timer.mark_tts_first_chunk()
                await self._emit_audio(chunk.audio_pcm)
        except asyncio.CancelledError:
            interrupted = True
            raise
        finally:
            self._tts_streaming_active = False
            if not self._closed:
                await self._emit_event(
                    {
                        "type": "tts_end",
                        "turn_id": turn_id,
                        "interrupted": interrupted,
                    }
                )

    async def _persist_latency_metadata(self) -> None:
        if not self.session_id:
            return
        async with self._db_lock:
            stmt = select(CallLog).where(CallLog.session_id == self.session_id)
            call_log = (await self.db_session.execute(stmt)).scalar_one_or_none()
            if call_log is not None:
                meta = dict(call_log.metadata_json or {})
                meta["voice_metrics"] = self.latency.summary()
                meta["stt_provider"] = self.stt.name
                meta["tts_provider"] = self.tts.name
                call_log.metadata_json = meta
                await self.db_session.commit()

    async def wait_for_active_turn(self, timeout: float = 15.0) -> None:
        """Await completion of any in-flight greeting or response task (useful for CLI/tests)."""
        for task in (self._greeting_task, self._response_task):
            if task is not None and not task.done():
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)

    async def close(self) -> None:
        self._closed = True
        for task in (self._greeting_task, self._response_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        if self._stt_stream is not None:
            with contextlib.suppress(Exception):
                await self._stt_stream.cancel()
            self._stt_stream = None


def compute_audio_level(pcm_bytes: bytes) -> float:
    return round(pcm16_rms(pcm_bytes), 2)
