import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

from app.voice.audio import (
    DEFAULT_SAMPLE_RATE,
    frame_byte_size,
    pcm16_rms,
    pcm16_zero_crossing_rate,
)


class VADEventType(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"
    BARGE_IN = "barge_in"


@dataclass(slots=True)
class VADConfig:
    sample_rate: int = DEFAULT_SAMPLE_RATE
    frame_ms: int = 20
    speech_rms_threshold: float = 450.0
    barge_in_rms_threshold: float = 650.0
    min_speech_ms: int = 120
    barge_in_min_speech_ms: int = 120
    max_silence_ms: int = 560
    pre_roll_ms: int = 200
    max_utterance_ms: int = 20000
    max_zcr: float = 0.55  # Reject pure high-frequency hiss spikes


@dataclass(slots=True)
class VADEvent:
    type: VADEventType
    timestamp_s: float
    speech_duration_ms: float = 0.0
    silence_hangover_ms: float = 0.0
    utterance_pcm: bytes | None = None
    rms: float = 0.0


class StreamingVAD:
    """Low-latency streaming Voice Activity & Barge-In Detector for 16kHz PCM audio."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self._frame_bytes = frame_byte_size(self.config.frame_ms, self.config.sample_rate)
        pre_roll_frames = max(1, self.config.pre_roll_ms // self.config.frame_ms)
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._remainder = bytearray()

        self._in_speech = False
        self._barge_in_fired_for_utterance = False
        self._onset_frames = 0
        self._barge_in_onset_frames = 0
        self._silence_frames = 0
        self._speech_frames = 0
        self._utterance_buf = bytearray()
        self._speech_started_at_s: float = 0.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._pre_roll.clear()
        self._remainder.clear()
        self._in_speech = False
        self._barge_in_fired_for_utterance = False
        self._onset_frames = 0
        self._barge_in_onset_frames = 0
        self._silence_frames = 0
        self._speech_frames = 0
        self._utterance_buf.clear()
        self._speech_started_at_s = 0.0

    def _is_voiced_frame(self, frame: bytes, threshold: float) -> tuple[bool, float]:
        rms = pcm16_rms(frame)
        if rms < threshold:
            return False, rms
        zcr = pcm16_zero_crossing_rate(frame)
        if zcr > self.config.max_zcr and rms < threshold * 2.5:
            return False, rms
        return True, rms

    def process_audio(
        self,
        pcm_chunk: bytes,
        *,
        agent_speaking: bool = False,
        now_s: float | None = None,
    ) -> list[VADEvent]:
        """Process arbitrary-sized PCM bytes and return any VAD / Barge-In lifecycle events."""
        if not pcm_chunk:
            return []

        ts = time.perf_counter() if now_s is None else now_s
        self._remainder.extend(pcm_chunk)
        events: list[VADEvent] = []

        min_onset_frames = max(1, self.config.min_speech_ms // self.config.frame_ms)
        min_barge_frames = max(1, self.config.barge_in_min_speech_ms // self.config.frame_ms)
        max_silence_frames = max(1, self.config.max_silence_ms // self.config.frame_ms)
        max_utterance_frames = max(10, self.config.max_utterance_ms // self.config.frame_ms)

        while len(self._remainder) >= self._frame_bytes:
            frame = bytes(self._remainder[: self._frame_bytes])
            del self._remainder[: self._frame_bytes]

            threshold = (
                self.config.barge_in_rms_threshold
                if (agent_speaking and not self._in_speech)
                else self.config.speech_rms_threshold
            )
            voiced, rms = self._is_voiced_frame(frame, threshold)

            # Barge-in detector when assistant TTS is actively speaking
            if agent_speaking and not self._barge_in_fired_for_utterance:
                barge_voiced, _ = self._is_voiced_frame(frame, self.config.barge_in_rms_threshold)
                if barge_voiced:
                    self._barge_in_onset_frames += 1
                    if self._barge_in_onset_frames >= min_barge_frames:
                        self._barge_in_fired_for_utterance = True
                        events.append(
                            VADEvent(
                                type=VADEventType.BARGE_IN,
                                timestamp_s=ts,
                                speech_duration_ms=self._barge_in_onset_frames
                                * self.config.frame_ms,
                                rms=rms,
                            )
                        )
                else:
                    self._barge_in_onset_frames = 0
            elif not agent_speaking:
                self._barge_in_onset_frames = 0

            if not self._in_speech:
                self._pre_roll.append(frame)
                if voiced:
                    self._onset_frames += 1
                    if self._onset_frames >= min_onset_frames:
                        self._in_speech = True
                        self._speech_started_at_s = ts
                        self._speech_frames = self._onset_frames
                        self._silence_frames = 0
                        self._utterance_buf.clear()
                        for pre in self._pre_roll:
                            self._utterance_buf.extend(pre)
                        self._pre_roll.clear()
                        events.append(
                            VADEvent(
                                type=VADEventType.SPEECH_START,
                                timestamp_s=ts,
                                speech_duration_ms=self._speech_frames * self.config.frame_ms,
                                rms=rms,
                            )
                        )
                else:
                    self._onset_frames = 0
            else:
                self._utterance_buf.extend(frame)
                if voiced:
                    self._speech_frames += 1
                    self._silence_frames = 0
                else:
                    self._silence_frames += 1

                total_frames = self._speech_frames + self._silence_frames
                if (
                    self._silence_frames >= max_silence_frames
                    or total_frames >= max_utterance_frames
                ):
                    utterance_bytes = bytes(self._utterance_buf)
                    speech_ms = float(self._speech_frames * self.config.frame_ms)
                    hangover_ms = float(self._silence_frames * self.config.frame_ms)
                    self._in_speech = False
                    self._barge_in_fired_for_utterance = False
                    self._onset_frames = 0
                    self._barge_in_onset_frames = 0
                    self._silence_frames = 0
                    self._speech_frames = 0
                    self._utterance_buf.clear()
                    events.append(
                        VADEvent(
                            type=VADEventType.SPEECH_END,
                            timestamp_s=ts,
                            speech_duration_ms=speech_ms,
                            silence_hangover_ms=hangover_ms,
                            utterance_pcm=utterance_bytes,
                            rms=rms,
                        )
                    )

        return events

    def flush(self, now_s: float | None = None) -> VADEvent | None:
        """Force-complete an in-progress utterance (e.g. push-to-talk release or stream end)."""
        ts = time.perf_counter() if now_s is None else now_s
        if self._remainder:
            even = len(self._remainder) & ~1
            if even > 0 and self._in_speech:
                self._utterance_buf.extend(self._remainder[:even])
            self._remainder.clear()

        if not self._in_speech and not self._utterance_buf:
            self._onset_frames = 0
            return None

        utterance_bytes = bytes(self._utterance_buf)
        speech_ms = float(self._speech_frames * self.config.frame_ms)
        hangover_ms = float(self._silence_frames * self.config.frame_ms)
        self._in_speech = False
        self._barge_in_fired_for_utterance = False
        self._onset_frames = 0
        self._barge_in_onset_frames = 0
        self._silence_frames = 0
        self._speech_frames = 0
        self._utterance_buf.clear()

        if not utterance_bytes:
            return None

        return VADEvent(
            type=VADEventType.SPEECH_END,
            timestamp_s=ts,
            speech_duration_ms=speech_ms,
            silence_hangover_ms=hangover_ms,
            utterance_pcm=utterance_bytes,
            rms=pcm16_rms(utterance_bytes),
        )
