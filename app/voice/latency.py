import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return round(sorted_values[low], 2)
    weight = rank - low
    return round(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight, 2)


@dataclass
class TurnLatencyMetrics:
    turn_index: int
    language: str
    transcript: str
    vad_speech_ms: float = 0.0
    vad_endpointing_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ms: float = 0.0
    tts_ttfb_ms: float = 0.0
    tts_total_ms: float = 0.0
    response_first_audio_ms: float = 0.0
    mouth_to_ear_est_ms: float = 0.0
    interrupted_by_barge_in: bool = False
    barge_in_stop_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TurnTimer:
    """High-resolution monotonic stage timer for a single voice conversation turn."""

    def __init__(
        self,
        turn_index: int,
        vad_speech_ms: float = 0.0,
        vad_endpointing_ms: float = 0.0,
        speech_end_at_s: float | None = None,
    ) -> None:
        self.turn_index = turn_index
        self.vad_speech_ms = round(vad_speech_ms, 2)
        self.vad_endpointing_ms = round(vad_endpointing_ms, 2)
        self.t_speech_end = time.perf_counter() if speech_end_at_s is None else speech_end_at_s
        self.t_stt_done: float | None = None
        self.t_llm_done: float | None = None
        self.t_tts_start: float | None = None
        self.t_tts_first_chunk: float | None = None
        self.t_tts_done: float | None = None
        self.interrupted = False
        self.barge_in_stop_ms: float | None = None

    def mark_stt_done(self, now_s: float | None = None) -> float:
        self.t_stt_done = time.perf_counter() if now_s is None else now_s
        return round((self.t_stt_done - self.t_speech_end) * 1000.0, 2)

    def mark_llm_done(self, now_s: float | None = None) -> float:
        self.t_llm_done = time.perf_counter() if now_s is None else now_s
        start = self.t_stt_done if self.t_stt_done is not None else self.t_speech_end
        return round((self.t_llm_done - start) * 1000.0, 2)

    def mark_tts_started(self, now_s: float | None = None) -> None:
        self.t_tts_start = time.perf_counter() if now_s is None else now_s

    def mark_tts_first_chunk(self, now_s: float | None = None) -> float:
        if self.t_tts_first_chunk is None:
            self.t_tts_first_chunk = time.perf_counter() if now_s is None else now_s
        start = (
            self.t_tts_start
            if self.t_tts_start is not None
            else (self.t_llm_done if self.t_llm_done is not None else self.t_speech_end)
        )
        return round((self.t_tts_first_chunk - start) * 1000.0, 2)

    def mark_tts_done(self, *, interrupted: bool = False, now_s: float | None = None) -> None:
        self.t_tts_done = time.perf_counter() if now_s is None else now_s
        self.interrupted = interrupted

    def mark_barge_in_stopped(self, detected_at_s: float, stopped_at_s: float | None = None) -> float:
        end_s = time.perf_counter() if stopped_at_s is None else stopped_at_s
        self.interrupted = True
        self.barge_in_stop_ms = round(max(0.0, (end_s - detected_at_s) * 1000.0), 2)
        if self.t_tts_done is None:
            self.t_tts_done = end_s
        return self.barge_in_stop_ms

    def finalize(self, *, language: str, transcript: str) -> TurnLatencyMetrics:
        now = time.perf_counter()
        t_stt = self.t_stt_done or now
        t_llm = self.t_llm_done or t_stt
        t_tts_start = self.t_tts_start or t_llm
        t_first = self.t_tts_first_chunk or t_tts_start
        t_done = self.t_tts_done or t_first

        stt_ms = max(0.0, (t_stt - self.t_speech_end) * 1000.0)
        llm_ms = max(0.0, (t_llm - t_stt) * 1000.0)
        tts_ttfb_ms = max(0.0, (t_first - t_tts_start) * 1000.0)
        tts_total_ms = max(0.0, (t_done - t_tts_start) * 1000.0)
        response_first_audio_ms = max(0.0, (t_first - self.t_speech_end) * 1000.0)
        mouth_to_ear_ms = self.vad_endpointing_ms + response_first_audio_ms

        return TurnLatencyMetrics(
            turn_index=self.turn_index,
            language=language,
            transcript=transcript,
            vad_speech_ms=round(self.vad_speech_ms, 2),
            vad_endpointing_ms=round(self.vad_endpointing_ms, 2),
            stt_ms=round(stt_ms, 2),
            llm_ms=round(llm_ms, 2),
            tts_ttfb_ms=round(tts_ttfb_ms, 2),
            tts_total_ms=round(tts_total_ms, 2),
            response_first_audio_ms=round(response_first_audio_ms, 2),
            mouth_to_ear_est_ms=round(mouth_to_ear_ms, 2),
            interrupted_by_barge_in=self.interrupted,
            barge_in_stop_ms=self.barge_in_stop_ms,
        )


@dataclass
class SessionLatencyTracker:
    """Aggregates per-turn end-to-end voice latency & barge-in metrics across a call."""

    turns: list[TurnLatencyMetrics] = field(default_factory=list)
    barge_in_events: list[float] = field(default_factory=list)

    def record_turn(self, metrics: TurnLatencyMetrics) -> None:
        # Replace if turn_index already recorded (e.g. updated when barge-in interrupts mid-TTS)
        for idx, existing in enumerate(self.turns):
            if existing.turn_index == metrics.turn_index:
                self.turns[idx] = metrics
                return
        self.turns.append(metrics)

    def record_barge_in(self, stop_latency_ms: float) -> None:
        self.barge_in_events.append(round(stop_latency_ms, 2))

    def summary(self) -> dict[str, Any]:
        if not self.turns:
            return {
                "turn_count": 0,
                "barge_in_count": len(self.barge_in_events),
                "avg_stt_ms": 0.0,
                "avg_llm_ms": 0.0,
                "avg_tts_ttfb_ms": 0.0,
                "avg_response_first_audio_ms": 0.0,
                "p50_response_first_audio_ms": 0.0,
                "p95_response_first_audio_ms": 0.0,
                "avg_mouth_to_ear_est_ms": 0.0,
                "avg_barge_in_stop_ms": (
                    round(sum(self.barge_in_events) / len(self.barge_in_events), 2)
                    if self.barge_in_events
                    else 0.0
                ),
                "turns": [],
            }

        n = len(self.turns)
        e2e_sorted = sorted(t.response_first_audio_ms for t in self.turns)
        m2e_vals = [t.mouth_to_ear_est_ms for t in self.turns]
        barge_vals = list(self.barge_in_events)
        for t in self.turns:
            if t.barge_in_stop_ms is not None and t.barge_in_stop_ms not in barge_vals:
                barge_vals.append(t.barge_in_stop_ms)

        return {
            "turn_count": n,
            "barge_in_count": max(
                len(self.barge_in_events),
                sum(1 for t in self.turns if t.interrupted_by_barge_in),
            ),
            "avg_stt_ms": round(sum(t.stt_ms for t in self.turns) / n, 2),
            "avg_llm_ms": round(sum(t.llm_ms for t in self.turns) / n, 2),
            "avg_tts_ttfb_ms": round(sum(t.tts_ttfb_ms for t in self.turns) / n, 2),
            "avg_response_first_audio_ms": round(sum(e2e_sorted) / n, 2),
            "p50_response_first_audio_ms": _percentile(e2e_sorted, 50.0),
            "p95_response_first_audio_ms": _percentile(e2e_sorted, 95.0),
            "avg_mouth_to_ear_est_ms": round(sum(m2e_vals) / n, 2),
            "avg_barge_in_stop_ms": (
                round(sum(barge_vals) / len(barge_vals), 2) if barge_vals else 0.0
            ),
            "turns": [t.to_dict() for t in self.turns],
        }
