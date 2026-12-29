import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from fractions import Fraction
from typing import Any

import av
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import AUDIO_PTIME, MediaStreamError, MediaStreamTrack

from app.voice.audio import DEFAULT_SAMPLE_RATE

logger = logging.getLogger(__name__)

InboundPCMCallback = Callable[[bytes], Awaitable[None]]
StateCallback = Callable[[str], Awaitable[None] | None]


def extract_pcm16_mono_from_av_frame(
    frame: av.AudioFrame,
    resampler: av.AudioResampler,
) -> bytes:
    """Resample an incoming decoded WebRTC AudioFrame (e.g. 48kHz stereo) to 16kHz mono s16le."""
    chunks: list[bytes] = []
    for out_frame in resampler.resample(frame):
        # Slice strictly to out_frame.samples * 2 to exclude FFmpeg SIMD linesize padding
        valid_bytes = out_frame.samples * 2
        if valid_bytes > 0:
            raw_plane = bytes(out_frame.planes[0])
            chunks.append(raw_plane[:valid_bytes])
    return b"".join(chunks)


class AgentOutboundAudioTrack(MediaStreamTrack):
    """20ms-clocked outbound WebRTC audio track feeding 16kHz s16le TTS into aiortc Opus VoIP."""

    kind = "audio"

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_playback_state: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.samples_per_frame = int(AUDIO_PTIME * sample_rate)  # 320 samples @ 16kHz (20ms)
        self.bytes_per_frame = self.samples_per_frame * 2  # 640 bytes
        self._buf = bytearray()
        self._on_playback_state = on_playback_state
        self._currently_playing = False
        self._start_monotonic: float | None = None
        self._timestamp: int = 0
        self.frames_sent: int = 0
        self.voiced_bytes_sent: int = 0

    def _set_playing(self, playing: bool) -> None:
        if self._currently_playing != playing:
            self._currently_playing = playing
            if self._on_playback_state is not None:
                self._on_playback_state(playing)

    def enqueue_pcm(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self.readyState != "live":
            return
        even = len(pcm_bytes) & ~1
        if even > 0:
            self._buf.extend(pcm_bytes[:even])
            self._set_playing(True)

    def flush(self) -> None:
        """Immediately discard buffered outbound TTS audio on caller barge-in."""
        self._buf.clear()
        self._set_playing(False)

    @property
    def buffered_ms(self) -> float:
        return (len(self._buf) / 2 / self.sample_rate) * 1000.0

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError

        if self._start_monotonic is None:
            self._start_monotonic = time.monotonic()
            self._timestamp = 0
        else:
            self._timestamp += self.samples_per_frame
            target_time = self._start_monotonic + (self._timestamp / self.sample_rate)
            wait_s = target_time - time.monotonic()
            if wait_s > 0:
                await asyncio.sleep(wait_s)

        if len(self._buf) >= self.bytes_per_frame:
            chunk = bytes(self._buf[: self.bytes_per_frame])
            del self._buf[: self.bytes_per_frame]
            self.voiced_bytes_sent += self.bytes_per_frame
            if not self._buf:
                self._set_playing(False)
        elif self._buf:
            valid = len(self._buf)
            chunk = bytes(self._buf) + (b"\x00" * (self.bytes_per_frame - valid))
            self._buf.clear()
            self.voiced_bytes_sent += valid
            self._set_playing(False)
        else:
            # Continuous silence keepalive prevents WhatsApp 20s no-RTP auto-disconnect
            chunk = b"\x00" * self.bytes_per_frame
            self._set_playing(False)

        frame = av.AudioFrame(format="s16", layout="mono", samples=self.samples_per_frame)
        plane = frame.planes[0]
        if plane.buffer_size > len(chunk):
            plane.update(chunk + (b"\x00" * (plane.buffer_size - len(chunk))))
        else:
            plane.update(chunk[: plane.buffer_size])
        frame.pts = self._timestamp
        frame.sample_rate = self.sample_rate
        frame.time_base = Fraction(1, self.sample_rate)
        self.frames_sent += 1
        return frame


class WhatsAppWebRTCSession:
    """Bidirectional WebRTC peer connection bridging Meta WhatsApp Opus RTP <-> 16kHz PCM."""

    def __init__(
        self,
        *,
        call_id: str,
        on_inbound_pcm: InboundPCMCallback,
        on_playback_state: Callable[[bool], None] | None = None,
        on_connection_state: StateCallback | None = None,
        stun_urls: list[str] | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.call_id = call_id
        self.sample_rate = sample_rate
        self._on_inbound_pcm = on_inbound_pcm
        self._on_connection_state = on_connection_state

        ice_servers = [RTCIceServer(urls=stun_urls)] if stun_urls else []
        self.pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
        self.outbound_track = AgentOutboundAudioTrack(
            sample_rate=sample_rate,
            on_playback_state=on_playback_state,
        )
        # Add outbound audio track BEFORE SDP negotiation so answer advertises sendrecv audio
        self.pc.addTrack(self.outbound_track)

        self._consumer_tasks: set[asyncio.Task[None]] = set()
        self.inbound_frames: int = 0
        self.inbound_pcm_bytes: int = 0
        self._closed = False

        @self.pc.on("track")
        def _on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                task = asyncio.create_task(self._consume_remote_audio(track))
                self._consumer_tasks.add(task)
                task.add_done_callback(self._consumer_tasks.discard)

        @self.pc.on("connectionstatechange")
        async def _on_conn_state() -> None:
            state = self.pc.connectionState
            logger.info("WhatsApp WebRTC [%s] connectionState -> %s", self.call_id, state)
            if self._on_connection_state is not None:
                res = self._on_connection_state(state)
                if hasattr(res, "__await__"):
                    await res  # type: ignore[misc]

    @property
    def connection_state(self) -> str:
        return self.pc.connectionState

    async def _consume_remote_audio(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
        try:
            while not self._closed:
                frame = await track.recv()
                if not isinstance(frame, av.AudioFrame):
                    continue
                pcm = extract_pcm16_mono_from_av_frame(frame, resampler)
                if pcm:
                    self.inbound_frames += 1
                    self.inbound_pcm_bytes += len(pcm)
                    await self._on_inbound_pcm(pcm)
        except MediaStreamError:
            logger.debug("Remote WhatsApp audio track ended for %s", self.call_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error decoding WhatsApp WebRTC audio for %s", self.call_id)

    async def accept_sdp_offer(
        self,
        offer_sdp: str,
        *,
        ice_gather_timeout_s: float = 1.5,
    ) -> str:
        """Apply Meta's RFC 8866 SDP Offer, gather ICE candidates, and return our SDP Answer."""
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
        answer = await self.pc.createAnswer()
        await self.pc.setLocalDescription(answer)
        await self._wait_for_ice_gathering(timeout_s=ice_gather_timeout_s)
        assert self.pc.localDescription is not None
        return self.pc.localDescription.sdp

    async def create_sdp_offer(self, *, ice_gather_timeout_s: float = 1.5) -> str:
        """Create an outbound SDP Offer (for business-initiated calls or WebRTC loopback tests)."""
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)
        await self._wait_for_ice_gathering(timeout_s=ice_gather_timeout_s)
        assert self.pc.localDescription is not None
        return self.pc.localDescription.sdp

    async def apply_sdp_answer(self, answer_sdp: str) -> None:
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=answer_sdp, type="answer"))

    async def _wait_for_ice_gathering(self, timeout_s: float = 1.5) -> None:
        if self.pc.iceGatheringState == "complete" or timeout_s <= 0:
            return
        done = asyncio.Event()

        @self.pc.on("icegatheringstatechange")
        def _check() -> None:
            if self.pc.iceGatheringState == "complete":
                done.set()

        if self.pc.iceGatheringState == "complete":
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(done.wait(), timeout=timeout_s)

    def enqueue_tts_pcm(self, pcm_bytes: bytes) -> None:
        self.outbound_track.enqueue_pcm(pcm_bytes)

    def flush_outbound_audio(self) -> None:
        self.outbound_track.flush()

    def stats(self) -> dict[str, Any]:
        return {
            "connection_state": self.pc.connectionState,
            "ice_connection_state": self.pc.iceConnectionState,
            "ice_gathering_state": self.pc.iceGatheringState,
            "inbound_frames": self.inbound_frames,
            "inbound_pcm_bytes": self.inbound_pcm_bytes,
            "outbound_frames": self.outbound_track.frames_sent,
            "outbound_voiced_bytes": self.outbound_track.voiced_bytes_sent,
            "outbound_buffered_ms": round(self.outbound_track.buffered_ms, 1),
        }

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.outbound_track.flush()
        self.outbound_track.stop()
        for task in list(self._consumer_tasks):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._consumer_tasks.clear()
        with contextlib.suppress(Exception):
            await self.pc.close()
