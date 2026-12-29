import io
import math
import struct
import sys
import wave
from array import array

DEFAULT_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # 16-bit signed PCM (pcm_s16le)


def _pcm_bytes_to_int16_array(pcm_bytes: bytes) -> array:
    even_len = len(pcm_bytes) & ~1
    samples = array("h")
    if even_len == 0:
        return samples
    samples.frombytes(pcm_bytes[:even_len])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _int16_array_to_pcm_bytes(samples: array) -> bytes:
    if sys.byteorder != "little":
        copied = array("h", samples)
        copied.byteswap()
        return copied.tobytes()
    return samples.tobytes()


def pcm16_duration_ms(pcm_bytes: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> float:
    num_samples = len(pcm_bytes) // BYTES_PER_SAMPLE
    if sample_rate <= 0:
        return 0.0
    return (num_samples / sample_rate) * 1000.0


def frame_byte_size(frame_ms: int = 20, sample_rate: int = DEFAULT_SAMPLE_RATE) -> int:
    samples_per_frame = int((sample_rate * frame_ms) / 1000)
    return samples_per_frame * BYTES_PER_SAMPLE


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute Root-Mean-Square amplitude [0.0 .. 32768.0] of mono pcm_s16le."""
    samples = _pcm_bytes_to_int16_array(pcm_bytes)
    n = len(samples)
    if n == 0:
        return 0.0
    energy = sum(s * s for s in samples)
    return math.sqrt(energy / n)


def pcm16_dbfs(pcm_bytes: bytes) -> float:
    rms = pcm16_rms(pcm_bytes)
    if rms <= 1e-6:
        return -96.0
    return max(-96.0, 20.0 * math.log10(rms / 32768.0))


def pcm16_zero_crossing_rate(pcm_bytes: bytes) -> float:
    samples = _pcm_bytes_to_int16_array(pcm_bytes)
    n = len(samples)
    if n < 2:
        return 0.0
    crossings = 0
    prev = samples[0]
    for cur in samples[1:]:
        if (prev >= 0 > cur) or (prev < 0 <= cur):
            crossings += 1
        prev = cur
    return crossings / (n - 1)


def chunk_pcm_frames(
    pcm_bytes: bytes,
    frame_ms: int = 20,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    pad_last: bool = False,
) -> list[bytes]:
    size = frame_byte_size(frame_ms=frame_ms, sample_rate=sample_rate)
    if size <= 0 or not pcm_bytes:
        return []
    frames: list[bytes] = []
    for offset in range(0, len(pcm_bytes), size):
        chunk = pcm_bytes[offset : offset + size]
        if len(chunk) < size:
            if not pad_last:
                break
            chunk = chunk + (b"\x00" * (size - len(chunk)))
        frames.append(chunk)
    return frames


def resample_pcm16_mono(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation mono 16-bit PCM resampler (e.g. 24kHz/48kHz -> 16kHz)."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes[: len(pcm_bytes) & ~1]
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive integers.")

    src = _pcm_bytes_to_int16_array(pcm_bytes)
    n_src = len(src)
    if n_src == 0:
        return b""
    if n_src == 1:
        return _int16_array_to_pcm_bytes(src)

    n_dst = max(1, int(round(n_src * (dst_rate / src_rate))))
    ratio = src_rate / dst_rate
    dst = array("h", [0] * n_dst)
    max_idx = n_src - 1

    for i in range(n_dst):
        pos = i * ratio
        idx = int(pos)
        if idx >= max_idx:
            val = src[max_idx]
        else:
            frac = pos - idx
            val = int(round(src[idx] * (1.0 - frac) + src[idx + 1] * frac))
        if val > 32767:
            val = 32767
        elif val < -32768:
            val = -32768
        dst[i] = val

    return _int16_array_to_pcm_bytes(dst)


def pcm16_to_wav(
    pcm_bytes: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE, channels: int = 1
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(BYTES_PER_SAMPLE)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[: len(pcm_bytes) & ~1])
    return buf.getvalue()


def strip_wav_header_if_present(data: bytes) -> bytes:
    """Strip standard RIFF/WAVE header if a streaming TTS endpoint prepends one."""
    if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        # Locate 'data' subchunk dynamically in case extra fmt/fact chunks exist
        offset = 12
        while offset + 8 <= len(data):
            chunk_id = data[offset : offset + 4]
            chunk_size = struct.unpack("<I", data[offset + 4 : offset + 8])[0]
            if chunk_id == b"data":
                return data[offset + 8 :]
            if chunk_size == 0xFFFFFFFF:
                break
            offset += 8 + chunk_size
        return data[44:]
    return data


def wav_to_pcm16(wav_bytes: bytes, target_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Decode WAV bytes (mono/stereo, 8/16/32-bit) into mono 16-bit PCM at target_rate."""
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = _pcm_bytes_to_int16_array(raw)
    elif sampwidth == 1:
        samples = array("h", ((b - 128) << 8 for b in raw))
    elif sampwidth == 4:
        even4 = len(raw) - (len(raw) % 4)
        ints = struct.unpack(f"<{even4 // 4}i", raw[:even4])
        samples = array("h", (max(-32768, min(32767, v >> 16)) for v in ints))
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        mono = array("h")
        total = len(samples) - (len(samples) % channels)
        for i in range(0, total, channels):
            avg = sum(samples[i : i + channels]) // channels
            mono.append(avg)
        samples = mono

    mono_bytes = _int16_array_to_pcm_bytes(samples)
    return resample_pcm16_mono(mono_bytes, src_rate=src_rate, dst_rate=target_rate)


def generate_silence_pcm(duration_ms: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    num_samples = max(0, int((sample_rate * duration_ms) / 1000))
    return b"\x00" * (num_samples * BYTES_PER_SAMPLE)


def synthesize_speech_like_pcm(
    text: str,
    language: str = "ar",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: int = 4200,
) -> bytes:
    """Generate syllable-cadenced harmonic voice-band PCM for offline streaming & VAD tests."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return generate_silence_pcm(160, sample_rate=sample_rate)

    base_f0 = 175.0 if language.startswith("ar") else 155.0
    samples = array("h")
    two_pi = 2.0 * math.pi

    for w_idx, word in enumerate(words[:28]):
        # Approximate duration per word (95ms..220ms) with smooth attack/decay envelope
        dur_ms = min(220, max(95, 55 + len(word) * 18))
        n_word = int((sample_rate * dur_ms) / 1000)
        f0 = base_f0 + ((w_idx % 4) - 1.5) * 11.0
        for i in range(n_word):
            t = i / sample_rate
            progress = i / max(1, n_word)
            env = math.sin(math.pi * progress) ** 0.45
            # Fundamental + first two speech formants
            wave_val = (
                0.62 * math.sin(two_pi * f0 * t)
                + 0.26 * math.sin(two_pi * (f0 * 2.0) * t)
                + 0.12 * math.sin(two_pi * (f0 * 3.0) * t)
            )
            sample = int(amplitude * env * wave_val)
            samples.append(max(-32767, min(32767, sample)))

        # Short 35ms inter-word micro-pause (stays well inside VAD hangover)
        gap_samples = int((sample_rate * 35) / 1000)
        samples.extend([0] * gap_samples)

    return _int16_array_to_pcm_bytes(samples)
