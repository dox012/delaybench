"""Audio helpers: WAV metadata and streaming TTS timing measurements."""

from __future__ import annotations

import array
import io
import math
import sys
import time
import wave
from dataclasses import dataclass, field


def wav_info(data: bytes) -> dict[str, float | int]:
    """Return sample rate, channels, width, frame count and duration of a WAV."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate = w.getframerate()
            channels = w.getnchannels()
            width = w.getsampwidth()
            frames = w.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a readable PCM WAV file: {exc}") from exc
    duration_ms = frames / rate * 1000.0 if rate else 0.0
    return {
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "frames": frames,
        "duration_ms": round(duration_ms, 2),
    }


def read_wav_mono_float32(data: bytes) -> tuple[int, list[float]]:
    """Decode a 16-bit mono PCM WAV into normalized float samples in [-1, 1]."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a readable PCM WAV file: {exc}") from exc
    if channels != 1 or width != 2:
        raise ValueError(
            "streaming ASR requires 16-bit mono PCM WAV; "
            f"got {width * 8}-bit, {channels} channel(s)"
        )
    if rate <= 0:
        raise ValueError("WAV sample rate must be positive")
    samples = pcm16_samples(frames)
    return rate, [s / 32768.0 for s in samples]


def pcm16_samples(pcm: bytes) -> array.array:
    samples = array.array("h")
    usable = pcm[: len(pcm) - (len(pcm) % 2)]
    samples.frombytes(usable)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def leading_silence_ms(
    pcm: bytes,
    rate: int,
    rms_threshold: float = 200.0,
    window_ms: float = 10.0,
) -> float | None:
    """Duration of leading low-energy PCM, or None when no audible window exists.

    A window is considered audible when its RMS is at least ``rms_threshold``
    in 16-bit sample units. The default 200 is about -44 dBFS.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    samples = pcm16_samples(pcm)
    if not samples:
        return None
    window = max(1, int(rate * window_ms / 1000.0))
    for start in range(0, len(samples), window):
        chunk = samples[start : start + window]
        if not chunk:
            break
        rms = math.sqrt(sum(int(s) * int(s) for s in chunk) / len(chunk))
        if rms >= rms_threshold:
            return round(start / rate * 1000.0, 2)
    return None


@dataclass
class TTSStreamMeter:
    """Collect streaming PCM frames and compute client-observed TTS latency."""

    start_time: float
    rate: int = 24_000
    silence_rms: float = 200.0
    window_ms: float = 10.0
    _pcm: bytearray = field(default_factory=bytearray)
    _first_audio_at: float | None = None
    _finish_at: float | None = None
    _frames: int = 0
    _bytes: int = 0

    def note_audio(self, data: bytes, at: float | None = None) -> None:
        if not data:
            return
        t = time.perf_counter() if at is None else at
        if self._first_audio_at is None:
            self._first_audio_at = t
        self._frames += 1
        self._bytes += len(data)
        self._pcm.extend(data)

    def note_finish(self, at: float | None = None) -> None:
        self._finish_at = time.perf_counter() if at is None else at

    def result(self) -> dict[str, float | int | bool | None]:
        leading = leading_silence_ms(
            bytes(self._pcm), self.rate, self.silence_rms, self.window_ms
        )
        audio_ms = (len(self._pcm) // 2) / self.rate * 1000.0 if self.rate > 0 else 0.0
        first_audio_ms = (
            round((self._first_audio_at - self.start_time) * 1000.0, 2)
            if self._first_audio_at is not None
            else None
        )
        end_at = self._finish_at if self._finish_at is not None else time.perf_counter()
        total_ms = round((end_at - self.start_time) * 1000.0, 2)
        audible_ttfa_ms = None
        if first_audio_ms is not None and leading is not None:
            # Playback starts when the first PCM frame arrives. Any leading
            # silence in that stream is heard before the first sound.
            audible_ttfa_ms = round(first_audio_ms + leading, 2)
        return {
            "first_audio_ms": first_audio_ms,
            "leading_silence_ms": leading,
            "audible_ttfa_ms": audible_ttfa_ms,
            "total_ms": total_ms,
            "audio_ms": round(audio_ms, 2),
            "rtf": round(total_ms / audio_ms, 4) if audio_ms > 0 else None,
            "frames": self._frames,
            "bytes": self._bytes,
            "audible": leading is not None,
        }
