"""Deterministic offline adapters for smoke tests and harness development."""

from __future__ import annotations

import hashlib
import random

from .base import ASRResult, TTSMeasurement


class FakeASR:
    name = "fake:asr"

    def __init__(
        self,
        latency_ms: float = 80.0,
        responses: dict[str, str] | None = None,
        default_text: str = "fake transcript",
        jitter_ms: float = 0.0,
        seed: int = 1,
    ):
        self.latency_ms = max(0.0, latency_ms)
        self.responses = responses or {}
        self.default_text = default_text
        self.jitter_ms = max(0.0, jitter_ms)
        self._rng = random.Random(seed)

    async def transcribe(self, wav_bytes: bytes) -> ASRResult:
        digest = hashlib.sha256(wav_bytes).hexdigest()
        text = self.responses.get(digest, self.default_text)
        jitter = self._rng.uniform(-self.jitter_ms, self.jitter_ms) if self.jitter_ms else 0.0
        latency = max(0.0, self.latency_ms + jitter)
        return ASRResult(text=text, latency_ms=round(latency, 2))

    async def aclose(self) -> None:
        return None


class FakeTTS:
    name = "fake:tts"

    def __init__(
        self,
        first_audio_ms: float = 120.0,
        leading_silence_ms: float = 40.0,
        connect_ms: float = 30.0,
        connect_mode: str = "warm",
    ):
        self.first_audio_ms = max(0.0, first_audio_ms)
        self.leading_silence_ms = max(0.0, leading_silence_ms)
        self.connect_ms = max(0.0, connect_ms)
        self.connect_mode = connect_mode

    async def synthesize(self, text: str) -> TTSMeasurement:
        connect = self.connect_ms
        first_audio = self.first_audio_ms + (connect if self.connect_mode == "cold" else 0.0)
        latency = first_audio + self.leading_silence_ms
        audio_ms = max(300.0, len(text) * 120.0)
        total_ms = first_audio + 80.0 + 0.15 * audio_ms
        return TTSMeasurement(
            latency_ms=round(latency, 2),
            first_audio_ms=round(first_audio, 2),
            leading_silence_ms=round(self.leading_silence_ms, 2),
            total_ms=round(total_ms, 2),
            audio_ms=round(audio_ms, 2),
            rtf=round(total_ms / audio_ms, 4) if audio_ms else None,
            connect_ms=round(connect, 2),
            frames=4,
            bytes=int(audio_ms * 48.0),
            audible=True,
        )

    async def aclose(self) -> None:
        return None
