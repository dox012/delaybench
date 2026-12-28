"""Provider-neutral adapter interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class DelayBenchError(RuntimeError):
    """A provider or audio error with a safe, user-facing message."""


@dataclass(frozen=True)
class ASRResult:
    text: str
    latency_ms: float
    streaming: dict[str, Any] | None = None


@dataclass(frozen=True)
class TTSMeasurement:
    latency_ms: float | None
    first_audio_ms: float | None
    leading_silence_ms: float | None
    total_ms: float
    audio_ms: float
    rtf: float | None
    connect_ms: float | None = None
    frames: int | None = None
    bytes: int | None = None
    audible: bool = True


class ASRAdapter(Protocol):
    name: str

    async def transcribe(self, wav_bytes: bytes) -> ASRResult: ...

    async def aclose(self) -> None: ...


class TTSAdapter(Protocol):
    name: str

    async def synthesize(self, text: str) -> TTSMeasurement: ...

    async def aclose(self) -> None: ...
