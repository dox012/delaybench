"""sherpa-onnx streaming ASR adapter (CPU / ONNX Runtime)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..audio import read_wav_mono_float32
from .base import ASRResult, DelayBenchError


@dataclass(frozen=True)
class SherpaModelFiles:
    model_type: str
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path | None = None


def _is_int8(path: Path) -> bool:
    return "int8" in path.name.lower()


def _pick_precision(matches: list[Path], precision: str) -> Path | None:
    int8 = [p for p in matches if _is_int8(p)]
    fp32 = [p for p in matches if not _is_int8(p)]
    if precision == "int8":
        return int8[0] if int8 else None
    if precision == "fp32":
        return fp32[0] if fp32 else None
    # auto: int8 is the CPU-friendly path, fall back to fp32 if it is all there is
    return int8[0] if int8 else (fp32[0] if fp32 else None)


def _role_matches(model_dir: Path, role: str) -> list[Path]:
    return sorted(p for p in model_dir.glob(f"{role}*.onnx") if p.is_file())


def _find_role(model_dir: Path, role: str, precision: str) -> Path:
    matches = _role_matches(model_dir, role)
    if not matches:
        raise DelayBenchError(f"missing {role}*.onnx in model directory {model_dir}")
    chosen = _pick_precision(matches, precision)
    if chosen is None:
        available = ", ".join(p.name for p in matches)
        raise DelayBenchError(
            f"no {precision} {role} model in {model_dir} (available: {available})"
        )
    return chosen


def discover_model_files(
    model_dir: str | Path,
    *,
    model_type: str = "auto",
    precision: str = "auto",
) -> SherpaModelFiles:
    """Resolve tokens/encoder/decoder/joiner files in a sherpa-onnx model directory.

    The streaming transducer archives ship int8 and fp32 variants next to each
    other (e.g. ``encoder-epoch-99-avg-1.int8.onnx``); ``precision="auto"``
    prefers int8.
    """
    if model_type not in {"auto", "transducer", "paraformer"}:
        raise DelayBenchError(f"unsupported model_type: {model_type}")
    if precision not in {"auto", "int8", "fp32"}:
        raise DelayBenchError(f"unsupported precision: {precision}")

    root = Path(model_dir)
    if not root.is_dir():
        raise DelayBenchError(f"model directory not found: {root}")
    tokens = root / "tokens.txt"
    if not tokens.is_file():
        raise DelayBenchError(f"missing tokens.txt in model directory {root}")

    has_joiner = bool(_role_matches(root, "joiner"))
    if model_type == "auto":
        model_type = "transducer" if has_joiner else "paraformer"

    encoder = _find_role(root, "encoder", precision)
    decoder = _find_role(root, "decoder", precision)
    if model_type == "transducer":
        joiner = _find_role(root, "joiner", precision)
        return SherpaModelFiles(
            model_type="transducer",
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
        )
    return SherpaModelFiles(
        model_type="paraformer",
        tokens=tokens,
        encoder=encoder,
        decoder=decoder,
    )


class SherpaOnnxStreamingASR:
    """Stream WAV audio into sherpa-onnx's ``OnlineRecognizer`` on CPU.

    By default the audio is fed in small chunks paced against the wall clock
    (``realtime=True``) to emulate a live microphone. Each trial reports:

    - ``first_text_ms``: start of audio -> first non-empty result (partial, or
      the final transcript when no partial appeared before the end)
    - ``eos_to_final_ms``: end of the real audio feed -> final transcript
      (this is also ``latency_ms``, the streaming analog of time-to-transcript)
    - ``compute_ms`` / ``rtf``: wall time inside ``decode_stream`` calls and
      the ratio to audio duration

    ``realtime=False`` feeds audio as fast as possible; useful for a quick
    smoke test, but then first-text timing no longer reflects a live stream.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        model_type: str = "auto",
        precision: str = "auto",
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
        max_active_paths: int = 4,
        feed_ms: float = 20.0,
        realtime: bool = True,
        tail_padding_s: float = 1.2,
        model_sample_rate: int = 16_000,
        provider: str = "cpu",
        recognizer: Any | None = None,
    ):
        if feed_ms <= 0:
            raise DelayBenchError("feed_ms must be positive")
        if num_threads < 1:
            raise DelayBenchError("num_threads must be at least 1")
        if max_active_paths < 1:
            raise DelayBenchError("max_active_paths must be at least 1")
        if model_sample_rate <= 0:
            raise DelayBenchError("model_sample_rate must be positive")
        if tail_padding_s < 0:
            raise DelayBenchError("tail_padding_s must not be negative")
        if decoding_method not in {"greedy_search", "modified_beam_search"}:
            raise DelayBenchError(
                "decoding_method must be 'greedy_search' or 'modified_beam_search'"
            )

        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.precision = precision
        self.num_threads = num_threads
        self.decoding_method = decoding_method
        self.max_active_paths = max_active_paths
        self.feed_ms = feed_ms
        self.realtime = realtime
        self.tail_padding_s = tail_padding_s
        self.model_sample_rate = model_sample_rate
        self.provider = provider

        if recognizer is not None:
            self.model_type = model_type if model_type != "auto" else "transducer"
            self.model_files: SherpaModelFiles | None = None
            self._recognizer = recognizer
        else:
            if model_dir is None:
                raise DelayBenchError("model_dir is required")
            files = discover_model_files(
                model_dir, model_type=model_type, precision=precision
            )
            self.model_type = files.model_type
            self.model_files = files
            if files.model_type == "paraformer":
                # The streaming paraformer recognizer only supports greedy search.
                self.decoding_method = "greedy_search"
            self._recognizer = self._create_recognizer(files)
        self.name = f"sherpa-onnx:streaming-{self.model_type}"

    def _create_recognizer(self, files: SherpaModelFiles):
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise DelayBenchError(
                "sherpa-onnx is not installed; run: pip install 'delaybench[sherpa]'"
            ) from exc
        common = dict(
            tokens=str(files.tokens),
            encoder=str(files.encoder),
            decoder=str(files.decoder),
            num_threads=self.num_threads,
            sample_rate=int(self.model_sample_rate),
            enable_endpoint_detection=False,
            provider=self.provider,
        )
        if files.model_type == "transducer":
            assert files.joiner is not None
            return sherpa_onnx.OnlineRecognizer.from_transducer(
                joiner=str(files.joiner),
                decoding_method=self.decoding_method,
                max_active_paths=self.max_active_paths,
                **common,
            )
        return sherpa_onnx.OnlineRecognizer.from_paraformer(
            decoding_method="greedy_search",
            **common,
        )

    def _drain(self, stream) -> tuple[float, str]:
        """Decode every ready chunk on ``stream``; return (compute_s, text)."""
        spent = 0.0
        while self._recognizer.is_ready(stream):
            t0 = time.perf_counter()
            self._recognizer.decode_stream(stream)
            spent += time.perf_counter() - t0
        text = (self._recognizer.get_result(stream) or "").strip()
        return spent, text

    async def transcribe(self, wav_bytes: bytes) -> ASRResult:
        if not wav_bytes:
            raise DelayBenchError("empty WAV input")
        try:
            rate, samples = read_wav_mono_float32(wav_bytes)
        except ValueError as exc:
            raise DelayBenchError(str(exc)) from exc
        if not samples:
            raise DelayBenchError("empty WAV input")

        total_samples = len(samples)
        audio_s = total_samples / rate
        audio_ms = audio_s * 1000.0
        chunk_samples = max(1, int(round(rate * self.feed_ms / 1000.0)))
        stream = self._recognizer.create_stream()

        start = time.perf_counter()
        compute_s = 0.0
        first_text_at: float | None = None
        last_text = ""
        partial_updates = 0
        chunks = 0

        for offset in range(0, total_samples, chunk_samples):
            if self.realtime:
                delay = start + offset / rate - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            chunk = samples[offset : offset + chunk_samples]
            stream.accept_waveform(rate, chunk)
            chunks += 1
            spent, text = self._drain(stream)
            compute_s += spent
            if text and first_text_at is None:
                first_text_at = time.perf_counter()
            if text and text != last_text:
                partial_updates += 1
                last_text = text

        if self.realtime:
            # Signal end of input only once the last real sample would have arrived.
            delay = start + audio_s - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        eos_at = time.perf_counter()

        if self.tail_padding_s > 0:
            pad = int(self.tail_padding_s * rate)
            if pad > 0:
                stream.accept_waveform(rate, [0.0] * pad)
        input_finished = getattr(stream, "input_finished", None)
        if callable(input_finished):
            input_finished()
        spent, final_text = self._drain(stream)
        compute_s += spent
        final_at = time.perf_counter()
        if final_text and final_text != last_text:
            partial_updates += 1
        if final_text and first_text_at is None:
            first_text_at = final_at

        eos_to_final_ms = round(max(0.0, (final_at - eos_at) * 1000.0), 2)
        first_text_ms = (
            round(max(0.0, (first_text_at - start) * 1000.0), 2)
            if first_text_at is not None
            else None
        )
        compute_ms = round(compute_s * 1000.0, 2)
        rtf = round(compute_ms / audio_ms, 4) if audio_ms > 0 else None
        streaming = {
            "first_text_ms": first_text_ms,
            "eos_to_final_ms": eos_to_final_ms,
            "compute_ms": compute_ms,
            "rtf": rtf,
            "partial_updates": partial_updates,
            "chunks": chunks,
        }
        return ASRResult(
            text=final_text,
            latency_ms=eos_to_final_ms,
            streaming=streaming,
        )

    async def aclose(self) -> None:
        return None
