"""MOSS-TTS-Nano ONNX CPU streaming backend for the DelayBench TTS demo.

MOSS-TTS-Nano (OpenMOSS) is a native streaming autoregressive TTS model: an
audio tokenizer + small LLM decode audio frames token-by-token, and the codec
decoder streams 48 kHz stereo PCM. This module uses the pure ONNX/numpy
runtime vendored in ``moss_ort_runtime.py`` (from OpenMOSS/MOSS-TTS-Nano,
Apache-2.0) and avoids torch / WeTextProcessing text normalization.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from delaybench.adapters.base import DelayBenchError  # noqa: E402
from delaybench.audio import TTSStreamMeter  # noqa: E402

_MANIFEST_CANDIDATES = (
    "browser_poc_manifest.json",
    "MOSS-TTS-Nano-100M-ONNX/browser_poc_manifest.json",
)


def _metrics_from_meter(
    result: dict[str, Any], *, connect_ms: float | None, sample_rate: int
) -> dict[str, Any]:
    return {
        "sample_rate": sample_rate,
        "first_audio_ms": result["first_audio_ms"],
        "leading_silence_ms": result["leading_silence_ms"],
        "audible_ttfa_ms": result["audible_ttfa_ms"],
        "latency_ms": result["audible_ttfa_ms"],
        "total_ms": result["total_ms"],
        "audio_ms": result["audio_ms"],
        "rtf": result["rtf"],
        "frames": result["frames"],
        "bytes": result["bytes"],
        "audible": result["audible"],
        "connect_ms": connect_ms,
    }


def find_moss_manifest(model_dir: str | Path) -> Path | None:
    root = Path(model_dir).expanduser()
    for rel in _MANIFEST_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


def find_moss_model_dir(root: str | Path) -> Path | None:
    root = Path(root).expanduser()
    if find_moss_manifest(root) is not None:
        return root
    return None


class MossTTSBackend:
    id = "moss"
    label = "MOSS-TTS-Nano（本地流式 CPU）"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 4,
        voice: str | None = None,
        sample_mode: str = "fixed",
        max_new_frames: int | None = None,
        do_sample: bool = True,
        seed: int = 1234,
    ):
        if num_threads < 1:
            raise DelayBenchError("MOSS TTS num_threads must be at least 1")
        if sample_mode not in {"fixed", "greedy", "full"}:
            raise DelayBenchError(
                "MOSS sample_mode must be 'fixed', 'greedy' or 'full'"
            )
        self.model_dir = Path(model_dir).expanduser()
        manifest_path = find_moss_manifest(self.model_dir)
        if manifest_path is None:
            raise DelayBenchError(
                f"MOSS-TTS-Nano browser_poc_manifest.json not found under {self.model_dir}"
            )
        self.num_threads = int(num_threads)
        self.seed = int(seed)
        self.sample_mode = sample_mode
        self.max_new_frames = int(max_new_frames) if max_new_frames else None
        self.do_sample = bool(do_sample)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_dir = manifest_path.parent
        model_files = manifest.get("model_files", {})
        tts_meta_path = (manifest_dir / model_files["tts_meta"]).resolve()
        codec_meta_path = (manifest_dir / model_files["codec_meta"]).resolve()
        self.tokenizer_path = (
            manifest_dir / model_files.get("tokenizer_model", "tokenizer.model")
        ).resolve()
        for p in (tts_meta_path, codec_meta_path, self.tokenizer_path):
            if not p.is_file():
                raise DelayBenchError(f"MOSS-TTS-Nano model file missing: {p}")
        tts_meta = json.loads(tts_meta_path.read_text(encoding="utf-8"))
        codec_meta = json.loads(codec_meta_path.read_text(encoding="utf-8"))
        required = [
            (tts_meta_path.parent, name)
            for name in tts_meta.get("files", {}).values()
        ] + [
            (codec_meta_path.parent, name)
            for name in codec_meta.get("files", {}).values()
        ]
        for base, name in required:
            if not (base / name).is_file():
                raise DelayBenchError(f"MOSS-TTS-Nano model file missing: {base / name}")
        for base, meta in (
            (tts_meta_path.parent, tts_meta),
            (codec_meta_path.parent, codec_meta),
        ):
            external = meta.get("external_data_files") or {}
            if isinstance(external, dict):
                data_names = [
                    name
                    for value in external.values()
                    for name in ([value] if isinstance(value, str) else value)
                ]
            else:
                data_names = list(external)
            for name in data_names:
                candidate = base / name
                if not candidate.is_file():
                    raise DelayBenchError(
                        f"MOSS-TTS-Nano external data file missing: {candidate}"
                    )

        voices = manifest.get("builtin_voices", [])
        if not voices:
            raise DelayBenchError("MOSS-TTS-Nano manifest has no builtin voices")
        self.voices = [str(v["voice"]) for v in voices]
        if voice is not None and str(voice).strip():
            wanted = str(voice).strip()
            if wanted not in self.voices:
                raise DelayBenchError(
                    f"invalid MOSS voice {voice!r}; available: {', '.join(self.voices)}"
                )
            self.default_voice = wanted
        else:
            self.default_voice = self.voices[0]
        self._prompt_codes: dict[str, list[list[int]]] = {
            str(v["voice"]): v["prompt_audio_codes"] for v in voices
        }
        codec_config = codec_meta.get("codec_config", {})
        self.sample_rate = int(codec_config.get("sample_rate", 48000))
        self.num_speakers = len(self.voices)
        self._runtime: Any = None
        self._sp: Any = None
        self._load_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._pending: set[asyncio.Task] = set()

    def ensure_loaded(self) -> None:
        if self._runtime is not None:
            return
        with self._load_lock:
            if self._runtime is not None:
                return
            try:
                import numpy  # noqa: F401
                import onnxruntime  # noqa: F401
                import sentencepiece as spm
            except ImportError as exc:
                raise DelayBenchError(
                    "MOSS-TTS-Nano requires onnxruntime and sentencepiece; "
                    "pip install onnxruntime sentencepiece"
                ) from exc
            try:
                from moss_ort_runtime import OrtCpuRuntime
            except ImportError as exc:
                raise DelayBenchError(
                    "missing moss_ort_runtime.py next to moss_tts_backend.py"
                ) from exc
            rt = OrtCpuRuntime(
                self.model_dir,
                thread_count=self.num_threads,
                max_new_frames=self.max_new_frames,
                do_sample=self.do_sample,
                sample_mode=self.sample_mode,
            )
            self._manifest_max_frames = int(
                rt.manifest["generation_defaults"].get("max_new_frames", 375)
            )
            try:
                sp = spm.SentencePieceProcessor(model_file=str(self.tokenizer_path))
            except Exception as exc:  # noqa: BLE001
                raise DelayBenchError(f"failed to load MOSS tokenizer: {exc}") from exc
            self._runtime = rt
            self._sp = sp

    def _split_text(self, text: str, max_tokens: int = 75) -> list[str]:
        def count(s: str) -> int:
            return len(self._sp.encode(s, out_type=int))

        text = text.strip()
        if not text:
            return []
        if count(text) <= max_tokens:
            return [text]
        pieces: list[str] = []

        def split_hard(part: str) -> None:
            remaining = part.strip()
            while remaining:
                lo, hi = 1, len(remaining)
                best = 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if count(remaining[:mid]) <= max_tokens:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                piece = remaining[:best].strip()
                if piece:
                    pieces.append(piece)
                remaining = remaining[best:].strip()

        sentence_parts = re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]?", text) or [text]
        for part in sentence_parts:
            part = part.strip()
            if not part:
                continue
            if count(part) <= max_tokens:
                pieces.append(part)
                continue
            clause_parts = re.findall(r"[^，,、：:]+[，,、：:]?", part) or [part]
            for clause in clause_parts:
                clause = clause.strip()
                if not clause:
                    continue
                if count(clause) <= max_tokens:
                    pieces.append(clause)
                else:
                    split_hard(clause)
        return [p for p in pieces if p]

    @staticmethod
    def _to_pcm16(samples: Any) -> bytes:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return b""
        arr = np.clip(arr, -1.0, 1.0)
        return (arr * 32767.0).astype("<i2").tobytes()

    async def stream(
        self, text: str, voice: str, model: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]:
        text = text.strip()
        if not text:
            raise DelayBenchError("empty text")
        await asyncio.to_thread(self.ensure_loaded)
        voice_name = (voice or self.default_voice).strip()
        if voice_name not in self._prompt_codes:
            voice_name = self.default_voice
        prompt_codes = self._prompt_codes[voice_name]
        text_chunks = self._split_text(text)
        if not text_chunks:
            raise DelayBenchError("empty text after splitting")

        import numpy as np
        from moss_ort_runtime import _resolve_stream_decode_frame_budget

        rate = self.sample_rate
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel_flag = threading.Event()
        start = time.perf_counter()
        meter = TTSStreamMeter(start_time=start, rate=rate, silence_rms=200.0)
        yield (
            "start",
            {
                "sample_rate": rate,
                "voice": voice_name,
                "provider": self.id,
                "connect_ms": 0.0,
                "transport": "onnx",
            },
        )

        class _Cancelled(Exception):
            pass

        def worker() -> None:
            with self._thread_lock:
                if cancel_flag.is_set():
                    return
                try:
                    rt = self._runtime
                    sp = self._sp
                    for chunk_index, chunk_text in enumerate(text_chunks):
                        if cancel_flag.is_set():
                            return
                        if chunk_index > 0:
                            pause = np.zeros(int(0.20 * rate), dtype=np.float32)
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                ("audio_arr", (pause, time.perf_counter())),
                            )
                        token_ids = [int(x) for x in sp.encode(chunk_text, out_type=int)]
                        if not token_ids:
                            continue
                        # Cap frames per text piece: stochastic decoding can
                        # occasionally run to max_new_frames (=30 s of mostly
                        # silence) on short inputs. ~6 frames/token + margin is
                        # generous for normal speech while bounding runaways.
                        original_max = int(getattr(self, "_manifest_max_frames", 375))
                        rt.manifest["generation_defaults"]["max_new_frames"] = max(
                            16, min(original_max, int(len(token_ids) * 6) + 12)
                        )
                        # Reset the sampling RNG per text piece so each utterance is
                        # reproducible and decoding cannot drift into runaway silence.
                        rt.rng = np.random.default_rng(self.seed + chunk_index * 1000)
                        rows = rt.build_voice_clone_request_rows(
                            prompt_codes, token_ids
                        )
                        pending_frames: list[list[int]] = []
                        emitted_samples = 0
                        first_emit_at: float | None = None
                        rt.codec_streaming_session.reset()

                        def decode_pending(force: bool) -> None:
                            nonlocal emitted_samples, first_emit_at
                            if not pending_frames:
                                return
                            budget = _resolve_stream_decode_frame_budget(
                                emitted_samples, rate, first_emit_at
                            )
                            if not force and len(pending_frames) < max(1, budget):
                                return
                            count = (
                                len(pending_frames)
                                if force
                                else min(len(pending_frames), max(1, budget))
                            )
                            frame_chunk = pending_frames[:count]
                            del pending_frames[:count]
                            decoded = rt.codec_streaming_session.run_frames(frame_chunk)
                            if decoded is None:
                                return
                            audio, audio_length = decoded
                            if audio_length <= 0:
                                return
                            if first_emit_at is None:
                                first_emit_at = time.perf_counter()
                            emitted_samples += audio_length
                            channels = np.asarray(
                                audio[0, :, :audio_length], dtype=np.float32
                            )
                            mono = (
                                channels.mean(axis=0)
                                if channels.ndim == 2
                                else channels.reshape(-1)
                            )
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                (
                                    "audio_arr",
                                    (mono.copy(), time.perf_counter()),
                                ),
                            )

                        def on_frame(_all_frames, _step_index, frame) -> None:
                            if cancel_flag.is_set():
                                raise _Cancelled()
                            pending_frames.append(list(frame))
                            decode_pending(False)

                        rt.generate_audio_frames(rows, on_frame=on_frame)
                        decode_pending(True)
                        rt.codec_streaming_session.reset()
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except _Cancelled:
                    return
                except Exception as exc:  # noqa: BLE001
                    if cancel_flag.is_set():
                        return
                    try:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
                    except RuntimeError:
                        pass

        task = asyncio.create_task(asyncio.to_thread(worker))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "audio_arr":
                    arr, ts = payload
                    pcm = self._to_pcm16(arr)
                    if pcm:
                        meter.note_audio(pcm, ts)
                        yield ("audio", pcm)
                elif kind == "done":
                    meter.note_finish(time.perf_counter())
                    yield (
                        "done",
                        _metrics_from_meter(
                            meter.result(), connect_ms=0.0, sample_rate=rate
                        ),
                    )
                    break
                elif kind == "error":
                    raise DelayBenchError(f"MOSS TTS failed: {payload}")
        finally:
            cancel_flag.set()
