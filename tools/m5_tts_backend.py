"""M5-TTS 50M ONNX CPU streaming backend for the DelayBench TTS demo.

M5-TTS (ASLP-lab) is a 50M-parameter multilingual/multi-dialect TTS LM with
zero-shot voice cloning and CPU streaming. This module adapts the pure ONNX
inference loop from the M5-TTS `infer_onnx.py` script (onnxruntime + numpy +
tokenizer + cached codec decoder) without importing the upstream repository or
its PyTorch / WeTextProcessing dependencies. Reference-based cloning only
(the ONNX checkpoint does not expose the preset-speaker weights).
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from math import gcd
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

DEFAULT_PROMPT_TEXT = "猪携带该疾病，然后通过蚊子传染给人类。"
CONTROL_TOKENS = (
    "<|caption_begin|>",
    "<|caption_end|>",
    "<|lang_begin|>",
    "<|lang_end|>",
    "<|accent_begin|>",
    "<|accent_end|>",
    "<|speaker_start|>",
    "<|speaker_end|>",
)
REQUIRED_FILES = (
    "manifest.json",
    "tokenizer.json",
    "text_embeddings.npy",
    "audio_embeddings.npy",
    "backbone.onnx",
    "depth_frame.onnx",
    "codec_encoder.onnx",
    "codec_decoder_cached.onnx",
    "codec_cached.json",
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


def _condition(value: str | None) -> str:
    if value is None:
        return ""
    value = value.strip()
    if any(token in value for token in CONTROL_TOKENS):
        raise DelayBenchError("reserved conditioning token in language")
    return "" if value.lower() in ("none", "null") else value


def _conditioned_text(text: str, lang: str) -> str:
    if any(token in text for token in CONTROL_TOKENS):
        raise DelayBenchError("reserved conditioning token in text")
    return (
        "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
        "<|speaker_start|>None<|speaker_end|>"
        f"<|lang_begin|>{_condition(lang)}<|lang_end|>{text}"
    )


def _read_reference(path: Path, sample_rate: int = 24000):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if not audio.size or not np.isfinite(audio).all():
        raise DelayBenchError(f"empty or invalid reference audio: {path}")
    if sr != sample_rate:
        divisor = gcd(int(sr), sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, sr // divisor).astype(
            np.float32
        )
    audio /= np.max(np.abs(audio)) + 1e-8
    threshold = 0.02 if len(audio) > 10 * sample_rate else 0.015
    speech = np.flatnonzero(np.abs(audio) > threshold)
    if len(speech):
        cuts = np.flatnonzero(np.diff(speech) > int(0.15 * sample_rate))
        starts = np.r_[speech[0], speech[cuts + 1]]
        final_end = (
            speech[-1] + 1
            if len(audio) - speech[-1] - 1 >= int(0.15 * sample_rate)
            else len(audio)
        )
        ends = np.r_[speech[cuts] + 1, final_end]
        audio = np.concatenate(
            [
                audio[max(0, a - 1200) : min(len(audio), b + 1200)]
                for a, b in zip(starts, ends)
            ]
        )
    return np.ascontiguousarray(audio, dtype=np.float32)


def find_m5_model_dir(root: str | Path) -> Path | None:
    root = Path(root).expanduser()
    if (root / "manifest.json").is_file() and (root / "backbone.onnx").is_file():
        return root
    return None


class _Cancelled(Exception):
    pass


class M5TTSBackend:
    id = "m5"
    label = "M5-TTS-50M（本地流式 CPU）"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 4,
        prompt_wav: str | Path | None = None,
        prompt_text: str | None = None,
        lang: str = "Chinese",
        seed: int = 1234,
        max_frames: int = 500,
        first_frames: int = 4,
        chunk_frames: int = 4,
        left_context: int = 8,
    ):
        if num_threads < 1:
            raise DelayBenchError("M5 TTS num_threads must be at least 1")
        if first_frames < 1 or chunk_frames < 1 or left_context < 0:
            raise DelayBenchError("invalid M5 streaming chunk parameters")
        self.model_dir = Path(model_dir).expanduser()
        missing = [name for name in REQUIRED_FILES if not (self.model_dir / name).is_file()]
        if missing:
            raise DelayBenchError(
                f"M5-TTS-50M ONNX model is missing files in {self.model_dir}: "
                + ", ".join(missing)
            )
        self.num_threads = int(num_threads)
        self.lang = (lang or "Chinese").strip() or "Chinese"
        self.seed = int(seed)
        self.max_frames = int(max_frames)
        self.first_frames = int(first_frames)
        self.chunk_frames = int(chunk_frames)
        self.left_context = int(left_context)
        self.prompt_wav = (
            Path(prompt_wav).expanduser()
            if prompt_wav
            else (self.model_dir / "reference.wav")
        )
        if not self.prompt_wav.is_file():
            raise DelayBenchError(
                f"M5-TTS reference audio not found: {self.prompt_wav}; "
                "pass --m5-prompt-wav PATH"
            )
        self.prompt_text = (prompt_text or DEFAULT_PROMPT_TEXT).strip()
        if not self.prompt_text:
            raise DelayBenchError("M5-TTS reference transcript is empty")
        self.voices = ["reference"]
        self.default_voice = "reference"
        self.num_speakers = 1

        self.sample_rate = 24000
        self.meta: dict[str, Any] = {}
        self.codec_meta: dict[str, Any] = {}
        self.sessions: dict[str, Any] = {}
        self.tokenizer: Any = None
        self.text_embeddings: Any = None
        self.audio_embeddings: Any = None
        self.offsets: Any = None
        self._prompt_codes: Any = None
        self._runtime = None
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
                import numpy as np
                import onnxruntime as ort
            except ImportError as exc:
                raise DelayBenchError(
                    "M5-TTS requires onnxruntime, numpy, soundfile, scipy and tokenizers; "
                    "pip install 'delaybench[moss]' -- or install those packages"
                ) from exc
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise DelayBenchError(
                    "M5-TTS requires the `tokenizers` package; pip install tokenizers"
                ) from exc

            meta = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
            expected = {
                "format_version": 1,
                "codebooks": 16,
                "audio_vocab": 2051,
                "sample_rate": 24000,
                "hop_length": 1920,
                "topk": 10,
                "temperature": 0.9,
                "min_frames": 6,
            }
            if any(meta.get(k) != v for k, v in expected.items()):
                raise DelayBenchError(
                    "unsupported M5-TTS ONNX bundle format or sampling configuration"
                )
            self.meta = meta
            self.sample_rate = int(meta["sample_rate"])

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.num_threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")

            sessions = {}
            for name, filename in (
                ("backbone", "backbone.onnx"),
                ("depth_frame", "depth_frame.onnx"),
                ("codec_encoder", "codec_encoder.onnx"),
                ("codec_decoder", "codec_decoder_cached.onnx"),
            ):
                sessions[name] = ort.InferenceSession(
                    str(self.model_dir / filename),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            self.sessions = sessions
            self.codec_meta = json.loads(
                (self.model_dir / "codec_cached.json").read_text(encoding="utf-8")
            )
            self.text_embeddings = np.load(
                self.model_dir / "text_embeddings.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            self.audio_embeddings = np.load(
                self.model_dir / "audio_embeddings.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            if (
                self.text_embeddings.dtype != np.float32
                or self.audio_embeddings.dtype != np.float32
                or self.text_embeddings.shape[1] != meta["hidden_size"]
                or self.audio_embeddings.shape
                != (16 * 2051, meta["hidden_size"])
            ):
                raise DelayBenchError("invalid M5-TTS embedding shape or precision")
            self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            vocab_size = (
                self.tokenizer.get_vocab_size()
                if hasattr(self.tokenizer, "get_vocab_size")
                else len(self.tokenizer.get_vocab())
            )
            if vocab_size != self.text_embeddings.shape[0]:
                raise DelayBenchError(
                    "M5-TTS tokenizer and text embedding vocabulary sizes differ"
                )
            self.offsets = np.arange(16) * 2051
            reference_audio = _read_reference(self.prompt_wav, self.sample_rate)
            self._prompt_codes = self._encode_reference(reference_audio)
            self.codec_offset = 0
            self.codec_past = np.zeros(
                (
                    self.codec_meta["layers"],
                    2,
                    1,
                    self.codec_meta["kv_heads"],
                    0,
                    self.codec_meta["head_dim"],
                ),
                np.float32,
            )
            self.codec_states = [
                np.zeros(spec["shape"], np.float32)
                for spec in self.codec_meta["states"]
            ]
            self._runtime = meta

    def _encode_reference(self, audio: Any):
        import numpy as np

        codes = self.sessions["codec_encoder"].run(None, {"audio": audio[None]})[0]
        codes = codes[
            0, :, : int(np.ceil(len(audio) / self.meta["hop_length"]))
        ].T.copy()
        if (
            codes.ndim != 2
            or codes.shape[1] != 16
            or not len(codes)
            or np.any(codes < 0)
            or np.any(codes > 2047)
        ):
            raise DelayBenchError("invalid M5-TTS reference codec output")
        return codes

    def _reset_codec(self) -> None:
        import numpy as np

        meta = self.codec_meta
        self.codec_offset = 0
        self.codec_past = np.zeros(
            (meta["layers"], 2, 1, meta["kv_heads"], 0, meta["head_dim"]),
            np.float32,
        )
        self.codec_states = [
            np.zeros(spec["shape"], np.float32) for spec in meta["states"]
        ]

    def _decode(self, codes: Any):
        import numpy as np

        codes = np.ascontiguousarray(codes.T[None], dtype=np.int64)
        feed = dict(
            zip(
                self.codec_meta["inputs"],
                [
                    codes,
                    np.array([self.codec_offset], np.int64),
                    self.codec_past,
                    *self.codec_states,
                ],
            )
        )
        pcm, self.codec_past, *self.codec_states = self.sessions[
            "codec_decoder"
        ].run(None, feed)
        self.codec_offset += codes.shape[-1]
        return pcm.reshape(-1)

    def _generate_pcm_sync(
        self, text: str, prompt_wav: Path, prompt_text: str, cancel_flag: threading.Event
    ):
        import numpy as np

        text = text.strip()
        if not text:
            raise DelayBenchError("empty text")
        sentence = _conditioned_text(prompt_text.strip() + text, self.lang)
        prompt = self._prompt_codes
        ids = np.array(self.tokenizer.encode(sentence).ids)
        prefix = self.audio_embeddings[prompt + 1 + self.offsets].sum(axis=1)
        hidden = np.concatenate((self.text_embeddings[ids], prefix), axis=0)[None]
        if hidden.shape[1] + self.max_frames > self.meta["max_sequence"]:
            raise DelayBenchError(
                "M5-TTS reference plus text and generation budget exceed context length"
            )
        past = np.empty(
            (
                self.meta["layers"],
                2,
                1,
                self.meta["kv_heads"],
                0,
                self.meta["head_dim"],
            ),
            np.float32,
        )
        positions = np.arange(hidden.shape[1], dtype=np.int64)[None]
        self._reset_codec()
        codec_start = max(0, len(prompt) - self.left_context)
        rng = np.random.default_rng(self.seed)
        generated: list[Any] = []
        generated_buffer = np.empty((self.max_frames, 16), np.int64)
        decoded = 0
        pending = np.empty(0, np.float32)

        def decode_new():
            nonlocal decoded
            new_start = len(prompt) + decoded
            cache_start = codec_start + self.codec_offset
            total_end = len(prompt) + len(generated)
            new_prompt = prompt[cache_start : min(total_end, len(prompt))]
            new_generated = generated_buffer[
                max(cache_start, len(prompt)) - len(prompt) : len(generated)
            ]
            new_codes = np.concatenate((new_prompt, new_generated), axis=0)
            pcm = np.concatenate(
                [self._decode(new_codes[i : i + 32]) for i in range(0, len(new_codes), 32)]
            )
            decoded = len(generated)
            window_start = cache_start
            return pcm[(new_start - window_start) * self.meta["hop_length"] :]

        for index in range(self.max_frames):
            if cancel_flag.is_set():
                raise _Cancelled()
            last, past = self.sessions["backbone"].run(
                None, dict(hidden=hidden, positions=positions, past=past)
            )
            noise = rng.exponential(size=(16, 1, self.meta["audio_vocab"])).astype(
                np.float32
            )
            noise = np.maximum(noise, np.finfo(np.float32).tiny)
            codes, hidden = self.sessions["depth_frame"].run(
                None,
                dict(
                    hidden=last,
                    noise=noise,
                    allow_eos=np.array([index > self.meta["min_frames"]]),
                ),
            )
            if np.all(codes == 0):
                break
            generated.append(np.clip(codes[0] - 1, 0, 2047))
            generated_buffer[index] = generated[-1]
            positions = positions[:, -1:] + 1
            if len(generated) - decoded >= (
                self.first_frames if decoded == 0 else self.chunk_frames
            ):
                pending = np.concatenate((pending, decode_new()))
                if len(pending) > 2400:
                    pcm, pending = pending[:-2400], pending[-2400:]
                    if not np.isfinite(pcm).all():
                        raise DelayBenchError("M5-TTS codec returned non-finite PCM")
                    if cancel_flag.is_set():
                        raise _Cancelled()
                    yield pcm
        if len(generated) > decoded:
            pending = np.concatenate((pending, decode_new()))
        if len(pending) > 2400:
            pcm = pending[:-2400]
            if not np.isfinite(pcm).all():
                raise DelayBenchError("M5-TTS codec returned non-finite PCM")
            if cancel_flag.is_set():
                raise _Cancelled()
            yield pcm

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
                "voice": self.default_voice,
                "provider": self.id,
                "connect_ms": 0.0,
                "transport": "onnx",
            },
        )

        def worker() -> None:
            with self._thread_lock:
                if cancel_flag.is_set():
                    return
                try:
                    for pcm in self._generate_pcm_sync(
                        text, self.prompt_wav, self.prompt_text, cancel_flag
                    ):
                        if cancel_flag.is_set():
                            return
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            (
                                "audio_arr",
                                (
                                    pcm.copy(),
                                    time.perf_counter(),
                                ),
                            ),
                        )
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
                    raise DelayBenchError(f"M5 TTS failed: {payload}")
        finally:
            cancel_flag.set()
