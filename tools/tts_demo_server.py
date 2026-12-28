"""Local live TTS demo: browser text input -> streamed PCM playback + latency stats.

One process serves a single-page UI at http://127.0.0.1:8766/ and accepts
WebSocket connections on the same port. The browser sends the text to
synthesize; the server streams PCM16 little-endian mono chunks as they arrive
from the provider and the page plays them as soon as the first chunk arrives.

Providers:
  - deepseek: DeepSeek streaming TTS WebSocket (needs DEEPSEEK_API_KEY in env)
  - local: offline CPU TTS via sherpa-onnx OfflineTts (VITS / Piper / Matcha /
    Kokoro / Kitten / Supertonic / Pocket TTS / ZipVoice), auto-discovered from
    models/ and ~/.cache/delaybench/models/ or set with --local-model-dir
  - tone: offline sine-tone placeholder for UI smoke tests (not speech)

The API key is read from the environment only and never sent to the browser.

Usage:
  export DEEPSEEK_API_KEY=...          # PowerShell: $env:DEEPSEEK_API_KEY="..."
  python tools/tts_demo_server.py
  python tools/tts_demo_server.py --port 8766 --voice stella
  python tools/tts_demo_server.py --local-model-dir path/to/vits-model
  python tools/tts_demo_server.py --local-model-dir matcha-model --local-vocoder vocos.onnx
"""

from __future__ import annotations

import argparse
import array
import asyncio
import json
import math
import os
import ssl
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx
from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.http11 import Response

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from delaybench.adapters.base import DelayBenchError  # noqa: E402
from delaybench.adapters.tts import _ws_url  # noqa: E402
from delaybench.audio import TTSStreamMeter, read_wav_mono_float32  # noqa: E402
from delaybench.config import load_config  # noqa: E402
from delaybench.probes import load_tts_probes  # noqa: E402

SAMPLE_RATE = 24000
DEFAULT_VOICE = "stella"
DEFAULT_VOICES = ["stella", "tide"]
MAX_TEXT_CHARS = 1000
PAGE = Path(__file__).resolve().parent / "tts_demo.html"
FAVICON = ROOT / "assets" / "favicon.svg"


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


class TTSBackend(Protocol):
    id: str
    label: str
    sample_rate: int

    def stream(
        self, text: str, voice: str, model: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]: ...


class ToneTTSBackend:
    """Offline sine-tone placeholder streamed as PCM16.

    It exercises the full browser streaming/playback/metrics path without a
    model or API key. It does not synthesize speech.
    """

    id = "tone"
    label = "测试音（离线占位，非语音）"
    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        *,
        first_delay_s: float = 0.06,
        chunk_s: float = 0.1,
        chunk_interval_s: float = 0.05,
        max_duration_s: float = 5.0,
        ms_per_char: float = 120.0,
    ):
        self.first_delay_s = max(0.0, first_delay_s)
        self.chunk_s = max(0.01, chunk_s)
        self.chunk_interval_s = max(0.0, chunk_interval_s)
        self.max_duration_s = max(0.1, max_duration_s)
        self.ms_per_char = max(1.0, ms_per_char)

    async def stream(
        self, text: str, voice: str, model: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]:
        text = text.strip()
        if not text:
            raise DelayBenchError("empty text")
        rate = self.sample_rate
        start = time.perf_counter()
        meter = TTSStreamMeter(start_time=start, rate=rate, silence_rms=200.0)
        yield (
            "start",
            {"sample_rate": rate, "voice": "tone", "provider": self.id, "connect_ms": 0.0},
        )
        if self.first_delay_s > 0:
            await asyncio.sleep(self.first_delay_s)

        duration_s = min(
            self.max_duration_s,
            max(0.35, len(text) * self.ms_per_char / 1000.0),
        )
        total_n = int(duration_s * rate)
        chunk_n = max(1, int(self.chunk_s * rate))
        notes = (330.0, 392.0, 440.0, 494.0, 523.0, 587.0)
        for chunk_index, off in enumerate(range(0, total_n, chunk_n)):
            n = min(chunk_n, total_n - off)
            freq = notes[(chunk_index + len(text)) % len(notes)]
            fade = min(n, max(1, int(0.005 * rate)))
            samples = array.array("h")
            for k in range(n):
                gain = 1.0
                if k < fade:
                    gain = k / fade
                elif k >= n - fade:
                    gain = (n - 1 - k) / fade
                t = (off + k) / rate
                value = math.sin(2.0 * math.pi * freq * t) * 0.22 * gain
                samples.append(int(max(-1.0, min(1.0, value)) * 32767))
            pcm = samples.tobytes()
            meter.note_audio(pcm, time.perf_counter())
            yield ("audio", pcm)
            if self.chunk_interval_s > 0:
                await asyncio.sleep(self.chunk_interval_s)
        meter.note_finish(time.perf_counter())
        yield (
            "done",
            _metrics_from_meter(meter.result(), connect_ms=0.0, sample_rate=rate),
        )


class _WSUnavailable(DelayBenchError):
    """WebSocket handshake/connection failed before any audio started."""


class DeepSeekTTSBackend:
    """Stream PCM from DeepSeek TTS (WebSocket, HTTP POST streaming fallback).

    ``transport="auto"`` tries the documented WebSocket endpoint first and
    falls back to ``POST /v1/tools/tts`` (chunked PCM response) if the
    WebSocket handshake/connect fails before audio starts. ``"websocket"`` or
    ``"http"`` forces one transport.
    """

    id = "deepseek"
    label = "DeepSeek TTS（云端流式）"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.deepseek.com",
        timeout_s: float = 60.0,
        silence_rms: float = 200.0,
        sample_rate: int = SAMPLE_RATE,
        transport: str = "auto",
    ):
        if not api_key:
            raise DelayBenchError("missing DEEPSEEK_API_KEY")
        if transport not in {"auto", "websocket", "http"}:
            raise DelayBenchError(f"unsupported DeepSeek transport: {transport}")
        self._key = api_key
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.silence_rms = silence_rms
        self.sample_rate = sample_rate
        self.transport = transport
        self._prefer_http = False

    async def stream(
        self, text: str, voice: str, model: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]:
        text = text.strip()
        if not text:
            raise DelayBenchError("empty text")
        voice = (voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
        if self.transport == "http" or (self.transport == "auto" and self._prefer_http):
            async for item in self._stream_http(text, voice):
                yield item
            return
        if self.transport == "websocket":
            async for item in self._stream_ws(text, voice):
                yield item
            return
        started = False
        try:
            async for item in self._stream_ws(text, voice):
                if item[0] == "start":
                    started = True
                yield item
        except _WSUnavailable as exc:
            if started:
                raise
            self._prefer_http = True
            async for item in self._stream_http(
                text, voice, note=f"{exc}，已自动改用 HTTP POST 流式接口"
            ):
                yield item

    async def _stream_ws(
        self, text: str, voice: str
    ) -> AsyncIterator[tuple[str, Any]]:
        url = _ws_url(self.base_url, voice)
        start = time.perf_counter()
        meter = TTSStreamMeter(
            start_time=start, rate=self.sample_rate, silence_rms=self.silence_rms
        )
        connected = False
        try:
            async with asyncio.timeout(self.timeout_s):
                async with ws_connect(
                    url,
                    additional_headers={"Authorization": f"Bearer {self._key}"},
                    open_timeout=self.timeout_s,
                    max_size=None,
                    ping_interval=25,
                    ping_timeout=25,
                ) as ws:
                    connected = True
                    connect_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    yield (
                        "start",
                        {
                            "sample_rate": self.sample_rate,
                            "voice": voice,
                            "provider": self.id,
                            "connect_ms": connect_ms,
                            "transport": "websocket",
                        },
                    )
                    await ws.send(json.dumps({"event": "text", "text": text}))
                    await ws.send(json.dumps({"event": "finish_text"}))

                    finish_event: dict[str, Any] | None = None
                    async for message in ws:
                        now = time.perf_counter()
                        if isinstance(message, bytes):
                            meter.note_audio(message, now)
                            yield ("audio", message)
                            continue
                        try:
                            event = json.loads(message)
                        except (TypeError, ValueError):
                            continue
                        if event.get("event") == "finish":
                            meter.note_finish(now)
                            finish_event = event
                            break
                    if finish_event is None:
                        raise DelayBenchError("TTS connection closed before finish")
                    if finish_event.get("code") != "success":
                        raise DelayBenchError(
                            f"TTS failed ({finish_event.get('code', 'unknown')}): "
                            f"{str(finish_event.get('message', ''))[:160]}"
                        )
                    yield (
                        "done",
                        _metrics_from_meter(
                            meter.result(),
                            connect_ms=connect_ms,
                            sample_rate=self.sample_rate,
                        ),
                    )
        except TimeoutError as exc:
            if not connected:
                raise _WSUnavailable(f"WebSocket 连接超时（{self.timeout_s:g}s）") from exc
            raise DelayBenchError(f"TTS timed out after {self.timeout_s:g}s") from exc
        except DelayBenchError:
            raise
        except InvalidStatus as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise _WSUnavailable(f"WebSocket 握手被拒（HTTP {status}）") from exc
        except (WebSocketException, OSError) as exc:
            if not connected:
                raise _WSUnavailable(
                    f"WebSocket 连接失败（{type(exc).__name__}）"
                ) from exc
            raise DelayBenchError(
                f"TTS connection failed: {type(exc).__name__}: {str(exc)[:160]}"
            ) from exc

    async def _stream_http(
        self, text: str, voice: str, note: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]:
        start = time.perf_counter()
        meter = TTSStreamMeter(
            start_time=start, rate=self.sample_rate, silence_rms=self.silence_rms
        )
        url = self.base_url.rstrip("/") + "/v1/tools/tts"
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json; charset=utf-8",
        }
        payload = {"text": text, "voice_id": voice, "format": "pcm"}
        ssl_context = ssl.create_default_context()
        try:
            async with asyncio.timeout(self.timeout_s):
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self.timeout_s), verify=ssl_context
                ) as client:
                    async with client.stream(
                        "POST", url, headers=headers, json=payload
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", "replace")
                            raise DelayBenchError(
                                f"TTS HTTP {resp.status_code}: "
                                f"{' '.join(body.split())[:200]}"
                            )
                        connect_ms = round((time.perf_counter() - start) * 1000.0, 2)
                        start_meta: dict[str, Any] = {
                            "sample_rate": self.sample_rate,
                            "voice": voice,
                            "provider": self.id,
                            "connect_ms": connect_ms,
                            "transport": "http",
                        }
                        if note:
                            start_meta["note"] = note
                        yield ("start", start_meta)
                        async for chunk in resp.aiter_bytes():
                            if not chunk:
                                continue
                            now = time.perf_counter()
                            meter.note_audio(chunk, now)
                            yield ("audio", chunk)
                        meter.note_finish(time.perf_counter())
                        yield (
                            "done",
                            _metrics_from_meter(
                                meter.result(),
                                connect_ms=connect_ms,
                                sample_rate=self.sample_rate,
                            ),
                        )
        except TimeoutError as exc:
            raise DelayBenchError(f"TTS timed out after {self.timeout_s:g}s") from exc
        except DelayBenchError:
            raise
        except httpx.TimeoutException as exc:
            raise DelayBenchError(f"TTS timed out after {self.timeout_s:g}s") from exc
        except httpx.HTTPError as exc:
            raise DelayBenchError(
                f"TTS HTTP request failed: {type(exc).__name__}: {str(exc)[:160]}"
            ) from exc


def _lookup_prompt_text(wav_path: Path) -> str | None:
    prompt = wav_path.parent / "prompt.txt"
    if not prompt.is_file():
        return None
    try:
        lines = prompt.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] == wav_path.name:
            return parts[1].strip()
    return None


@dataclass(frozen=True)
class LocalTTSModelFiles:
    model_type: str
    model: Path | None = None
    acoustic_model: Path | None = None
    vocoder: Path | None = None
    voices: Path | None = None
    tokens: Path | None = None
    lexicon: str = ""
    data_dir: str = ""
    dict_dir: str = ""
    rule_fsts: str = ""
    # Supertonic
    duration_predictor: Path | None = None
    text_encoder: Path | None = None
    vector_estimator: Path | None = None
    tts_json: Path | None = None
    unicode_indexer: Path | None = None
    voice_style: Path | None = None
    # Pocket TTS / ZipVoice
    encoder: Path | None = None
    decoder: Path | None = None
    lm_flow: Path | None = None
    lm_main: Path | None = None
    text_conditioner: Path | None = None
    vocab_json: Path | None = None
    token_scores_json: Path | None = None


_SUPPORTED_LOCAL_TYPES = {
    "auto", "vits", "piper", "matcha", "kokoro", "kitten",
    "supertonic", "pocket", "zipvoice",
}


def _is_vocoder_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("vocos", "hifigan", "vocoder"))


def _is_int8(path: Path) -> bool:
    return "int8" in path.name.lower()


def _pick_precision(matches: list[Path], precision: str = "auto") -> Path | None:
    int8 = [p for p in matches if _is_int8(p)]
    fp32 = [p for p in matches if not _is_int8(p)]
    if precision == "int8":
        return int8[0] if int8 else None
    if precision == "fp32":
        return fp32[0] if fp32 else None
    return int8[0] if int8 else (fp32[0] if fp32 else None)


def _pick_matching(root: Path, patterns: tuple[str, ...], *, label: str, required: bool = True) -> Path | None:
    for pattern in patterns:
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if matches:
            chosen = _pick_precision(matches, "auto") or matches[0]
            return chosen
    if required:
        raise DelayBenchError(
            f"missing {label} ({'/'.join(patterns)}) in local TTS model directory {root}"
        )
    return None


def _pick_any_file(root: Path, patterns: tuple[str, ...], *, label: str, required: bool = True) -> Path | None:
    for pattern in patterns:
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if matches:
            return matches[0]
    if required:
        raise DelayBenchError(
            f"missing {label} ({'/'.join(patterns)}) in local TTS model directory {root}"
        )
    return None


def _find_vocoder(
    root: Path,
    *,
    prefer_24k: bool = False,
) -> Path | None:
    patterns: list[str] = []
    if prefer_24k:
        patterns += ["vocos_24khz*.onnx", "*24khz*.onnx"]
    patterns += ["vocos*.onnx", "hifigan*.onnx", "vocoder*.onnx"]
    for pattern in patterns:
        for base in (root, root.parent):
            matches = sorted(p for p in base.glob(pattern) if p.is_file())
            if matches:
                return matches[0]
    return None


def _require_tokens(root: Path) -> Path:
    tokens = root / "tokens.txt"
    if not tokens.is_file():
        raise DelayBenchError(f"missing tokens.txt in local TTS model directory {root}")
    return tokens


def discover_local_tts_model(
    model_dir: str | Path,
    *,
    model_type: str = "auto",
    vocoder: str | Path | None = None,
    data_dir: str | Path | None = None,
    dict_dir: str | Path | None = None,
    rule_fsts: str | None = None,
) -> LocalTTSModelFiles:
    """Resolve the files of a sherpa-onnx offline TTS model directory.

    Supported layouts:
      - VITS / Piper: one ``*.onnx`` model (``model.onnx`` preferred),
        ``tokens.txt``, optional ``lexicon*.txt`` / espeak-ng-data / ``*.fst``.
      - Matcha: acoustic ``model-steps*.onnx`` + vocoder ONNX + lexicon/tokens.
      - Kokoro / Kitten: ``model*.onnx``, ``voices*.bin``, ``tokens.txt``,
        lexicon (Kokoro) or ``espeak-ng-data`` (Kitten).
      - Supertonic: ``duration_predictor`` / ``text_encoder`` /
        ``vector_estimator`` / ``vocoder`` ONNX + ``tts.json`` +
        ``unicode_indexer`` + ``voice*.bin``.
      - Pocket TTS: ``lm_flow`` / ``lm_main`` / ``encoder`` / ``decoder`` /
        ``text_conditioner`` ONNX + ``vocab.json`` + ``token_scores.json``.
      - ZipVoice: ``encoder`` / ``decoder`` ONNX + ``tokens.txt`` +
        ``lexicon*.txt`` + 24 kHz vocoder (``vocos_24khz.onnx``).
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise DelayBenchError(f"local TTS model directory not found: {root}")
    if model_type not in _SUPPORTED_LOCAL_TYPES:
        raise DelayBenchError(f"unsupported local TTS model_type: {model_type}")

    onnx_files = sorted(p for p in root.glob("*.onnx") if p.is_file())
    onnx_names = [p.name for p in onnx_files]
    file_names = {p.name for p in root.iterdir() if p.is_file()}
    lexicon_files = sorted(p for p in root.glob("lexicon*.txt") if p.is_file())
    lexicon = ",".join(str(p) for p in lexicon_files)

    if model_type == "auto":
        if "tts.json" in file_names and any(
            n.startswith(("duration_predictor", "vector_estimator", "text_encoder"))
            for n in onnx_names
        ):
            model_type = "supertonic"
        elif any(n.startswith("lm_flow") for n in onnx_names) and any(
            n.startswith("lm_main") for n in onnx_names
        ):
            model_type = "pocket"
        elif (
            any(n.startswith("encoder") for n in onnx_names)
            and any(n.startswith("decoder") for n in onnx_names)
            and (root / "tokens.txt").is_file()
        ):
            model_type = "zipvoice"
        elif any(
            n.startswith("model-steps")
            or "acoustic" in n.lower()
            or "matcha" in n.lower()
            for n in onnx_names
        ):
            model_type = "matcha"
        elif any(
            p.name.startswith("voices") and p.suffix == ".bin"
            for p in root.iterdir()
            if p.is_file()
        ):
            if "kitten" in root.name.lower() or (
                "kokoro" not in root.name.lower() and not lexicon_files
            ):
                model_type = "kitten"
            else:
                model_type = "kokoro"
        elif any(n.endswith(".onnx.json") for n in file_names) or "piper" in root.name.lower():
            model_type = "piper"
        else:
            model_type = "vits"

    data_dir_str = str(data_dir) if data_dir else ""
    if not data_dir_str and (root / "espeak-ng-data").is_dir():
        data_dir_str = str(root / "espeak-ng-data")
    dict_dir_str = str(dict_dir) if dict_dir else ""
    if not dict_dir_str and (root / "dict").is_dir():
        dict_dir_str = str(root / "dict")
    if rule_fsts is not None:
        rule_fsts_str = rule_fsts
    else:
        rule_fsts_str = ",".join(str(p) for p in sorted(root.glob("*.fst")) if p.is_file())

    if model_type in {"vits", "piper"}:
        tokens = _require_tokens(root)
        model = root / "model.onnx"
        if not model.is_file():
            candidates = [p for p in onnx_files if not _is_vocoder_name(p.name)]
            if not candidates:
                raise DelayBenchError(f"no VITS/Piper model *.onnx found in {root}")
            model = _pick_precision(candidates, "auto") or candidates[0]
        return LocalTTSModelFiles(
            model_type=model_type,
            model=model,
            tokens=tokens,
            lexicon=lexicon,
            data_dir=data_dir_str,
            dict_dir=dict_dir_str,
            rule_fsts=rule_fsts_str,
        )

    if model_type == "matcha":
        tokens = _require_tokens(root)
        acoustic: Path | None = None
        for pattern in ("model-steps*.onnx", "acoustic*.onnx", "*matcha*.onnx"):
            matches = sorted(p for p in root.glob(pattern) if p.is_file())
            if matches:
                acoustic = matches[0]
                break
        if acoustic is None:
            candidates = [p for p in onnx_files if not _is_vocoder_name(p.name)]
            if len(candidates) == 1:
                acoustic = candidates[0]
        if acoustic is None:
            raise DelayBenchError(f"no Matcha acoustic model *.onnx found in {root}")
        voc: Path | None = None
        if vocoder:
            voc = Path(vocoder)
            if not voc.is_file():
                raise DelayBenchError(f"local TTS vocoder not found: {voc}")
        else:
            voc = _find_vocoder(root)
        if voc is None:
            raise DelayBenchError(
                "Matcha models need a vocoder; pass --local-vocoder PATH to a vocoder ONNX file"
            )
        return LocalTTSModelFiles(
            model_type="matcha",
            acoustic_model=acoustic,
            vocoder=voc,
            tokens=tokens,
            lexicon=lexicon,
            data_dir=data_dir_str,
            dict_dir=dict_dir_str,
            rule_fsts=rule_fsts_str,
        )

    if model_type in {"kokoro", "kitten"}:
        tokens = _require_tokens(root)
        if model_type == "kokoro":
            model = root / "model.onnx"
            if not model.is_file():
                candidates = [
                    p
                    for p in onnx_files
                    if "kokoro" in p.name.lower() or p.name.lower().startswith("model")
                ]
                if not candidates:
                    candidates = [p for p in onnx_files if not _is_vocoder_name(p.name)]
                if not candidates:
                    raise DelayBenchError(f"no Kokoro model*.onnx found in {root}")
                model = _pick_precision(candidates, "auto") or candidates[0]
            voices = root / "voices.bin"
            if not voices.is_file():
                matches = sorted(p for p in root.glob("voices*.bin") if p.is_file())
                if not matches:
                    raise DelayBenchError(f"no voices*.bin found in Kokoro model directory {root}")
                voices = matches[0]
        else:
            model = root / "model.onnx"
            if not model.is_file():
                candidates = [p for p in onnx_files if not _is_vocoder_name(p.name)]
                if not candidates:
                    raise DelayBenchError(f"no Kitten model*.onnx found in {root}")
                model = _pick_precision(candidates, "auto") or candidates[0]
            voices = _pick_any_file(
                root, ("voices.bin", "voices*.bin"), label="Kitten voices*.bin"
            )
            assert voices is not None
        return LocalTTSModelFiles(
            model_type=model_type,
            model=model,
            voices=voices,
            tokens=tokens,
            lexicon=lexicon,
            data_dir=data_dir_str,
            dict_dir=dict_dir_str,
            rule_fsts=rule_fsts_str,
        )

    if model_type == "supertonic":
        return LocalTTSModelFiles(
            model_type="supertonic",
            duration_predictor=_pick_matching(
                root, ("duration_predictor*.onnx",), label="Supertonic duration_predictor"
            ),
            text_encoder=_pick_matching(
                root, ("text_encoder*.onnx",), label="Supertonic text_encoder"
            ),
            vector_estimator=_pick_matching(
                root, ("vector_estimator*.onnx",), label="Supertonic vector_estimator"
            ),
            vocoder=_pick_matching(root, ("vocoder*.onnx",), label="Supertonic vocoder"),
            tts_json=_pick_any_file(root, ("tts.json",), label="Supertonic tts.json"),
            unicode_indexer=_pick_any_file(
                root, ("unicode_indexer*",), label="Supertonic unicode_indexer"
            ),
            voice_style=_pick_any_file(
                root, ("voice*.bin", "voice_style*"), label="Supertonic voice style"
            ),
            rule_fsts=rule_fsts_str,
        )

    if model_type == "pocket":
        return LocalTTSModelFiles(
            model_type="pocket",
            lm_flow=_pick_matching(root, ("lm_flow*.onnx",), label="Pocket lm_flow"),
            lm_main=_pick_matching(root, ("lm_main*.onnx",), label="Pocket lm_main"),
            encoder=_pick_matching(root, ("encoder*.onnx",), label="Pocket encoder"),
            decoder=_pick_matching(root, ("decoder*.onnx",), label="Pocket decoder"),
            text_conditioner=_pick_matching(
                root, ("text_conditioner*.onnx",), label="Pocket text_conditioner"
            ),
            vocab_json=_pick_any_file(root, ("vocab.json",), label="Pocket vocab.json"),
            token_scores_json=_pick_any_file(
                root, ("token_scores.json",), label="Pocket token_scores.json"
            ),
            rule_fsts=rule_fsts_str,
        )

    # zipvoice
    tokens = _require_tokens(root)
    if not lexicon:
        raise DelayBenchError(f"ZipVoice requires lexicon*.txt in model directory {root}")
    encoder = _pick_matching(root, ("encoder*.onnx",), label="ZipVoice encoder")
    decoder = _pick_matching(root, ("decoder*.onnx",), label="ZipVoice decoder")
    voc: Path | None = None
    if vocoder:
        voc = Path(vocoder)
        if not voc.is_file():
            raise DelayBenchError(f"local TTS vocoder not found: {voc}")
    else:
        voc = _find_vocoder(root, prefer_24k=True)
    if voc is None:
        raise DelayBenchError(
            "ZipVoice models need a 24 kHz vocoder (vocos_24khz.onnx); "
            "pass --local-vocoder PATH"
        )
    return LocalTTSModelFiles(
        model_type="zipvoice",
        encoder=encoder,
        decoder=decoder,
        vocoder=voc,
        tokens=tokens,
        lexicon=lexicon,
        data_dir=data_dir_str,
        dict_dir=dict_dir_str,
        rule_fsts=rule_fsts_str,
    )


def build_offline_tts(files: LocalTTSModelFiles, num_threads: int):
    import sherpa_onnx

    common = dict(num_threads=int(num_threads), provider="cpu", debug=False)
    model_cfg = sherpa_onnx.OfflineTtsModelConfig(**common)
    if files.model_type in {"vits", "piper"}:
        assert files.model is not None and files.tokens is not None
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(files.model),
                lexicon=files.lexicon,
                tokens=str(files.tokens),
                data_dir=files.data_dir,
                dict_dir=files.dict_dir,
            ),
            **common,
        )
    elif files.model_type == "matcha":
        assert files.acoustic_model is not None and files.vocoder is not None and files.tokens is not None
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                acoustic_model=str(files.acoustic_model),
                vocoder=str(files.vocoder),
                lexicon=files.lexicon,
                tokens=str(files.tokens),
                data_dir=files.data_dir,
                dict_dir=files.dict_dir,
            ),
            **common,
        )
    elif files.model_type == "kokoro":
        assert files.model is not None and files.voices is not None and files.tokens is not None
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(files.model),
                voices=str(files.voices),
                tokens=str(files.tokens),
                lexicon=files.lexicon,
                data_dir=files.data_dir,
                dict_dir=files.dict_dir,
            ),
            **common,
        )
    elif files.model_type == "kitten":
        assert files.model is not None and files.voices is not None and files.tokens is not None
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            kitten=sherpa_onnx.OfflineTtsKittenModelConfig(
                model=str(files.model),
                voices=str(files.voices),
                tokens=str(files.tokens),
                lexicon=files.lexicon,
                data_dir=files.data_dir,
            ),
            **common,
        )
    elif files.model_type == "supertonic":
        assert (
            files.duration_predictor is not None
            and files.text_encoder is not None
            and files.vector_estimator is not None
            and files.vocoder is not None
            and files.tts_json is not None
            and files.unicode_indexer is not None
            and files.voice_style is not None
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
                duration_predictor=str(files.duration_predictor),
                text_encoder=str(files.text_encoder),
                vector_estimator=str(files.vector_estimator),
                vocoder=str(files.vocoder),
                tts_json=str(files.tts_json),
                unicode_indexer=str(files.unicode_indexer),
                voice_style=str(files.voice_style),
            ),
            **common,
        )
    elif files.model_type == "pocket":
        assert (
            files.lm_flow is not None
            and files.lm_main is not None
            and files.encoder is not None
            and files.decoder is not None
            and files.text_conditioner is not None
            and files.vocab_json is not None
            and files.token_scores_json is not None
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            pocket=sherpa_onnx.OfflineTtsPocketModelConfig(
                lm_flow=str(files.lm_flow),
                lm_main=str(files.lm_main),
                encoder=str(files.encoder),
                decoder=str(files.decoder),
                text_conditioner=str(files.text_conditioner),
                vocab_json=str(files.vocab_json),
                token_scores_json=str(files.token_scores_json),
            ),
            **common,
        )
    elif files.model_type == "zipvoice":
        assert (
            files.encoder is not None
            and files.decoder is not None
            and files.vocoder is not None
            and files.tokens is not None
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                tokens=str(files.tokens),
                encoder=str(files.encoder),
                decoder=str(files.decoder),
                vocoder=str(files.vocoder),
                data_dir=files.data_dir,
                lexicon=files.lexicon,
            ),
            **common,
        )
    else:
        raise DelayBenchError(f"unsupported local TTS model_type: {files.model_type}")

    config = sherpa_onnx.OfflineTtsConfig(
        model=model_cfg,
        rule_fsts=files.rule_fsts,
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(config)


class LocalSherpaTTSBackend:
    """Offline CPU TTS via sherpa-onnx ``OfflineTts``.

    Supports VITS, Piper, Matcha, Kokoro, Kitten, Supertonic, Pocket TTS and
    ZipVoice. ``OfflineTts.generate`` runs in a worker thread and forwards
    generated float32 chunks through its callback; the async stream converts
    them to PCM16 and yields them as they arrive. Generation is serialized per
    model because a single ``OfflineTts`` instance is not safe for concurrent
    calls.
    """

    id = "local"
    label = "本地 CPU TTS（sherpa-onnx）"

    _DEFAULT_STEPS = {"supertonic": 8, "pocket": 5, "zipvoice": 4}
    _NEEDS_GENERATION_CONFIG = {"supertonic", "pocket", "zipvoice"}

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        model_type: str = "auto",
        vocoder: str | Path | None = None,
        num_threads: int = 4,
        speed: float = 1.0,
        data_dir: str | Path | None = None,
        dict_dir: str | Path | None = None,
        rule_fsts: str | None = None,
        voice: str | None = None,
        lang: str | None = None,
        num_steps: int | None = None,
        reference_audio: str | Path | None = None,
        reference_text: str | None = None,
        tts: Any | None = None,
    ):
        if num_threads < 1:
            raise DelayBenchError("local TTS num_threads must be at least 1")
        if speed <= 0:
            raise DelayBenchError("local TTS speed must be positive")
        self.num_threads = num_threads
        self.speed = float(speed)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.lang = (lang or "en").strip() or "en"
        self.num_steps = int(num_steps) if num_steps is not None else None
        self.reference_audio_path = Path(reference_audio) if reference_audio else None
        self.reference_text = reference_text
        self._reference_samples: list[float] | None = None
        self._reference_rate = 0
        self.model_files: LocalTTSModelFiles | None = None
        if tts is not None:
            self.model_type = model_type if model_type != "auto" else "vits"
            self._tts = tts
        else:
            if model_dir is None:
                raise DelayBenchError("model_dir is required for local TTS")
            files = discover_local_tts_model(
                model_dir,
                model_type=model_type,
                vocoder=vocoder,
                data_dir=data_dir,
                dict_dir=dict_dir,
                rule_fsts=rule_fsts,
            )
            self.model_files = files
            self.model_type = files.model_type
            try:
                import numpy  # noqa: F401
                import sherpa_onnx  # noqa: F401
            except ImportError as exc:
                raise DelayBenchError(
                    "local TTS requires sherpa-onnx and numpy; "
                    "pip install 'delaybench[sherpa]'"
                ) from exc
            self._tts = build_offline_tts(files, num_threads)
        self.sample_rate = int(getattr(self._tts, "sample_rate", 0) or 22050)
        self.num_speakers = max(1, int(getattr(self._tts, "num_speakers", 1) or 1))
        if self.num_steps is None:
            self.num_steps = self._DEFAULT_STEPS.get(self.model_type)
        if self.model_type in {"pocket", "zipvoice"}:
            self._resolve_reference()
        if self.model_type == "kokoro" and self.num_speakers <= 128:
            voice_count = self.num_speakers
        elif self.num_speakers <= 64:
            voice_count = self.num_speakers
        else:
            voice_count = 20
        self.voices = [f"speaker {i}" for i in range(voice_count)]
        if voice is not None and str(voice).strip():
            sid = self._parse_speaker(str(voice), strict=True)
            assert sid is not None
        elif self.model_type == "kokoro" and self.num_speakers == 54:
            # kokoro-multi-lang-v1_0: speaker 0 is an English voice; 47 is
            # zf_xiaoxiao (Chinese female), a better default for this demo.
            sid = 47
        elif self.model_type == "kokoro" and self.num_speakers == 103:
            # kokoro-multi-lang-v1_1: 0-2 are English, 3-57 Chinese female,
            # 58-102 Chinese male; speaker 3 is zf_001.
            sid = 3
        else:
            sid = 0
        self.default_voice = f"speaker {sid}"
        if self.default_voice not in self.voices:
            self.voices.append(self.default_voice)
        self._thread_lock = threading.Lock()
        self._pending: set[asyncio.Task] = set()

    def _resolve_reference(self) -> None:
        ref_path = self.reference_audio_path
        if ref_path is None and self.model_dir is not None:
            test_wavs = self.model_dir / "test_wavs"
            if test_wavs.is_dir():
                wavs = sorted(p for p in test_wavs.glob("*.wav") if p.is_file())
                if wavs:
                    ref_path = wavs[0]
        if ref_path is not None:
            if not ref_path.is_file():
                raise DelayBenchError(f"reference audio not found: {ref_path}")
            try:
                rate, samples = read_wav_mono_float32(ref_path.read_bytes())
            except ValueError as exc:
                raise DelayBenchError(
                    f"cannot read reference audio {ref_path}: {exc}"
                ) from exc
            self._reference_samples = samples
            self._reference_rate = rate
            if self.reference_text is None and self.model_type == "zipvoice":
                self.reference_text = _lookup_prompt_text(ref_path)
        if self.model_type == "zipvoice":
            if self._reference_samples is None:
                raise DelayBenchError(
                    "ZipVoice needs reference audio; pass --local-reference-audio "
                    "or provide test_wavs/*.wav in the model directory"
                )
            if not (self.reference_text or "").strip():
                raise DelayBenchError(
                    "ZipVoice needs reference text; pass --local-reference-text "
                    "or provide test_wavs/prompt.txt"
                )
        elif self.model_type == "pocket" and self._reference_samples is None:
            raise DelayBenchError(
                "Pocket TTS needs reference audio; pass --local-reference-audio "
                "or provide test_wavs/*.wav in the model directory"
            )

    def _generate(self, text: str, sid: int, callback: Any) -> None:
        if self.model_type not in self._NEEDS_GENERATION_CONFIG:
            self._tts.generate(text, sid=sid, speed=self.speed, callback=callback)
            return
        import numpy as np
        import sherpa_onnx

        cfg = sherpa_onnx.GenerationConfig()
        cfg.sid = sid
        cfg.speed = self.speed
        if self.num_steps:
            cfg.num_steps = int(self.num_steps)
        extra: dict[str, Any] = {}
        if self.model_type == "supertonic":
            extra["lang"] = self.lang
        elif self.model_type == "pocket":
            cfg.reference_audio = list(self._reference_samples or [])
            cfg.reference_sample_rate = int(self._reference_rate)
        elif self.model_type == "zipvoice":
            cfg.reference_audio = list(self._reference_samples or [])
            cfg.reference_sample_rate = int(self._reference_rate)
            cfg.reference_text = self.reference_text or ""
            extra["min_char_in_sentence"] = "30"
        if extra:
            cfg.extra = extra
        self._tts.generate(text, cfg, callback=callback)

    def _parse_speaker(self, voice: str | None, *, strict: bool = False) -> int | None:
        text = (voice or "").strip().lower()
        if text.startswith("speaker"):
            text = text[len("speaker"):].strip()
        try:
            sid = int(text)
        except ValueError:
            if strict:
                raise DelayBenchError(
                    f"invalid local voice {voice!r}; use 'speaker N' "
                    f"(0 <= N < {self.num_speakers})"
                )
            return None
        if not 0 <= sid < self.num_speakers:
            if strict:
                raise DelayBenchError(
                    f"local voice {voice!r} out of range; "
                    f"valid speaker IDs are 0..{self.num_speakers - 1}"
                )
            return max(0, min(sid, self.num_speakers - 1))
        return sid

    def _to_pcm16(self, samples: Any) -> bytes:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32)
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
        try:
            import numpy as np
        except ImportError as exc:
            raise DelayBenchError(
                "local TTS requires numpy; pip install 'delaybench[sherpa]'"
            ) from exc
        rate = self.sample_rate
        sid = self._parse_speaker(voice)
        if sid is None:
            sid = self._parse_speaker(self.default_voice) or 0
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        start = time.perf_counter()
        meter = TTSStreamMeter(start_time=start, rate=rate, silence_rms=200.0)
        yield (
            "start",
            {
                "sample_rate": rate,
                "voice": f"speaker {sid}",
                "provider": self.id,
                "connect_ms": 0.0,
            },
        )

        def callback(samples: Any, progress: float) -> int:
            if cancel.is_set():
                return 0
            try:
                arr = np.array(samples, dtype=np.float32, copy=True)
                ts = time.perf_counter()
            except Exception:  # noqa: BLE001
                return 0
            try:
                loop.call_soon_threadsafe(queue.put_nowait, ("audio", (arr, ts)))
            except RuntimeError:
                return 0
            return 1

        def worker() -> None:
            with self._thread_lock:
                if cancel.is_set():
                    return
                try:
                    self._generate(text, sid, callback)
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except Exception as exc:  # noqa: BLE001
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
                if kind == "audio":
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
                    raise DelayBenchError(f"local TTS failed: {payload}")
        finally:
            cancel.set()


@dataclass(frozen=True)
class LocalModelSpec:
    id: str
    name: str
    model_dir: Path
    model_type: str = "auto"
    vocoder: Path | None = None
    data_dir: Path | None = None
    dict_dir: Path | None = None
    rule_fsts: str | None = None
    voice: str | None = None
    num_threads: int = 4
    speed: float = 1.0
    lang: str | None = None
    num_steps: int | None = None
    reference_audio: Path | None = None
    reference_text: str | None = None


_TYPE_LABELS = {
    "vits": "VITS",
    "piper": "Piper",
    "matcha": "Matcha",
    "kokoro": "Kokoro",
    "kitten": "Kitten",
    "supertonic": "Supertonic",
    "pocket": "Pocket TTS",
    "zipvoice": "ZipVoice",
}
_TYPE_PRIORITY = {
    "matcha": 0,
    "piper": 1,
    "vits": 2,
    "kokoro": 3,
    "kitten": 4,
    "supertonic": 5,
    "pocket": 6,
    "zipvoice": 7,
}


def make_local_model_spec(
    model_dir: str | Path,
    *,
    model_type: str = "auto",
    vocoder: str | Path | None = None,
    data_dir: str | Path | None = None,
    dict_dir: str | Path | None = None,
    rule_fsts: str | None = None,
    voice: str | None = None,
    num_threads: int = 4,
    speed: float = 1.0,
    lang: str | None = None,
    num_steps: int | None = None,
    reference_audio: str | Path | None = None,
    reference_text: str | None = None,
) -> LocalModelSpec:
    root = Path(model_dir)
    files = discover_local_tts_model(
        root,
        model_type=model_type,
        vocoder=vocoder,
        data_dir=data_dir,
        dict_dir=dict_dir,
        rule_fsts=rule_fsts,
    )
    base = root.resolve().name or "local-model"
    label = _TYPE_LABELS.get(files.model_type, files.model_type)
    return LocalModelSpec(
        id=base,
        name=f"{label} · {base}",
        model_dir=root,
        model_type=files.model_type,
        vocoder=Path(vocoder) if vocoder else None,
        data_dir=Path(data_dir) if data_dir else None,
        dict_dir=Path(dict_dir) if dict_dir else None,
        rule_fsts=rule_fsts,
        voice=voice,
        num_threads=num_threads,
        speed=speed,
        lang=lang,
        num_steps=num_steps,
        reference_audio=Path(reference_audio) if reference_audio else None,
        reference_text=reference_text,
    )


def _looks_like_tts_dir(
    filenames: list[str] | set[str], dirnames: list[str] | set[str] | None = None
) -> bool:
    names = set(filenames)
    dirs = set(dirnames or ())
    if not any(n.endswith(".onnx") for n in names):
        return False
    if "tts.json" in names and any(
        n.startswith(("duration_predictor", "vector_estimator", "text_encoder"))
        for n in names
    ):
        return True
    if any(n.startswith("lm_flow") for n in names) and any(
        n.startswith("lm_main") for n in names
    ):
        return True
    if "tokens.txt" not in names:
        return False
    if any(n.startswith("lexicon") and n.endswith(".txt") for n in names) or any(
        n.startswith("voices") and n.endswith(".bin") for n in names
    ):
        return True
    if "espeak-ng-data" in dirs or any(n.endswith(".onnx.json") for n in names):
        return True
    return False


def discover_local_models(
    roots: list[str | Path],
    *,
    num_threads: int = 4,
    speed: float = 1.0,
) -> list[LocalModelSpec]:
    """Find local TTS model directories under ``roots`` (up to 3 levels deep).

    Directories are matched by the layouts supported by
    ``discover_local_tts_model`` (VITS, Piper, Matcha, Kokoro, Kitten,
    Supertonic, Pocket TTS, ZipVoice); ASR model directories are ignored.
    Matcha/ZipVoice models find their vocoder in the model directory or its
    parent. Discovered specs are sorted by type priority (Matcha, Piper, VITS,
    Kokoro, ...) and name.
    """
    found: dict[Path, LocalModelSpec] = {}
    for root in roots:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            continue
        for cur, dirs, files in os.walk(root_path):
            cur_path = Path(cur)
            rel_parts = cur_path.relative_to(root_path).parts
            if len(rel_parts) > 3:
                dirs[:] = []
                continue
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d not in {"__pycache__", "node_modules", ".git"}
            )
            if cur_path != root_path and _looks_like_tts_dir(files, dirs):
                try:
                    spec = make_local_model_spec(
                        cur_path, num_threads=num_threads, speed=speed
                    )
                except DelayBenchError:
                    continue
                resolved = cur_path.resolve()
                if resolved not in found:
                    found[resolved] = spec
                dirs[:] = []

    specs = sorted(
        found.values(),
        key=lambda s: (_TYPE_PRIORITY.get(s.model_type, 9), s.name.lower()),
    )
    used: set[str] = set()
    unique: list[LocalModelSpec] = []
    for spec in specs:
        base = spec.id
        mid = base
        counter = 2
        while mid in used:
            mid = f"{base}-{counter}"
            counter += 1
        used.add(mid)
        if mid != spec.id:
            spec = replace(spec, id=mid)
        unique.append(spec)
    return unique


class LocalTTSPool:
    """Lazily loads and caches local TTS models by model id."""

    id = "local"
    label = LocalSherpaTTSBackend.label

    def __init__(
        self,
        specs: list[LocalModelSpec],
        *,
        backend_factory: Any | None = None,
    ):
        if not specs:
            raise DelayBenchError("no local TTS models configured")
        self._specs: dict[str, LocalModelSpec] = {}
        self._order: list[str] = []
        for spec in specs:
            files = discover_local_tts_model(
                spec.model_dir,
                model_type=spec.model_type or "auto",
                vocoder=spec.vocoder,
                data_dir=spec.data_dir,
                dict_dir=spec.dict_dir,
                rule_fsts=spec.rule_fsts,
            )
            resolved = spec
            if files.model_type != spec.model_type:
                resolved = replace(spec, model_type=files.model_type)
            mid = resolved.id
            if mid in self._specs:
                continue
            self._specs[mid] = resolved
            self._order.append(mid)
        if not self._order:
            raise DelayBenchError("no valid local TTS models configured")
        self.default_model_id = self._order[0]
        self._backends: dict[str, LocalSherpaTTSBackend] = {}
        self._lock = asyncio.Lock()
        self._factory = backend_factory

    def model_list(self) -> list[dict[str, str]]:
        return [
            {
                "id": mid,
                "name": self._specs[mid].name,
                "type": self._specs[mid].model_type,
            }
            for mid in self._order
        ]

    def has_model(self, model_id: str | None) -> bool:
        return model_id is None or model_id in self._specs

    def _make_backend(self, spec: LocalModelSpec) -> LocalSherpaTTSBackend:
        return LocalSherpaTTSBackend(
            spec.model_dir,
            model_type=spec.model_type,
            vocoder=spec.vocoder,
            num_threads=spec.num_threads,
            speed=spec.speed,
            data_dir=spec.data_dir,
            dict_dir=spec.dict_dir,
            rule_fsts=spec.rule_fsts,
            voice=spec.voice,
            lang=spec.lang,
            num_steps=spec.num_steps,
            reference_audio=spec.reference_audio,
            reference_text=spec.reference_text,
        )

    async def get_backend(self, model_id: str | None = None) -> LocalSherpaTTSBackend:
        mid = model_id or self.default_model_id
        if mid not in self._specs:
            raise DelayBenchError(
                f"unknown local TTS model {mid!r}; available: {', '.join(self._order)}"
            )
        backend = self._backends.get(mid)
        if backend is not None:
            return backend
        async with self._lock:
            backend = self._backends.get(mid)
            if backend is None:
                spec = self._specs[mid]
                if self._factory is not None:
                    backend = await asyncio.to_thread(self._factory, spec)
                else:
                    backend = await asyncio.to_thread(self._make_backend, spec)
                self._backends[mid] = backend
        return backend

    async def describe(self, model_id: str | None = None) -> dict[str, Any]:
        mid = model_id or self.default_model_id
        backend = await self.get_backend(mid)
        spec = self._specs[mid]
        return {
            "provider": self.id,
            "model": mid,
            "name": spec.name,
            "model_type": backend.model_type,
            "sample_rate": backend.sample_rate,
            "num_speakers": backend.num_speakers,
            "voices": list(backend.voices),
            "default_voice": backend.default_voice,
            "loaded": True,
        }

    async def warmup(self, model_id: str | None = None) -> dict[str, Any]:
        return await self.describe(model_id)

    async def stream(
        self, text: str, voice: str, model: str | None = None
    ) -> AsyncIterator[tuple[str, Any]]:
        backend = await self.get_backend(model)
        async for item in backend.stream(text, voice):
            yield item


@dataclass(frozen=True)
class ProviderInfo:
    id: str
    label: str
    available: bool = True
    reason: str = ""
    voices: list[str] = field(default_factory=list)
    default_voice: str | None = None
    models: list[dict[str, str]] = field(default_factory=list)
    default_model: str | None = None


def load_samples() -> list[dict[str, str]]:
    try:
        probes = load_tts_probes(ROOT / "probes" / "tts.toml")
        samples = [
            {
                "id": p.id,
                "text": p.text,
                "category": p.category,
                "language": p.language,
            }
            for p in probes
        ]
    except Exception:  # noqa: BLE001
        samples = [
            {
                "id": "demo",
                "text": "你好，欢迎使用 DelayBench 的实时语音合成演示。",
                "category": "demo",
                "language": "zh",
            }
        ]
    samples.extend(
        [
            {
                "id": "demo_en_01",
                "text": "Hello, this is a real-time speech synthesis demo.",
                "category": "en",
                "language": "en",
            },
            {
                "id": "demo_en_02",
                "text": "The quick brown fox jumps over the lazy dog.",
                "category": "en",
                "language": "en",
            },
        ]
    )
    return samples


class TTSDemoApp:
    def __init__(
        self,
        backends: dict[str, TTSBackend],
        providers: list[ProviderInfo],
        config: dict[str, Any],
    ):
        self.backends = backends
        self.providers = providers
        self.config = config
        self._provider_by_id = {p.id: p for p in providers}

    async def ws_handler(self, ws) -> None:
        await ws.send(json.dumps(self.config, ensure_ascii=False))
        task: asyncio.Task | None = None
        active_req_id: str | None = None

        async def cancel_task() -> None:
            nonlocal task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            task = None

        try:
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    cmd = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                kind = cmd.get("type")
                req_id = str(cmd.get("req_id") or "")
                if kind == "speak":
                    await cancel_task()
                    provider_id = str(
                        cmd.get("provider") or self.config.get("default_provider") or ""
                    )
                    status = self._provider_by_id.get(provider_id)
                    backend = self.backends.get(provider_id)
                    if status is None or not status.available or backend is None:
                        reason = status.reason if status is not None else "unknown provider"
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "req_id": req_id,
                                    "message": f"provider unavailable: {provider_id} ({reason})",
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    text = str(cmd.get("text") or "").strip()
                    if not text:
                        await ws.send(
                            json.dumps(
                                {"type": "error", "req_id": req_id, "message": "text is empty"},
                                ensure_ascii=False,
                            )
                        )
                        continue
                    if len(text) > MAX_TEXT_CHARS:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "req_id": req_id,
                                    "message": f"text too long (max {MAX_TEXT_CHARS} chars)",
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    voice = (
                        str(cmd.get("voice") or self.config.get("default_voice") or DEFAULT_VOICE)
                        .strip()
                        or DEFAULT_VOICE
                    )
                    if len(voice) > 64:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "req_id": req_id,
                                    "message": "voice name is too long",
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    model = str(cmd.get("model") or "").strip() or None
                    if (
                        provider_id == "local"
                        and isinstance(backend, LocalTTSPool)
                        and not backend.has_model(model)
                    ):
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "req_id": req_id,
                                    "message": f"unknown local model: {model}",
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    active_req_id = req_id
                    task = asyncio.create_task(
                        self._run_stream(ws, backend, text, voice, req_id, model)
                    )
                elif kind == "load_model":
                    provider_id = str(cmd.get("provider") or "local")
                    status = self._provider_by_id.get(provider_id)
                    backend = self.backends.get(provider_id)
                    model_id = str(cmd.get("model") or "")
                    if status is None or not status.available or backend is None:
                        reason = status.reason if status is not None else "unknown provider"
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "model": model_id,
                                    "message": f"provider unavailable: {provider_id} ({reason})",
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    await ws.send(
                        json.dumps(
                            {
                                "type": "model_loading",
                                "provider": provider_id,
                                "model": model_id,
                            },
                            ensure_ascii=False,
                        )
                    )
                    try:
                        info = await self._describe_local(backend, model_id)
                    except Exception as exc:  # noqa: BLE001
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "model": model_id,
                                    "message": str(exc)[:300],
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue
                    await ws.send(
                        json.dumps({"type": "model_info", **info}, ensure_ascii=False)
                    )
                elif kind == "stop":
                    await cancel_task()
                    stopped_req = active_req_id
                    active_req_id = None
                    await ws.send(
                        json.dumps(
                            {"type": "stopped", "req_id": stopped_req}, ensure_ascii=False
                        )
                    )
        except ConnectionClosed:
            pass
        finally:
            await cancel_task()

    async def _describe_local(self, backend: Any, model_id: str) -> dict[str, Any]:
        if isinstance(backend, LocalTTSPool):
            return await backend.describe(model_id or None)
        model_name = model_id or "local"
        model_type = str(getattr(backend, "model_type", "local"))
        label = _TYPE_LABELS.get(model_type, model_type)
        voices = list(getattr(backend, "voices", []) or [])
        default_voice = getattr(backend, "default_voice", None) or (
            voices[0] if voices else "speaker 0"
        )
        return {
            "provider": "local",
            "model": model_name,
            "name": f"{label} · local",
            "model_type": model_type,
            "sample_rate": int(getattr(backend, "sample_rate", 22050)),
            "num_speakers": int(getattr(backend, "num_speakers", max(1, len(voices)))),
            "voices": voices,
            "default_voice": default_voice,
            "loaded": True,
        }

    async def _run_stream(
        self,
        ws,
        backend: TTSBackend,
        text: str,
        voice: str,
        req_id: str,
        model: str | None = None,
    ) -> None:
        pending_audio = b""
        try:
            async for kind, payload in backend.stream(text, voice, model):
                if kind == "start":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "start",
                                "req_id": req_id,
                                "provider": backend.id,
                                "text": text,
                                "model": model,
                                **payload,
                            },
                            ensure_ascii=False,
                        )
                    )
                elif kind == "audio":
                    # PCM16 is 2 bytes/sample. HTTP chunked responses and
                    # arbitrary transports may split a sample across chunks;
                    # keep frames even-sized and carry the stray byte forward
                    # so the browser never decodes misaligned samples.
                    data = pending_audio + payload
                    if len(data) % 2:
                        pending_audio = data[-1:]
                        data = data[:-1]
                    else:
                        pending_audio = b""
                    if data:
                        await ws.send(data)
                elif kind == "done":
                    if pending_audio:
                        await ws.send(pending_audio + b"\x00")
                        pending_audio = b""
                    await ws.send(
                        json.dumps(
                            {
                                "type": "done",
                                "req_id": req_id,
                                "provider": backend.id,
                                "voice": voice,
                                "model": model,
                                "metrics": payload,
                            },
                            ensure_ascii=False,
                        )
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            try:
                await ws.send(
                    json.dumps(
                        {
                            "type": "error",
                            "req_id": req_id,
                            "message": str(exc)[:300],
                        },
                        ensure_ascii=False,
                    )
                )
            except Exception:  # noqa: BLE001
                pass


def create_app(
    *,
    api_key: str = "",
    base_url: str = "https://api.deepseek.com",
    timeout_s: float = 60.0,
    silence_rms: float = 200.0,
    provider: str = "auto",
    voice: str = DEFAULT_VOICE,
    voices: list[str] | None = None,
    samples: list[dict[str, str]] | None = None,
    tone_backend: ToneTTSBackend | None = None,
    local_model_dir: str | Path | None = None,
    local_model_type: str = "auto",
    local_vocoder: str | Path | None = None,
    local_threads: int = 4,
    local_speed: float = 1.0,
    local_data_dir: str | Path | None = None,
    local_dict_dir: str | Path | None = None,
    local_rule_fsts: str | None = None,
    local_voice: str | None = None,
    local_lang: str | None = None,
    local_steps: int | None = None,
    local_reference_audio: str | Path | None = None,
    local_reference_text: str | None = None,
    deepseek_transport: str = "auto",
    moss_backend: Any | None = None,
    moss_model_dir: str | Path | None = None,
    moss_threads: int = 4,
    moss_voice: str | None = None,
    moss_sample_mode: str = "fixed",
    m5_backend: Any | None = None,
    m5_model_dir: str | Path | None = None,
    m5_threads: int = 4,
    m5_prompt_wav: str | Path | None = None,
    m5_prompt_text: str | None = None,
    m5_lang: str = "Chinese",
    m5_seed: int = 1234,
    local_backend: LocalSherpaTTSBackend | None = None,
    local_models: list[LocalModelSpec] | None = None,
    local_model_default: str | None = None,
    local_backend_factory: Any | None = None,
) -> TTSDemoApp:
    api_key = (api_key or "").strip()
    provider = (provider or "auto").strip()
    if provider not in {"auto", "deepseek", "local", "moss", "m5", "tone"}:
        raise DelayBenchError(f"unsupported provider: {provider}")

    voice_list = [v.strip() for v in (voices or DEFAULT_VOICES) if v.strip()]
    default_voice = (voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    if default_voice not in voice_list:
        voice_list.insert(0, default_voice)

    tone = tone_backend or ToneTTSBackend()
    backends: dict[str, TTSBackend] = {"tone": tone}
    deepseek_status = ProviderInfo(
        id="deepseek",
        label=DeepSeekTTSBackend.label,
        available=False,
        reason="DEEPSEEK_API_KEY not set",
        voices=voice_list,
        default_voice=default_voice,
    )
    if api_key:
        backends["deepseek"] = DeepSeekTTSBackend(
            api_key,
            base_url=base_url,
            timeout_s=timeout_s,
            silence_rms=silence_rms,
            transport=deepseek_transport,
        )
        deepseek_status = ProviderInfo(
            id="deepseek",
            label=DeepSeekTTSBackend.label,
            available=True,
            voices=voice_list,
            default_voice=default_voice,
        )

    local_status = ProviderInfo(
        id="local",
        label=LocalSherpaTTSBackend.label,
        available=False,
        reason="no local TTS model (use --local-model-dir or auto-discovered models)",
    )
    local: LocalSherpaTTSBackend | LocalTTSPool | None = None
    if local_backend is not None:
        local = local_backend
    elif local_models:
        specs = list(local_models)
        if local_model_default:
            if not any(s.id == local_model_default for s in specs):
                raise DelayBenchError(f"unknown local model: {local_model_default}")
            specs.sort(key=lambda s: 0 if s.id == local_model_default else 1)
        local = LocalTTSPool(specs, backend_factory=local_backend_factory)
    elif local_model_dir:
        spec = make_local_model_spec(
            local_model_dir,
            model_type=local_model_type,
            vocoder=local_vocoder,
            data_dir=local_data_dir,
            dict_dir=local_dict_dir,
            rule_fsts=local_rule_fsts,
            voice=local_voice,
            num_threads=local_threads,
            speed=local_speed,
            lang=local_lang,
            num_steps=local_steps,
            reference_audio=local_reference_audio,
            reference_text=local_reference_text,
        )
        local = LocalTTSPool([spec], backend_factory=local_backend_factory)
    if isinstance(local, LocalTTSPool):
        backends["local"] = local
        local_status = ProviderInfo(
            id="local",
            label=LocalSherpaTTSBackend.label,
            available=True,
            models=local.model_list(),
            default_model=local.default_model_id,
        )
    elif local is not None:
        backends["local"] = local
        local_voices = list(local.voices) or ["speaker 0"]
        local_default = getattr(local, "default_voice", local_voices[0]) or local_voices[0]
        if local_default not in local_voices:
            local_voices.insert(0, local_default)
        local_model_type_label = str(getattr(local, "model_type", "local"))
        local_status = ProviderInfo(
            id="local",
            label=LocalSherpaTTSBackend.label,
            available=True,
            voices=local_voices,
            default_voice=local_default,
            models=[
                {
                    "id": "local",
                    "name": f"{_TYPE_LABELS.get(local_model_type_label, local_model_type_label)} · local",
                    "type": local_model_type_label,
                }
            ],
            default_model="local",
        )

    moss_status = ProviderInfo(
        id="moss",
        label="MOSS-TTS-Nano（本地流式 CPU）",
        available=False,
        reason="no MOSS-TTS-Nano model (use --moss-model-dir)",
    )
    moss = moss_backend
    if moss is None and moss_model_dir:
        from moss_tts_backend import MossTTSBackend

        moss = MossTTSBackend(
            moss_model_dir,
            num_threads=moss_threads,
            voice=moss_voice,
            sample_mode=moss_sample_mode,
        )
    if moss is not None:
        backends["moss"] = moss
        moss_status = ProviderInfo(
            id="moss",
            label=getattr(moss, "label", "MOSS-TTS-Nano（本地流式 CPU）"),
            available=True,
            voices=list(getattr(moss, "voices", []) or [moss.default_voice]),
            default_voice=getattr(moss, "default_voice", None),
        )

    m5_status = ProviderInfo(
        id="m5",
        label="M5-TTS-50M（本地流式 CPU）",
        available=False,
        reason="no M5-TTS-50M ONNX model (use --m5-model-dir)",
    )
    m5 = m5_backend
    if m5 is None and m5_model_dir:
        from m5_tts_backend import M5TTSBackend

        m5 = M5TTSBackend(
            m5_model_dir,
            num_threads=m5_threads,
            prompt_wav=m5_prompt_wav,
            prompt_text=m5_prompt_text,
            lang=m5_lang,
            seed=m5_seed,
        )
    if m5 is not None:
        backends["m5"] = m5
        m5_status = ProviderInfo(
            id="m5",
            label=getattr(m5, "label", "M5-TTS-50M（本地流式 CPU）"),
            available=True,
            voices=list(getattr(m5, "voices", ["reference"])),
            default_voice=getattr(m5, "default_voice", "reference"),
        )

    providers = [
        deepseek_status,
        local_status,
        moss_status,
        m5_status,
        ProviderInfo(
            id=tone.id,
            label=tone.label,
            available=True,
            voices=["tone"],
            default_voice="tone",
        ),
    ]

    if provider == "auto":
        if deepseek_status.available:
            default_provider = "deepseek"
        elif local_status.available:
            default_provider = "local"
        elif moss_status.available:
            default_provider = "moss"
        elif m5_status.available:
            default_provider = "m5"
        else:
            default_provider = "tone"
    else:
        if provider == "deepseek" and not deepseek_status.available:
            raise DelayBenchError("--provider deepseek requires DEEPSEEK_API_KEY")
        if provider == "local" and not local_status.available:
            raise DelayBenchError(
                "--provider local requires --local-model-dir or an auto-discovered model"
            )
        if provider == "moss" and not moss_status.available:
            raise DelayBenchError(
                "--provider moss requires --moss-model-dir with MOSS-TTS-Nano ONNX files"
            )
        if provider == "m5" and not m5_status.available:
            raise DelayBenchError(
                "--provider m5 requires --m5-model-dir with M5-TTS-50M ONNX files"
            )
        if provider not in backends:
            raise DelayBenchError(f"--provider {provider} is not available")
        default_provider = provider

    config = {
        "type": "config",
        "providers": [asdict(p) for p in providers],
        "default_provider": default_provider,
        "default_voice": default_voice,
        "voices": voice_list,
        "samples": samples if samples is not None else load_samples(),
        "sample_rate": SAMPLE_RATE,
        "max_text_chars": MAX_TEXT_CHARS,
    }
    return TTSDemoApp(backends, providers, config)


def make_process_request(config: dict[str, Any]):
    def process_request(connection, request) -> Response | None:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path = request.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/tts_demo.html"):
            try:
                body = PAGE.read_bytes()
            except OSError:
                return Response(
                    500,
                    "Internal Server Error",
                    Headers({"Content-Type": "text/plain; charset=utf-8"}),
                    b"tools/tts_demo.html is missing",
                )
            return Response(
                200,
                "OK",
                Headers(
                    {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}
                ),
                body,
            )
        if path == "/config":
            return Response(
                200,
                "OK",
                Headers(
                    {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}
                ),
                json.dumps(config, ensure_ascii=False).encode("utf-8"),
            )
        if path == "/favicon.ico":
            if FAVICON.exists():
                return Response(
                    200,
                    "OK",
                    Headers({"Content-Type": "image/svg+xml", "Cache-Control": "no-store"}),
                    FAVICON.read_bytes(),
                )
            return Response(204, "No Content", Headers())
        return Response(404, "Not Found", Headers({"Content-Type": "text/plain"}), b"not found")

    return process_request


def _collect_local_specs(
    args: argparse.Namespace,
) -> tuple[list[LocalModelSpec], str | None]:
    specs: list[LocalModelSpec] = []
    explicit_dir: Path | None = None
    if args.local_model_dir:
        explicit = make_local_model_spec(
            args.local_model_dir,
            model_type=args.local_model_type,
            vocoder=args.local_vocoder,
            data_dir=args.local_data_dir,
            dict_dir=args.local_dict_dir,
            rule_fsts=args.local_rule_fsts,
            voice=args.local_voice,
            num_threads=args.local_threads,
            speed=args.local_speed,
            lang=args.local_lang,
            num_steps=args.local_steps,
            reference_audio=args.local_reference_audio,
            reference_text=args.local_reference_text,
        )
        specs.append(explicit)
        explicit_dir = Path(args.local_model_dir).resolve()

    roots: list[Path] = [
        ROOT / "models",
        Path.home() / ".cache" / "delaybench" / "models",
    ]
    roots.extend(Path(p) for p in (args.models_dir or []))
    for spec in discover_local_models(
        roots, num_threads=args.local_threads, speed=args.local_speed
    ):
        if explicit_dir is not None and spec.model_dir.resolve() == explicit_dir:
            continue
        specs.append(spec)

    default_id: str | None = None
    if args.local_model:
        if not any(s.id == args.local_model for s in specs):
            available = ", ".join(s.id for s in specs) or "(none)"
            raise DelayBenchError(
                f"unknown local model {args.local_model!r}; available: {available}"
            )
        default_id = args.local_model
    elif specs:
        default_id = specs[0].id
    if specs and not args.local_model_dir:
        overrides: dict[str, Any] = {}
        if args.local_voice:
            overrides["voice"] = args.local_voice
        if args.local_lang:
            overrides["lang"] = args.local_lang
        if args.local_steps is not None:
            overrides["num_steps"] = args.local_steps
        if args.local_reference_audio:
            overrides["reference_audio"] = Path(args.local_reference_audio)
        if args.local_reference_text:
            overrides["reference_text"] = args.local_reference_text
        if overrides:
            target = default_id or specs[0].id
            specs = [
                replace(s, **overrides) if s.id == target else s for s in specs
            ]
    return specs, default_id


async def run(args: argparse.Namespace) -> None:
    specs, default_local = _collect_local_specs(args)
    moss_backend = None
    moss_dir = args.moss_model_dir
    try:
        from moss_tts_backend import MossTTSBackend, find_moss_manifest
    except Exception:  # noqa: BLE001
        MossTTSBackend = None  # type: ignore[assignment]
        find_moss_manifest = None  # type: ignore[assignment]
    if moss_dir is None and find_moss_manifest is not None:
        default_moss = (
            Path.home() / ".cache" / "delaybench" / "models" / "moss-tts-nano"
        )
        if find_moss_manifest(default_moss) is not None:
            moss_dir = default_moss
    if moss_dir is not None and MossTTSBackend is not None:
        try:
            moss_backend = MossTTSBackend(
                moss_dir,
                num_threads=args.moss_threads,
                voice=args.moss_voice,
                sample_mode=args.moss_sample_mode,
            )
        except Exception as exc:  # noqa: BLE001
            if args.moss_model_dir:
                raise DelayBenchError(f"MOSS-TTS-Nano unavailable: {exc}") from exc
            print(f"MOSS-TTS-Nano unavailable: {exc}", flush=True)
    try:
        app_config = load_config(args.config, project_root=ROOT)
    except ValueError as exc:
        raise DelayBenchError(str(exc)) from exc
    base_url = args.base_url or app_config.base_url or "https://api.deepseek.com"
    m5_backend = None
    m5_dir = args.m5_model_dir
    try:
        from m5_tts_backend import M5TTSBackend, find_m5_model_dir
    except Exception:  # noqa: BLE001
        M5TTSBackend = None  # type: ignore[assignment]
        find_m5_model_dir = None  # type: ignore[assignment]
    if m5_dir is None and find_m5_model_dir is not None:
        default_m5 = Path.home() / ".cache" / "delaybench" / "models" / "m5-tts-50m-onnx"
        if find_m5_model_dir(default_m5) is not None:
            m5_dir = default_m5
    if m5_dir is not None and M5TTSBackend is not None:
        try:
            m5_backend = M5TTSBackend(
                m5_dir,
                num_threads=args.m5_threads,
                prompt_wav=args.m5_prompt_wav,
                prompt_text=args.m5_prompt_text,
                lang=args.m5_lang,
                seed=args.m5_seed,
            )
        except Exception as exc:  # noqa: BLE001
            if args.m5_model_dir:
                raise DelayBenchError(f"M5-TTS-50M unavailable: {exc}") from exc
            print(f"M5-TTS-50M unavailable: {exc}", flush=True)
    app = create_app(
        api_key=app_config.api_key,
        base_url=base_url,
        timeout_s=args.timeout,
        silence_rms=args.silence_rms,
        provider=args.provider,
        voice=args.voice,
        voices=[v for v in args.voices.split(",") if v.strip()],
        local_models=specs or None,
        local_model_default=default_local,
        deepseek_transport=args.deepseek_transport,
        moss_backend=moss_backend,
        m5_backend=m5_backend,
    )
    if app_config.api_key:
        print(
            f"DeepSeek credentials loaded from "
            f"{'environment' if app_config.source == 'environment' else 'config file: ' + str(app_config.source)}",
            flush=True,
        )
    for p in app.providers:
        state = "available" if p.available else f"unavailable ({p.reason})"
        print(f"provider {p.id}: {state}", flush=True)
    if not app.providers[0].available:
        print("DEEPSEEK_API_KEY is not set: DeepSeek TTS is unavailable.", flush=True)
    local = app.backends.get("local")
    if isinstance(local, LocalTTSPool):
        models = local.model_list()
        print(
            "local models: "
            + ", ".join(f"{m['id']} [{m['type']}]" for m in models),
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            info = await local.warmup(local.default_model_id)
            print(
                f"local TTS preloaded: {info['name']} ({info['model_type']}, "
                f"{info['sample_rate']} Hz, {info['num_speakers']} speaker(s)) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"local TTS preload failed: {exc}", flush=True)
    elif local is not None:
        print(
            f"local TTS loaded: {local.model_type}, {local.sample_rate} Hz, "
            f"{local.num_speakers} speaker(s)",
            flush=True,
        )
    moss = app.backends.get("moss")
    if moss is not None:
        voice_names = list(getattr(moss, "voices", []) or [])
        preview = ", ".join(voice_names[:8])
        if len(voice_names) > 8:
            preview += f", ... ({len(voice_names)} total)"
        print(f"MOSS voices: {preview}", flush=True)
        t0 = time.perf_counter()
        try:
            await asyncio.to_thread(moss.ensure_loaded)
            print(
                f"MOSS-TTS-Nano loaded in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"MOSS-TTS-Nano preload failed: {exc}", flush=True)
    m5 = app.backends.get("m5")
    if m5 is not None:
        print(
            f"M5 voice: {', '.join(getattr(m5, 'voices', []) or [])}; "
            f"prompt wav: {getattr(getattr(m5, 'prompt_wav', None), 'name', '?')}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            await asyncio.to_thread(m5.ensure_loaded)
            print(
                f"M5-TTS-50M loaded in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"M5-TTS-50M preload failed: {exc}", flush=True)
    if app.config["default_provider"] == "tone":
        print(
            "Note: the tone provider is a placeholder tone, not synthesized speech.",
            flush=True,
        )
    print(f"TTS demo: http://{args.host}:{args.port}/", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    async with serve(
        app.ws_handler,
        args.host,
        args.port,
        process_request=make_process_request(app.config),
        max_size=None,
        ping_interval=None,
    ):
        await asyncio.Future()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument(
        "--provider",
        choices=["auto", "deepseek", "local", "moss", "m5", "tone"],
        default="auto",
    )
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--voices", default=",".join(DEFAULT_VOICES))
    ap.add_argument(
        "--config",
        default=None,
        help="config file (TOML or .env) with DeepSeek credentials "
        "(default: delaybench.toml / .delaybench.toml / .env in the project root)",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help="DeepSeek API base URL (default: config base_url or https://api.deepseek.com)",
    )
    ap.add_argument(
        "--deepseek-transport",
        choices=["auto", "websocket", "http"],
        default="auto",
        help="DeepSeek TTS transport: auto tries WebSocket then falls back to "
        "HTTP POST streaming (default: auto)",
    )
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--silence-rms", type=float, default=200.0)
    ap.add_argument(
        "--local-model-dir",
        default=None,
        help="explicit local TTS model directory (VITS / Matcha / Kokoro); "
        "also auto-discovers other models",
    )
    ap.add_argument(
        "--local-model-type",
        choices=[
            "auto",
            "vits",
            "piper",
            "matcha",
            "kokoro",
            "kitten",
            "supertonic",
            "pocket",
            "zipvoice",
        ],
        default="auto",
    )
    ap.add_argument(
        "--local-vocoder",
        default=None,
        help="vocoder ONNX path for Matcha/ZipVoice models (if not found automatically)",
    )
    ap.add_argument(
        "--local-threads",
        type=int,
        default=4,
        help="ONNX Runtime intra-op threads for local TTS models (default: 4)",
    )
    ap.add_argument("--local-speed", type=float, default=1.0)
    ap.add_argument("--local-data-dir", default=None)
    ap.add_argument("--local-dict-dir", default=None)
    ap.add_argument(
        "--local-voice",
        default=None,
        help="default speaker for local TTS, e.g. 'speaker 47' (Kokoro Chinese female)",
    )
    ap.add_argument(
        "--local-rule-fsts",
        default=None,
        help="comma-separated rule FST files (default: all *.fst in the model dir)",
    )
    ap.add_argument(
        "--models-dir",
        action="append",
        default=None,
        help="extra root directory to scan for local TTS models (repeatable); "
        "defaults also scan models/ and ~/.cache/delaybench/models",
    )
    ap.add_argument(
        "--local-model",
        default=None,
        help="default local model id (see the local models list printed at startup)",
    )
    ap.add_argument(
        "--local-lang",
        default=None,
        help="language for Supertonic TTS (en/ko/es/pt/fr; default: en)",
    )
    ap.add_argument(
        "--local-steps",
        type=int,
        default=None,
        help="flow/ODE steps for Supertonic (default 8), Pocket (5), ZipVoice (4)",
    )
    ap.add_argument(
        "--local-reference-audio",
        default=None,
        help="reference WAV for Pocket TTS / ZipVoice voice cloning "
        "(default: first wav in model test_wavs/)",
    )
    ap.add_argument(
        "--local-reference-text",
        default=None,
        help="reference transcript for ZipVoice "
        "(default: lookup in test_wavs/prompt.txt)",
    )
    ap.add_argument(
        "--moss-model-dir",
        default=None,
        help="MOSS-TTS-Nano ONNX model root containing browser_poc_manifest.json "
        "and the MOSS-TTS-Nano-100M-ONNX / MOSS-Audio-Tokenizer-Nano-ONNX dirs "
        "(default: auto-detect ~/.cache/delaybench/models/moss-tts-nano)",
    )
    ap.add_argument(
        "--moss-threads",
        type=int,
        default=4,
        help="ONNX Runtime threads for MOSS-TTS-Nano (default: 4)",
    )
    ap.add_argument(
        "--moss-voice",
        default=None,
        help="default MOSS builtin voice name (default: first manifest voice, Junhao)",
    )
    ap.add_argument(
        "--moss-sample-mode",
        choices=["fixed", "greedy", "full"],
        default="fixed",
        help="MOSS frame sampling mode (default: fixed)",
    )
    ap.add_argument(
        "--m5-model-dir",
        default=None,
        help="M5-TTS-50M ONNX model directory (default: auto-detect "
        "~/.cache/delaybench/models/m5-tts-50m-onnx)",
    )
    ap.add_argument(
        "--m5-threads",
        type=int,
        default=4,
        help="ONNX Runtime threads for M5-TTS (default: 4)",
    )
    ap.add_argument(
        "--m5-prompt-wav",
        default=None,
        help="reference WAV for M5-TTS voice cloning "
        "(default: <model-dir>/reference.wav)",
    )
    ap.add_argument(
        "--m5-prompt-text",
        default=None,
        help="exact transcript of the M5-TTS reference WAV",
    )
    ap.add_argument(
        "--m5-lang",
        default="Chinese",
        help="language tag for M5-TTS conditioning (default: Chinese)",
    )
    ap.add_argument("--m5-seed", type=int, default=1234)
    args = ap.parse_args()
    try:
        asyncio.run(run(args))
    except DelayBenchError as exc:
        print(f"tts_demo: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
