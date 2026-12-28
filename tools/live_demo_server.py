"""Unified ASR demo: local live microphone streaming + DeepSeek ASR.

One process serves a single-page UI (default http://127.0.0.1:8767/) with two
sections:

  * Local streaming ASR (CPU, sherpa-onnx): the browser captures the
    microphone, resamples to 16 kHz mono PCM in 100 ms chunks and streams them
    as binary WebSocket frames; partial/final transcripts are pushed back.
  * DeepSeek ASR (cloud, one-shot): built-in probes, WAV upload or browser
    recording sent over WebSocket as base64 WAV; latency and CER/WER are
    returned. Credentials come from delaybench.toml / --config / env.

Usage:
  python tools/live_demo_server.py
  python tools/live_demo_server.py --port 8767 --config delaybench.toml
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from asr_demo_server import AsrDemoState  # noqa: E402
from delaybench.config import load_config  # noqa: E402
from run_oss_bench import build_recognizer, load_models  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.http11 import Response  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_MODEL = "zipformer-multilingual-2025-02-10"
DEFAULT_THREADS = 4
PAGE = TOOLS / "asr_demo.html"
FAVICON = ROOT / "assets" / "favicon.svg"
DEEPSEEK_BASE = "https://api.deepseek.com"


def _cached_xasr_model() -> dict | None:
    """Expose the cached X-ASR 480ms int8 model as a local streaming option."""
    cache = (
        Path.home()
        / ".cache"
        / "delaybench"
        / "models"
        / "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
        / "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
    )
    required = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
    if not all((cache / name).is_file() for name in required):
        return None
    return {
        "id": "x-asr-480ms-int8",
        "name": "X-ASR zh-en 480ms (int8, cached)",
        "kind": "transducer",
        "model_type": "zipformer2",
        "dir": str(cache),
        "tokens": "tokens.txt",
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.onnx",
        "joiner": "joiner.int8.onnx",
        "langs": ["zh", "en"],
    }


def load_model_specs() -> list[dict]:
    specs = list(load_models())
    extra = _cached_xasr_model()
    if extra is not None and not any(m["id"] == extra["id"] for m in specs):
        specs.append(extra)
    return specs


def available_models() -> list[dict]:
    """Streaming models from the manifest (plus cached X-ASR) present on disk."""
    out = []
    for m in load_model_specs():
        base = Path(m["dir"])
        if not base.is_absolute():
            base = ROOT / base
        names = [m.get(k) for k in ("tokens", "encoder", "decoder", "joiner", "model")]
        if any(n is not None and not (base / n).exists() for n in names):
            continue
        out.append(
            {
                "id": m["id"],
                "name": m["name"],
                "langs": m.get("langs", []),
                "kind": m.get("kind", ""),
            }
        )
    return out


def models_payload() -> dict:
    models = available_models()
    ids = [m["id"] for m in models]
    default = DEFAULT_MODEL if DEFAULT_MODEL in ids else (ids[0] if ids else None)
    return {
        "type": "models",
        "models": models,
        "default": default,
        "default_threads": DEFAULT_THREADS,
    }


class RecognizerPool:
    """Lazily builds and caches CPU recognizers keyed by (model id, threads)."""

    def __init__(self) -> None:
        self._manifest = {m["id"]: m for m in load_model_specs()}
        self._cache: dict[tuple[str, int], object] = {}
        self._lock = asyncio.Lock()
        self.available = available_models()

    async def get(self, model_id: str, threads: int):
        key = (model_id, threads)
        rec = self._cache.get(key)
        if rec is not None:
            return rec
        if model_id not in self._manifest:
            raise ValueError(f"unknown model id: {model_id}")
        if model_id not in {m["id"] for m in available_models()}:
            raise ValueError(f"model files not downloaded: {model_id}")
        async with self._lock:
            if key not in self._cache:
                model = self._manifest[model_id]
                self._cache[key] = await asyncio.to_thread(
                    build_recognizer, model, threads, "cpu"
                )
        return self._cache[key]


class Session:
    """One microphone utterance stream over a WebSocket connection."""

    def __init__(self, pool: RecognizerPool) -> None:
        self.pool = pool
        self.rec = None
        self.model_id: str | None = None
        self.threads: int | None = None
        self.stream = None
        self.active = False
        self._reset_utterance()

    def _reset_utterance(self) -> None:
        self.stream = self.rec.create_stream() if self.rec is not None else None
        self.t_first_audio: float | None = None
        self.first_partial_ms: float | None = None
        self.last_text = ""
        self.updates = 0
        self.audio_samples = 0
        self.compute_s = 0.0
        self.last_decode_ms = 0.0

    async def start(self, model_id: str, threads: int):
        if (self.model_id, self.threads) != (model_id, threads) or self.rec is None:
            self.rec = await self.pool.get(model_id, threads)
            self.model_id = model_id
            self.threads = threads
        self._reset_utterance()
        self.active = True

    def stop(self) -> None:
        self.active = False
        self._reset_utterance()

    def _stats(self) -> dict:
        audio_s = self.audio_samples / SAMPLE_RATE
        rtf = self.compute_s / audio_s if audio_s > 0 else None
        return {
            "audio_ms": round(audio_s * 1000),
            "decode_ms": round(self.last_decode_ms, 1),
            "rtf": round(rtf, 3) if rtf is not None else None,
            "first_partial_ms": (
                round(self.first_partial_ms) if self.first_partial_ms is not None else None
            ),
            "updates": self.updates,
        }

    def feed(self, pcm: bytes) -> dict | None:
        """Decode one 16 kHz int16 chunk. Returns a partial event when text changed."""
        t0 = time.perf_counter()
        if len(pcm) % 2:
            pcm = pcm[:-1]
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size == 0:
            return None
        if self.t_first_audio is None:
            self.t_first_audio = t0
        self.stream.accept_waveform(SAMPLE_RATE, samples)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = self.rec.get_result(self.stream)
        dt = (time.perf_counter() - t0) * 1000.0
        self.compute_s += dt / 1000.0
        self.audio_samples += int(samples.size)
        self.last_decode_ms = dt
        if text != self.last_text:
            self.last_text = text
            self.updates += 1
            if text and self.first_partial_ms is None and self.t_first_audio is not None:
                self.first_partial_ms = (t0 - self.t_first_audio) * 1000.0
            return {"type": "partial", "text": text, **self._stats()}
        return None

    def finish(self) -> dict:
        """Flush the current utterance and start a fresh stream for the next one."""
        t0 = time.perf_counter()
        # Streaming models with right-context lookahead (e.g. X-ASR) need a
        # short run of trailing silence to emit their final tokens.
        tail_samples = int(1.2 * SAMPLE_RATE)
        self.stream.accept_waveform(
            SAMPLE_RATE, np.zeros(tail_samples, dtype=np.float32)
        )
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        final = self.rec.get_result(self.stream)
        flush_ms = (time.perf_counter() - t0) * 1000.0
        self.compute_s += flush_ms / 1000.0
        self.last_decode_ms = flush_ms
        msg = {
            "type": "final",
            "text": final,
            "flush_ms": round(flush_ms, 1),
            **self._stats(),
        }
        self._reset_utterance()
        return msg


def make_handler(pool: RecognizerPool, deepseek_state: AsrDemoState | None = None):
    async def send(ws, payload: dict) -> None:
        await ws.send(json.dumps(payload, ensure_ascii=False))

    async def handler(ws) -> None:
        session = Session(pool)
        deepseek_tasks: set[asyncio.Task] = set()
        await send(ws, models_payload())
        try:
            await _serve_commands(ws, session, send, deepseek_state, deepseek_tasks)
        except ConnectionClosed:
            session.stop()
        finally:
            for task in list(deepseek_tasks):
                if not task.done():
                    task.cancel()
            if deepseek_tasks:
                await asyncio.gather(*deepseek_tasks, return_exceptions=True)

    async def _deepseek_task(ws, send, request_id, fn, *args, **kwargs):
        try:
            result = await asyncio.to_thread(fn, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": str(exc)[:400]}
        try:
            await send(
                ws,
                {
                    "type": "deepseek_result",
                    "request_id": request_id,
                    "result": result,
                },
            )
        except Exception:  # noqa: BLE001
            pass

    async def _serve_commands(
        ws, session, send, deepseek_state=None, deepseek_tasks=None
    ) -> None:
        if deepseek_tasks is None:
            deepseek_tasks = set()
        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                if not session.active:
                    continue
                try:
                    msg = await asyncio.to_thread(session.feed, bytes(raw))
                except Exception as exc:  # noqa: BLE001
                    await send(ws, {"type": "error", "message": f"decoding failed: {exc}"})
                    session.stop()
                    continue
                if msg is not None:
                    await send(ws, msg)
                continue

            try:
                cmd = json.loads(raw)
            except (TypeError, ValueError):
                continue
            kind = cmd.get("type")
            if kind == "start":
                model_id = str(cmd.get("model") or DEFAULT_MODEL)
                try:
                    threads = int(cmd.get("threads") or DEFAULT_THREADS)
                except (TypeError, ValueError):
                    threads = DEFAULT_THREADS
                threads = max(1, min(threads, 32))
                need_load = (session.model_id, session.threads) != (model_id, threads)
                try:
                    if need_load:
                        await send(ws, {"type": "status", "state": "loading", "model": model_id})
                    await session.start(model_id, threads)
                except Exception as exc:  # noqa: BLE001
                    await send(ws, {"type": "error", "message": f"model load failed: {exc}"})
                    continue
                await send(
                    ws,
                    {
                        "type": "ready",
                        "model": model_id,
                        "threads": threads,
                        "loaded": need_load,
                    },
                )
            elif kind == "finish":
                if session.active and session.stream is not None:
                    try:
                        msg = await asyncio.to_thread(session.finish)
                    except Exception as exc:  # noqa: BLE001
                        await send(ws, {"type": "error", "message": f"flush failed: {exc}"})
                        continue
                    await send(ws, msg)
            elif kind == "stop":
                session.stop()
            elif kind == "deepseek_probe":
                request_id = str(cmd.get("request_id") or "")
                probe_id = str(cmd.get("probe_id") or "")
                if deepseek_state is None:
                    await send(
                        ws,
                        {
                            "type": "deepseek_result",
                            "request_id": request_id,
                            "result": {"ok": False, "error": "DeepSeek ASR unavailable"},
                        },
                    )
                    continue

                async def run_probe(request_id=request_id, probe_id=probe_id):
                    if deepseek_state is None:
                        return
                    wav, meta = deepseek_state.probe_audio(probe_id)
                    if wav is None:
                        raise ValueError(f"unknown probe id: {probe_id}")
                    result = await asyncio.to_thread(
                        deepseek_state.transcribe, wav, probe_meta=meta
                    )
                    await send(
                        ws,
                        {
                            "type": "deepseek_result",
                            "request_id": request_id,
                            "result": result,
                        },
                    )

                async def safe_probe(request_id=request_id, probe_id=probe_id):
                    try:
                        await run_probe(request_id=request_id, probe_id=probe_id)
                    except Exception as exc:  # noqa: BLE001
                        try:
                            await send(
                                ws,
                                {
                                    "type": "deepseek_result",
                                    "request_id": request_id,
                                    "result": {"ok": False, "error": str(exc)[:400]},
                                },
                            )
                        except Exception:  # noqa: BLE001
                            pass

                task = asyncio.create_task(safe_probe())
                deepseek_tasks.add(task)
                task.add_done_callback(deepseek_tasks.discard)
            elif kind == "deepseek_audio":
                request_id = str(cmd.get("request_id") or "")
                if deepseek_state is None:
                    await send(
                        ws,
                        {
                            "type": "deepseek_result",
                            "request_id": request_id,
                            "result": {"ok": False, "error": "DeepSeek ASR unavailable"},
                        },
                    )
                    continue

                async def run_audio(request_id=request_id, encoded=str(cmd.get("audio_b64") or "")):
                    if deepseek_state is None:
                        return
                    try:
                        wav_bytes = base64.b64decode(encoded, validate=True)
                    except Exception as exc:  # noqa: BLE001
                        raise ValueError(f"invalid base64 audio: {exc}") from exc
                    result = await asyncio.to_thread(
                        deepseek_state.transcribe, wav_bytes, probe_meta=None
                    )
                    await send(
                        ws,
                        {
                            "type": "deepseek_result",
                            "request_id": request_id,
                            "result": result,
                        },
                    )

                async def safe_audio(request_id=request_id, encoded=str(cmd.get("audio_b64") or "")):
                    try:
                        await run_audio(request_id=request_id, encoded=encoded)
                    except Exception as exc:  # noqa: BLE001
                        try:
                            await send(
                                ws,
                                {
                                    "type": "deepseek_result",
                                    "request_id": request_id,
                                    "result": {"ok": False, "error": str(exc)[:400]},
                                },
                            )
                        except Exception:  # noqa: BLE001
                            pass

                task = asyncio.create_task(safe_audio())
                deepseek_tasks.add(task)
                task.add_done_callback(deepseek_tasks.discard)

    return handler


def make_process_request(pool: RecognizerPool, deepseek_state: AsrDemoState | None = None):
    def process_request(connection, request) -> Response | None:
        # WebSocket upgrades reuse the same paths; let them through to the handler.
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        parsed = urlsplit(request.path)
        path = parsed.path
        if path in ("/", "/index.html", "/asr_demo.html", "/live_demo.html"):
            try:
                body = PAGE.read_bytes()
            except OSError:
                return Response(
                    500,
                    "Internal Server Error",
                    Headers({"Content-Type": "text/plain; charset=utf-8"}),
                    b"tools/asr_demo.html is missing",
                )
            return Response(
                200,
                "OK",
                Headers({"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}),
                body,
            )
        if path == "/models":
            return Response(
                200,
                "OK",
                Headers({"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}),
                json.dumps(models_payload(), ensure_ascii=False).encode("utf-8"),
            )
        if path == "/api/config":
            deepseek_cfg = (
                deepseek_state.config_payload()
                if deepseek_state is not None
                else {"available": False, "reason": "DeepSeek ASR unavailable", "probes": []}
            )
            payload = {
                "type": "config",
                "local": models_payload(),
                "deepseek": deepseek_cfg,
            }
            return Response(
                200,
                "OK",
                Headers({"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}),
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )
        if path == "/api/probe":
            query = parse_qs(parsed.query)
            probe_id = (query.get("id") or [""])[0]
            if deepseek_state is None:
                return Response(
                    404,
                    "Not Found",
                    Headers({"Content-Type": "application/json; charset=utf-8"}),
                    b'{"ok": false, "error": "DeepSeek ASR unavailable"}',
                )
            wav, _meta = deepseek_state.probe_audio(probe_id)
            if wav is None:
                return Response(
                    404,
                    "Not Found",
                    Headers({"Content-Type": "application/json; charset=utf-8"}),
                    b'{"ok": false, "error": "unknown probe id"}',
                )
            return Response(
                200,
                "OK",
                Headers({"Content-Type": "audio/wav", "Cache-Control": "no-store"}),
                wav,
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


async def run(args: argparse.Namespace) -> None:
    pool = RecognizerPool()
    try:
        app_config = load_config(args.config, project_root=ROOT)
    except ValueError as exc:
        print(f"asr_demo: {exc}", flush=True)
        return
    base_url = args.base_url or app_config.base_url or DEEPSEEK_BASE
    deepseek_state = AsrDemoState(
        api_key=app_config.api_key,
        base_url=base_url,
        timeout_s=args.timeout,
        probes_path=ROOT / "probes" / "asr.toml",
        audio_dir=ROOT / "probes" / "audio" / "asr",
        credential_source=app_config.source,
    )
    if app_config.api_key:
        source = (
            "environment"
            if app_config.source == "environment"
            else f"config file: {app_config.source}"
        )
        print(f"DeepSeek credentials loaded from {source}", flush=True)
    else:
        print("DEEPSEEK_API_KEY is not configured: DeepSeek ASR is disabled.", flush=True)
    print(
        f"deepseek:asr {'available' if deepseek_state.api_key else 'unavailable'}; "
        f"{len(deepseek_state._probe_audio)} probe audio files loaded",
        flush=True,
    )
    if pool.available:
        print(f"local streaming models available: {', '.join(m['id'] for m in pool.available)}", flush=True)
        default_id = models_payload()["default"]
        preload = args.model if args.model in {m["id"] for m in pool.available} else default_id
        if preload:
            print(f"preloading {preload} ({args.threads} threads) ...", flush=True)
            t0 = time.perf_counter()
            try:
                await pool.get(preload, args.threads)
                print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"preload failed: {exc}", flush=True)
    else:
        print(
            "No local streaming model files found under models/; "
            "run tools/fetch_oss_models.py to enable the local section.",
            flush=True,
        )
    print(f"ASR demo: http://{args.host}:{args.port}/", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    handler = make_handler(pool, deepseek_state)
    try:
        async with serve(
            handler,
            args.host,
            args.port,
            process_request=make_process_request(pool, deepseek_state),
            max_size=None,
            ping_interval=None,
        ):
            await asyncio.Future()
    finally:
        deepseek_state.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    ap.add_argument(
        "--config",
        default=None,
        help="config file (TOML or .env) with DeepSeek credentials",
    )
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
