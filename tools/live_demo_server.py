"""Local live microphone demo for the streaming sherpa-onnx ASR models.

One process serves a single-page UI at http://127.0.0.1:8765/ and accepts
WebSocket connections on the same port. The browser captures the microphone,
resamples to 16 kHz mono PCM in 100 ms chunks and streams them as binary
frames; each chunk is fed into a sherpa-onnx OnlineRecognizer stream and the
partial / final transcripts are pushed back. Audio never leaves this machine.

Usage:
  python tools/live_demo_server.py
  python tools/live_demo_server.py --port 8765 --model zipformer-zh-14M-2023-02-23
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from run_oss_bench import build_recognizer, load_models  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.http11 import Response  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_MODEL = "zipformer-multilingual-2025-02-10"
DEFAULT_THREADS = 4
PAGE = TOOLS / "live_demo.html"
FAVICON = ROOT / "assets" / "favicon.svg"


def available_models() -> list[dict]:
    """Streaming models from the manifest whose files exist on disk."""
    out = []
    for m in load_models():
        base = ROOT / m["dir"]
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


class RecognizerPool:
    """Lazily builds and caches CPU recognizers keyed by (model id, threads)."""

    def __init__(self) -> None:
        self._manifest = {m["id"]: m for m in load_models()}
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


def make_handler(pool: RecognizerPool):
    async def send(ws, payload: dict) -> None:
        await ws.send(json.dumps(payload, ensure_ascii=False))

    async def handler(ws) -> None:
        session = Session(pool)
        await send(
            ws,
            {
                "type": "models",
                "models": available_models(),
                "default": DEFAULT_MODEL,
                "default_threads": DEFAULT_THREADS,
            },
        )
        try:
            await _serve_commands(ws, session, send)
        except ConnectionClosed:
            session.stop()

    async def _serve_commands(ws, session, send) -> None:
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

    return handler


def process_request(connection, request) -> Response | None:
    # WebSocket upgrades reuse the same paths; let them through to the handler.
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return None
    path = request.path.split("?", 1)[0]
    if path in ("/", "/index.html", "/live_demo.html"):
        try:
            body = PAGE.read_bytes()
        except OSError:
            return Response(
                500,
                "Internal Server Error",
                Headers({"Content-Type": "text/plain; charset=utf-8"}),
                b"tools/live_demo.html is missing",
            )
        return Response(
            200,
            "OK",
            Headers({"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}),
            body,
        )
    if path == "/models":
        payload = {
            "type": "models",
            "models": available_models(),
            "default": DEFAULT_MODEL,
            "default_threads": DEFAULT_THREADS,
        }
        return Response(
            200,
            "OK",
            Headers({"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"}),
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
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


async def run(args: argparse.Namespace) -> None:
    pool = RecognizerPool()
    if not pool.available:
        print("No streaming model files found under models/. Run tools/fetch_oss_models.py first.")
        return
    print(f"models available: {', '.join(m['id'] for m in pool.available)}", flush=True)
    preload = args.model if args.model in {m["id"] for m in pool.available} else pool.available[0]["id"]
    print(f"preloading {preload} ({args.threads} threads) ...", flush=True)
    t0 = time.perf_counter()
    try:
        await pool.get(preload, args.threads)
        print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"preload failed: {exc}", flush=True)
    print(f"Live demo: http://{args.host}:{args.port}/", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    handler = make_handler(pool)
    async with serve(
        handler,
        args.host,
        args.port,
        process_request=process_request,
        max_size=None,
        ping_interval=None,
    ):
        await asyncio.Future()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    args = ap.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
