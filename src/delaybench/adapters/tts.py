"""DeepSeek streaming WebSocket TTS adapter."""

from __future__ import annotations

import asyncio
import json
import time
from urllib.parse import urlencode, urlsplit, urlunsplit

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import WebSocketException

from ..audio import TTSStreamMeter
from .base import DelayBenchError, TTSMeasurement


def _ws_url(base_url: str, voice_id: str) -> str:
    parts = urlsplit(base_url.rstrip("/"))
    scheme = "wss" if parts.scheme in ("https", "wss") else "ws"
    path = parts.path.rstrip("/")
    endpoint = f"{path}/tools/tts" if path.endswith("/v1") else f"{path}/v1/tools/tts"
    query = urlencode({"voice_id": voice_id, "format": "pcm"})
    return urlunsplit((scheme, parts.netloc, endpoint, query, ""))


class DeepSeekTTS:
    """Stream PCM16 from DeepSeek TTS and measure first-audible latency.

    ``connect_mode="warm"`` opens the WebSocket before starting the timer,
    so the reported latency excludes connection setup. ``"cold"`` includes
    connection setup. In both modes the connection cost is kept separately as
    ``connect_ms``.
    """

    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://api.deepseek.com",
        voice: str = "stella",
        connect_mode: str = "warm",
        timeout_s: float = 60.0,
        silence_rms: float = 200.0,
        sample_rate: int = 24_000,
    ):
        if not api_key:
            raise DelayBenchError(
                "missing DEEPSEEK_API_KEY; set it in the environment before running TTS"
            )
        if connect_mode not in {"warm", "cold"}:
            raise DelayBenchError("connect_mode must be 'warm' or 'cold'")
        self._key = api_key
        self.base_url = base_url
        self.voice = voice
        self.connect_mode = connect_mode
        self.timeout_s = timeout_s
        self.silence_rms = silence_rms
        self.sample_rate = sample_rate
        self.name = f"deepseek:tts:{voice}"

    async def _open(self, timeout: float):
        cm = ws_connect(
            _ws_url(self.base_url, self.voice),
            additional_headers={"Authorization": f"Bearer {self._key}"},
            open_timeout=timeout,
            max_size=None,
            ping_interval=25,
            ping_timeout=25,
        )
        ws = await cm.__aenter__()
        return cm, ws

    @staticmethod
    async def _close(conn) -> None:
        if conn is None:
            return
        cm, ws = conn
        try:
            await cm.__aexit__(None, None, None)
        except Exception:
            try:
                await ws.close()
            except Exception:
                pass

    async def synthesize(self, text: str) -> TTSMeasurement:
        if not text.strip():
            raise DelayBenchError("empty TTS text")
        try:
            return await asyncio.wait_for(self._synthesize(text), timeout=self.timeout_s)
        except asyncio.TimeoutError as exc:
            raise DelayBenchError(f"TTS timed out after {self.timeout_s:g}s") from exc

    async def _synthesize(self, text: str) -> TTSMeasurement:
        conn = None
        connect_ms: float | None = None
        try:
            if self.connect_mode == "warm":
                connect_start = time.perf_counter()
                conn = await self._open(self.timeout_s)
                connect_ms = round((time.perf_counter() - connect_start) * 1000.0, 2)
                start = time.perf_counter()
            else:
                start = time.perf_counter()
                conn = await self._open(self.timeout_s)
                connect_ms = round((time.perf_counter() - start) * 1000.0, 2)

            _cm, ws = conn
            meter = TTSStreamMeter(
                start_time=start,
                rate=self.sample_rate,
                silence_rms=self.silence_rms,
            )
            await ws.send(json.dumps({"event": "text", "text": text}))
            await ws.send(json.dumps({"event": "finish_text"}))

            finish: dict | None = None
            async for message in ws:
                now = time.perf_counter()
                if isinstance(message, bytes):
                    meter.note_audio(message, now)
                    continue
                try:
                    event = json.loads(message)
                except (TypeError, ValueError):
                    continue
                if event.get("event") == "finish":
                    meter.note_finish(now)
                    finish = event
                    break
            if finish is None:
                raise DelayBenchError("TTS connection closed before finish")
            if finish.get("code") != "success":
                raise DelayBenchError(
                    f"TTS failed ({finish.get('code', 'unknown')}): "
                    f"{str(finish.get('message', ''))[:160]}"
                )
            result = meter.result()
            return TTSMeasurement(
                latency_ms=result["audible_ttfa_ms"],
                first_audio_ms=result["first_audio_ms"],
                leading_silence_ms=result["leading_silence_ms"],
                total_ms=result["total_ms"],
                audio_ms=result["audio_ms"],
                rtf=result["rtf"],
                connect_ms=connect_ms,
                frames=result["frames"],
                bytes=result["bytes"],
                audible=bool(result["audible"]),
            )
        except DelayBenchError:
            raise
        except (WebSocketException, OSError, ValueError) as exc:
            raise DelayBenchError(
                f"TTS connection failed: {type(exc).__name__}: {str(exc)[:160]}"
            ) from exc
        finally:
            await self._close(conn)

    async def aclose(self) -> None:
        return None
