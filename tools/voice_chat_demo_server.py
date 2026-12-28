"""End-to-end voice chat demo: local Zipformer streaming ASR (CPU) -> DeepSeek
Flash LLM -> local MOSS-TTS-Nano streaming TTS (CPU), with per-stage timing.

Browser -> WebSocket (http://127.0.0.1:8772/):
  * binary frames: 16 kHz mono int16 PCM chunks of the user's speech
  * {"type": "start_turn"}      start a fresh streaming ASR turn
  * {"type": "end_turn"}        end of user speech -> flush ASR, call LLM, stream TTS
  * {"type": "reset_history"}   clear the LLM conversation history
  * {"type": "stop"}            stop the current turn

Server -> browser:
  hello, turn_started, asr_partial, asr_final, llm_delta, tts_start, tts_audio,
  turn_done (with per-stage timing breakdown), error.

Latency breakdown (all server-side, measured from end_turn):
  asr_final_ms              end_turn -> final transcript (stream flush)
  llm_ttft_ms               LLM request -> first content delta
  llm_first_segment_ms      LLM request -> first TTS-triggering text segment
  tts_startup_ms            TTS trigger -> backend stream start
  tts_first_chunk_ms        backend stream start -> first PCM chunk
  server_e2e_first_audio_ms end_turn -> first assistant PCM chunk sent
The browser also measures voice-end -> first audible assistant audio (including
the 0.8 s silence endpointing wait and speaker outputLatency).

Usage:
  python tools/voice_chat_demo_server.py                 # http://127.0.0.1:8772/
  python tools/voice_chat_demo_server.py --llm-model deepseek-flash --moss-voice Junhao
  python tools/voice_chat_demo_server.py --config delaybench.toml
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402
from moss_tts_backend import MossTTSBackend, find_moss_model_dir  # noqa: E402
from run_oss_bench import build_recognizer, load_models  # noqa: E402
from websockets.asyncio.client import connect as ws_connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.http11 import Response  # noqa: E402

from delaybench.accuracy import normalize_chars  # noqa: E402
from delaybench.adapters.asr import DeepSeekASR  # noqa: E402
from delaybench.adapters.tts import _ws_url as deepseek_tts_ws_url  # noqa: E402
from delaybench.config import load_config  # noqa: E402

SAMPLE_RATE = 16000
PAGE = TOOLS / "voice_chat_demo.html"
FAVICON = ROOT / "assets" / "favicon.svg"
DEFAULT_ASR = "zipformer-multilingual-2025-02-10"
DEFAULT_LLM = "deepseek-flash"
DEFAULT_MOSS_DIR = Path.home() / ".cache" / "delaybench" / "models" / "moss-tts-nano"
SYSTEM_PROMPT = (
    "你是一个语音助手，正在和用户进行语音对话。"
    "请用自然口语简洁回答，通常一到两句话，不超过 50 个字。"
    "不要使用列表、markdown、表情符号或括号注释，只输出可以直接念出来的话。"
)

def pcm16_to_wav(raw: bytes, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(raw)
    return buf.getvalue()


class PcmSilenceTrimmer:
    """Compress long silences in streaming int16 mono PCM without buffering delay.

    MOSS-TTS-Nano occasionally emits 0.4–3 s pauses inside short replies and
    multi-second trailing silence; played verbatim this sounds choppy/stalled.
    Frames below ``threshold`` RMS are treated as silence: leading silence is
    dropped, silence after speech starts is forwarded immediately only up to
    ``max_pause_ms`` (extra silence is dropped until the next voiced frame, so
    internal pauses and trailing silence are capped at ~250 ms). Voiced frames
    pass through untouched and audio is never held back, so playback stays fed.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        threshold: float = 0.004,
        max_pause_ms: int = 250,
        frame_ms: int = 10,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.frame_samples = max(1, int(sample_rate * frame_ms / 1000))
        self.frame_bytes = self.frame_samples * 2
        self.max_pause_bytes = int(sample_rate * max_pause_ms / 1000) * 2
        self.carry = bytearray()
        self.started = False
        self.silence_sent = 0
        self.raw_bytes = 0
        self.out_bytes = 0

    def _classify(self, frame_bytes: bytes) -> bool:
        arr = np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(arr * arr))) >= self.threshold

    def _handle_frame(self, frame: bytes, out: bytearray) -> None:
        if self._classify(frame):
            self.started = True
            self.silence_sent = 0
            out.extend(frame)
            return
        if not self.started:
            return  # drop leading silence
        if self.silence_sent < self.max_pause_bytes:
            take = min(len(frame), self.max_pause_bytes - self.silence_sent)
            out.extend(frame[:take])
            self.silence_sent += take

    def process(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        self.raw_bytes += len(pcm)
        data = bytes(self.carry) + pcm if self.carry else pcm
        n = (len(data) // self.frame_bytes) * self.frame_bytes
        out = bytearray()
        for off in range(0, n, self.frame_bytes):
            self._handle_frame(data[off:off + self.frame_bytes], out)
        self.carry = bytearray(data[n:])
        self.out_bytes += len(out)
        return bytes(out)

    def flush(self) -> bytes:
        out = bytearray()
        if self.carry:
            tail = bytes(self.carry) + b"\x00" * (self.frame_bytes - len(self.carry))
            self._handle_frame(tail, out)
            if out and len(out) > len(self.carry):
                # voiced tail: trim the zero padding we added for classification
                out = out[:len(self.carry)]
        self.carry.clear()
        self.out_bytes += len(out)
        return bytes(out)


class RecognizerPool:
    def __init__(self) -> None:
        self._manifest = {m["id"]: m for m in load_models()}
        self._cache: dict[tuple[str, int], object] = {}
        self._lock = asyncio.Lock()

    async def get(self, model_id: str, threads: int):
        key = (model_id, threads)
        if key in self._cache:
            return self._cache[key]
        model = self._manifest.get(model_id)
        if model is None:
            raise ValueError(f"unknown ASR model id: {model_id}")
        base = ROOT / model["dir"]
        for k in ("tokens", "encoder", "decoder", "joiner", "model"):
            name = model.get(k)
            if name is not None and not (base / name).exists():
                raise ValueError(f"model files not downloaded: {model_id}")
        async with self._lock:
            if key not in self._cache:
                self._cache[key] = await asyncio.to_thread(build_recognizer, model, threads, "cpu")
        return self._cache[key]


class TTSService:
    def __init__(self, model_dir: Path, voice: str | None, threads: int) -> None:
        self.backend: MossTTSBackend | None = None
        self.error: str | None = None
        self.sample_rate = 48000
        try:
            found = find_moss_model_dir(model_dir)
            target = found if found is not None else model_dir
            self.backend = MossTTSBackend(target, num_threads=threads, voice=voice)
            self.sample_rate = int(self.backend.sample_rate)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.backend = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def preload(self) -> float:
        t0 = time.perf_counter()
        if self.backend is not None:
            self.backend.ensure_loaded()
        return time.perf_counter() - t0


class ChatSession:
    def __init__(
        self,
        ws,
        pool,
        tts,
        args,
        config,
        http_client: httpx.AsyncClient,
        deepseek_asr: DeepSeekASR | None = None,
    ) -> None:
        self.ws = ws
        self.pool = pool
        self.tts = tts
        self.args = args
        self.config = config
        self.http = http_client
        self.ds_asr = deepseek_asr
        self.history: list[dict] = []
        self.rec = None
        self.stream = None
        self.listening = False
        self.last_text = ""
        self.asr_provider = "local"   # local | deepseek
        self.tts_provider = "moss"    # moss | deepseek
        self.audio_buf = bytearray()
        self.last_asr_api_ms: float | None = None
        self.turn_task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self.speculate_enabled = False
        self.spec: dict | None = None
        self.spec_timer: asyncio.Task | None = None
        self.last_partial = ""
        self.end_silence_ms = 0
        self.spec_requests = 0

    async def send(self, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        async with self._send_lock:
            await self.ws.send(data)

    async def start_turn(self, asr_provider: str = "local", speculate: bool = False) -> None:
        self.cancel_speculation()
        self.speculate_enabled = bool(speculate) and asr_provider == "local"
        self.last_partial = ""
        self.end_silence_ms = 0
        self.spec_requests = 0
        self.asr_provider = asr_provider
        self.last_asr_api_ms = None
        self.last_text = ""
        self.audio_buf = bytearray()
        self.rec = None
        self.stream = None
        if asr_provider == "deepseek":
            self.listening = True
            return
        rec = await self.pool.get(self.args.model, self.args.threads)
        self.rec = rec
        self.stream = rec.create_stream()
        self.listening = True

    def feed(self, pcm: bytes) -> dict | None:
        if self.asr_provider == "deepseek":
            self.audio_buf.extend(pcm)
            return None
        if self.stream is None or self.rec is None:
            return None
        if len(pcm) % 2:
            pcm = pcm[:-1]
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size == 0:
            return None
        self.stream.accept_waveform(SAMPLE_RATE, samples)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = self.rec.get_result(self.stream)
        if text != self.last_text:
            self.last_text = text
            return {"type": "asr_partial", "text": text}
        return None

    async def finish_asr(self) -> str:
        if self.asr_provider == "deepseek":
            self.listening = False
            raw = bytes(self.audio_buf)
            self.audio_buf = bytearray()
            self.stream = None
            if len(raw) < 3200:  # < 100 ms of audio
                return ""
            if self.ds_asr is None:
                raise RuntimeError("DeepSeek ASR 不可用（未配置 DEEPSEEK_API_KEY）")
            res = await self.ds_asr.transcribe(pcm16_to_wav(raw, SAMPLE_RATE))
            self.last_asr_api_ms = res.latency_ms
            return res.text
        rec, stream = self.rec, self.stream
        self.listening = False
        self.stream = None
        self.rec = None
        if rec is None or stream is None:
            return ""
        # Streaming Zipformer needs ~0.8 s of trailing silence to emit the final
        # tokens. The browser reports how much silence it already sent; top up here
        # so smart endpointing (shorter silence) does not truncate the last words.
        extra_ms = max(0, 800 - max(0, int(self.end_silence_ms)))
        zeros = np.zeros(SAMPLE_RATE // 10, dtype=np.float32)
        for _ in range(int(math.ceil(extra_ms / 100.0))):
            stream.accept_waveform(SAMPLE_RATE, zeros)
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        return rec.get_result(stream)

    def cancel_turn(self) -> None:
        self.listening = False
        self.stream = None
        self.rec = None
        self.audio_buf = bytearray()
        self.cancel_speculation()

    def cancel_speculation(self) -> dict | None:
        if self.spec_timer is not None and not self.spec_timer.done():
            self.spec_timer.cancel()
        self.spec_timer = None
        spec = self.spec
        self.spec = None
        if spec is not None:
            task = spec.get("task")
            if task is not None and not task.done():
                task.cancel()
        return spec

    def take_speculation(self) -> dict | None:
        """Stop the speculation timer and hand the in-flight speculation to the turn."""
        if self.spec_timer is not None and not self.spec_timer.done():
            self.spec_timer.cancel()
        self.spec_timer = None
        spec = self.spec
        self.spec = None
        return spec

    def on_partial(self, text: str) -> None:
        self.last_partial = text or ""

    def start_speculation(self, text: str) -> None:
        """Start (or replace) a speculative LLM request for the current partial text."""
        if not self.speculate_enabled or not self.config.api_key:
            return
        text = (text or "").strip()
        if len(normalize_chars(text)) < 2:
            return
        cur = self.spec
        if cur is not None and cur["text"] == text:
            return
        if cur is not None:
            task = cur.get("task")
            if task is not None and not task.done():
                task.cancel()
        url, headers, body = build_llm_request(self, text)
        state = new_llm_state()
        task = asyncio.create_task(stream_llm(self, url, headers, body, state))
        self.spec_requests += 1
        self.spec = {"text": text, "norm": normalize_chars(text), "state": state, "task": task}


async def tts_consumer(session: ChatSession, queue: asyncio.Queue, state: dict) -> None:
    backend = session.tts.backend
    if backend is None:
        while await queue.get() is not None:
            pass
        return
    while True:
        text = await queue.get()
        if text is None:
            return
        try:
            async for kind, payload in backend.stream(text, session.args.moss_voice):
                now = time.perf_counter()
                if kind == "start":
                    state["sample_rate"] = int(payload.get("sample_rate") or session.tts.sample_rate)
                    trimmer = PcmSilenceTrimmer(state["sample_rate"])
                    state["trimmer"] = trimmer
                    if state["t_tts_start"] is None:
                        state["t_tts_start"] = now
                        await session.send(
                            {
                                "type": "tts_start",
                                "sample_rate": state["sample_rate"],
                                "voice": payload.get("voice"),
                            }
                        )
                elif kind == "audio":
                    trimmer = state.get("trimmer")
                    trimmed = trimmer.process(payload) if trimmer is not None else payload
                    if trimmer is not None:
                        state["raw_bytes"] = trimmer.raw_bytes
                    if trimmed:
                        if state["t_first_audio"] is None:
                            state["t_first_audio"] = now
                        state["bytes"] += len(trimmed)
                        await session.send(
                            {"type": "tts_audio", "pcm_b64": base64.b64encode(trimmed).decode("ascii")}
                        )
                elif kind == "done":
                    trimmer = state.get("trimmer")
                    if trimmer is not None:
                        tail = trimmer.flush()
                        state["raw_bytes"] = trimmer.raw_bytes
                        if tail:
                            state["bytes"] += len(tail)
                            await session.send(
                                {"type": "tts_audio", "pcm_b64": base64.b64encode(tail).decode("ascii")}
                            )
                    state["segments"] += 1
                    state["last_meta"] = payload
        except ConnectionClosed:
            raise
        except Exception as exc:  # noqa: BLE001
            state["error"] = f"TTS 合成失败: {exc}"
            try:
                await session.send({"type": "error", "message": state["error"]})
            except Exception:  # noqa: BLE001
                pass


async def deepseek_tts_stream(session: ChatSession, text: str, tts_state: dict) -> None:
    base = (session.args.llm_base_url or session.config.base_url or "https://api.deepseek.com").rstrip("/")
    voice = session.args.deepseek_voice
    url = deepseek_tts_ws_url(base, voice)
    try:
        async with ws_connect(
            url,
            additional_headers={"Authorization": f"Bearer {session.config.api_key}"},
            open_timeout=20,
            max_size=None,
            ping_interval=25,
            ping_timeout=25,
            proxy=None,
        ) as ws:
            now = time.perf_counter()
            tts_state["t_tts_start"] = now
            tts_state["sample_rate"] = 24000
            await session.send({"type": "tts_start", "sample_rate": 24000, "voice": voice})
            await ws.send(json.dumps({"event": "text", "text": text}))
            await ws.send(json.dumps({"event": "finish_text"}))
            finish = None
            trimmer = PcmSilenceTrimmer(24000)
            tts_state["trimmer"] = trimmer
            async for msg in ws:
                now = time.perf_counter()
                if isinstance(msg, (bytes, bytearray)):
                    trimmed = trimmer.process(bytes(msg))
                    tts_state["raw_bytes"] = trimmer.raw_bytes
                    if trimmed:
                        if tts_state["t_first_audio"] is None:
                            tts_state["t_first_audio"] = now
                        tts_state["bytes"] += len(trimmed)
                        await session.send(
                            {"type": "tts_audio", "pcm_b64": base64.b64encode(trimmed).decode("ascii")}
                        )
                else:
                    try:
                        ev = json.loads(msg)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(ev, dict) and ev.get("event") == "finish":
                        finish = ev
                        break
            tail = trimmer.flush()
            tts_state["raw_bytes"] = trimmer.raw_bytes
            if tail:
                tts_state["bytes"] += len(tail)
                await session.send({"type": "tts_audio", "pcm_b64": base64.b64encode(tail).decode("ascii")})
            if finish is None:
                raise RuntimeError("连接在 finish 事件前关闭")
            if finish.get("code") not in (None, "success"):
                raise RuntimeError(f"{finish.get('code')}: {str(finish.get('message', ''))[:160]}")
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        tts_state["error"] = f"DeepSeek TTS 合成失败: {exc}"
        await session.send({"type": "error", "message": tts_state["error"]})


def new_llm_state() -> dict:
    return {
        "t_start": time.perf_counter(),
        "ttft_ms": None,
        "answer": "",
        "error": None,
        "t_end": None,
        "events": asyncio.Queue(),
        "done": False,
    }


def build_llm_request(session: "ChatSession", user_text: str):
    args, config = session.args, session.config
    messages = [{"role": "system", "content": args.system_prompt}]
    if args.history_turns > 0:
        messages += session.history[-2 * args.history_turns:]
    messages.append({"role": "user", "content": user_text})
    base = (args.llm_base_url or config.base_url or "https://api.deepseek.com").rstrip("/")
    url = base + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"}
    body = {
        "model": args.llm_model,
        "messages": messages,
        "stream": True,
        "max_tokens": args.llm_max_tokens,
        "temperature": args.llm_temperature,
    }
    if args.llm_thinking == "disabled":
        body["thinking"] = {"type": "disabled"}
    return url, headers, body


async def stream_llm(session: "ChatSession", url: str, headers: dict, body: dict, state: dict) -> None:
    """Run one streaming Chat Completions request, emitting events into state['events']."""
    state["t_start"] = time.perf_counter()
    events = state["events"]
    try:
        async with session.http.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", "replace")[:300]
                raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if not piece:
                    continue
                if state["ttft_ms"] is None:
                    state["ttft_ms"] = round((time.perf_counter() - state["t_start"]) * 1000, 1)
                state["answer"] += piece
                await events.put(("delta", piece))
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        state["error"] = str(exc)
        await events.put(("error", str(exc)))
    finally:
        state["done"] = True
        state["t_end"] = time.perf_counter()
        await events.put(("done", None))


async def handle_turn(session: ChatSession, t_end: float) -> None:
    args, config = session.args, session.config
    base_timings = {
        "asr_provider": session.asr_provider,
        "tts_provider": session.tts_provider,
        "speculation": "off",
    }
    timings: dict = dict(base_timings)
    t_end = t_end or time.perf_counter()
    try:
        final_text = await session.finish_asr()
    except Exception as exc:  # noqa: BLE001
        session.cancel_turn()
        await session.send({"type": "error", "message": f"ASR 识别失败: {exc}"})
        await session.send({"type": "turn_done", "answer": "", "timings": {**base_timings, "error": str(exc)}})
        return
    spec = session.take_speculation()
    n_spec = session.spec_requests
    timings["spec_requests"] = n_spec
    t_asr_done = time.perf_counter()
    timings["asr_final_ms"] = round((t_asr_done - t_end) * 1000, 1)
    if session.last_asr_api_ms is not None:
        timings["asr_api_ms"] = session.last_asr_api_ms
    await session.send(
        {
            "type": "asr_final",
            "text": final_text,
            "asr_final_ms": timings["asr_final_ms"],
            "asr_provider": session.asr_provider,
        }
    )

    def drop_spec():
        if spec is not None:
            task = spec.get("task")
            if task is not None and not task.done():
                task.cancel()

    if not final_text.strip():
        drop_spec()
        timings["skipped"] = True
        timings["reason"] = "未识别到语音内容"
        await session.send({"type": "turn_done", "answer": "", "timings": timings})
        return
    if not config.api_key:
        drop_spec()
        msg = f"未配置 DEEPSEEK_API_KEY，无法调用 {args.llm_model}（在 delaybench.toml 或环境变量中设置）"
        await session.send({"type": "error", "message": msg})
        timings["error"] = msg
        await session.send({"type": "turn_done", "answer": "", "timings": timings})
        return
    if session.tts_provider == "moss" and session.tts.backend is None:
        drop_spec()
        msg = f"MOSS-TTS-Nano 不可用：{session.tts.error}"
        await session.send({"type": "error", "message": msg})
        timings["error"] = msg
        await session.send({"type": "turn_done", "answer": "", "timings": timings})
        return

    # Adopt an in-flight speculative LLM request when its partial equals the final transcript.
    submission = final_text.strip()
    llm_state: dict | None = None
    llm_task: asyncio.Task | None = None
    if spec is not None:
        spec_state = spec["state"]
        if spec_state["error"] is None and normalize_chars(submission) == spec["norm"]:
            llm_state = spec_state
            llm_task = spec["task"]
            timings["speculation"] = "hit"
            t_req0 = llm_state["t_start"]
            timings["spec_overlap_ms"] = round((t_end - t_req0) * 1000, 1)
        else:
            drop_spec()
            timings["speculation"] = "miss"
    if llm_state is None:
        url, headers, body = build_llm_request(session, submission)
        llm_state = new_llm_state()
        llm_task = asyncio.create_task(stream_llm(session, url, headers, body, llm_state))
    t_llm0 = llm_state["t_start"]

    tts_state = {
        "t_tts_start": None,
        "t_first_audio": None,
        "trigger_t": None,
        "bytes": 0,
        "segments": 0,
        "error": None,
        "last_meta": None,
        "sample_rate": session.tts.sample_rate if session.tts_provider == "moss" else 24000,
    }
    queue: asyncio.Queue = asyncio.Queue()
    consumer: asyncio.Task | None = None
    if session.tts_provider == "moss":
        consumer = asyncio.create_task(tts_consumer(session, queue, tts_state))
    answer = ""
    llm_error: str | None = None
    try:
        while True:
            kind, payload = await llm_state["events"].get()
            if kind == "delta":
                answer += payload
                await session.send({"type": "llm_delta", "text": answer})
            elif kind == "error":
                llm_error = str(payload)
                await session.send({"type": "error", "message": f"LLM 调用失败: {payload}"})
            elif kind == "done":
                break
        timings["llm_ttft_ms"] = llm_state["ttft_ms"]
        timings["llm_total_ms"] = round(((llm_state["t_end"] or time.perf_counter()) - t_llm0) * 1000, 1)
        if llm_state["ttft_ms"] is not None:
            first_token_t = t_llm0 + llm_state["ttft_ms"] / 1000.0
            timings["llm_first_token_after_endturn_ms"] = round(max(0.0, (first_token_t - t_end) * 1000), 1)
        # TTS synthesizes the complete answer in ONE stream call: avoids gaps and
        # prosody resets between separate per-segment MOSS streams.
        trigger_t = time.perf_counter()
        tts_state["trigger_t"] = trigger_t
        timings["llm_first_segment_ms"] = round((trigger_t - t_llm0) * 1000, 1)
        answer_text = answer.strip()
        if answer_text and not llm_error:
            if session.tts_provider == "moss":
                await queue.put(answer_text)
            else:
                await deepseek_tts_stream(session, answer_text, tts_state)
        if consumer is not None:
            queue.put_nowait(None)
            try:
                await consumer
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                timings["tts_error"] = str(exc)
    finally:
        if llm_task is not None and not llm_task.done():
            llm_task.cancel()
        if consumer is not None and not consumer.done():
            consumer.cancel()

    t_done = time.perf_counter()
    trigger_t = tts_state["trigger_t"]
    t_start = tts_state["t_tts_start"]
    if trigger_t is not None and t_start is not None:
        timings["tts_startup_ms"] = round((t_start - trigger_t) * 1000, 1)
        timings["tts_connect_ms"] = timings["tts_startup_ms"]
        timings["tts_total_ms"] = round((t_done - t_start) * 1000, 1)
        if tts_state["t_first_audio"] is not None:
            timings["tts_first_chunk_ms"] = round((tts_state["t_first_audio"] - t_start) * 1000, 1)
            timings["server_e2e_first_audio_ms"] = round(
                (tts_state["t_first_audio"] - t_end) * 1000, 1
            )
    if tts_state["bytes"]:
        sr = tts_state["sample_rate"] or 48000
        audio_ms = tts_state["bytes"] / 2 / sr * 1000
        timings["tts_audio_ms"] = round(audio_ms, 1)
        raw_bytes = tts_state.get("raw_bytes") or tts_state["bytes"]
        timings["tts_raw_audio_ms"] = round(raw_bytes / 2 / sr * 1000, 1)
        timings["tts_silence_trimmed_ms"] = round(max(0.0, (raw_bytes - tts_state["bytes"]) / 2 / sr * 1000), 1)
        if audio_ms > 0 and timings.get("tts_total_ms") is not None:
            timings["tts_rtf"] = round(timings["tts_total_ms"] / audio_ms, 2)
    timings["server_total_ms"] = round((t_done - t_end) * 1000, 1)
    if tts_state.get("error"):
        timings["tts_error"] = tts_state["error"]
    if answer.strip() and not llm_error:
        session.history.append({"role": "user", "content": submission})
        session.history.append({"role": "assistant", "content": answer.strip()})
        keep = 2 * max(0, args.history_turns)
        session.history = session.history[-keep:] if keep else []
    await session.send(
        {
            "type": "turn_done",
            "answer": answer,
            "timings": timings,
            "error": llm_error,
        }
    )


def make_handler(
    pool: RecognizerPool,
    tts: TTSService,
    args,
    config,
    http_client: httpx.AsyncClient,
    deepseek_asr: DeepSeekASR | None = None,
):
    async def handler(ws) -> None:
        session = ChatSession(ws, pool, tts, args, config, http_client, deepseek_asr)
        llm_reason = None
        if not config.api_key:
            llm_reason = "未配置 DEEPSEEK_API_KEY（delaybench.toml / 环境变量 / --config）"
        moss_voice = args.moss_voice or (tts.backend.default_voice if tts.backend else None)
        await session.send(
            {
                "type": "hello",
                "asr": {"model": args.model, "threads": args.threads},
                "asr_providers": {
                    "local": {
                        "available": True,
                        "label": f"本地 Zipformer 流式（{args.model}，CPU {args.threads} 线程）",
                    },
                    "deepseek": {
                        "available": bool(config.api_key),
                        "label": "DeepSeek ASR（云端一次性上传）",
                        "reason": llm_reason,
                    },
                },
                "llm": {
                    "model": args.llm_model,
                    "available": bool(config.api_key),
                    "reason": llm_reason,
                    "thinking": args.llm_thinking,
                    "credential_source": config.source,
                },
                "tts": {
                    "available": tts.backend is not None,
                    "error": tts.error,
                    "voice": moss_voice,
                    "sample_rate": tts.sample_rate,
                    "threads": args.moss_threads,
                },
                "tts_providers": {
                    "moss": {
                        "available": tts.backend is not None,
                        "label": f"MOSS-TTS-Nano 本地流式（{moss_voice}，CPU {args.moss_threads} 线程）",
                        "error": tts.error,
                    },
                    "deepseek": {
                        "available": bool(config.api_key),
                        "label": f"DeepSeek TTS 云端流式（音色 {args.deepseek_voice}）",
                        "reason": llm_reason,
                    },
                },
            }
        )
        try:
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    if session.listening:
                        try:
                            msg = await asyncio.to_thread(session.feed, bytes(raw))
                        except Exception as exc:  # noqa: BLE001
                            await session.send({"type": "error", "message": f"识别出错: {exc}"})
                            continue
                        if msg is not None:
                            await session.send(msg)
                            if msg.get("type") == "asr_partial":
                                session.on_partial(msg.get("text") or "")
                    continue
                try:
                    cmd = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                kind = cmd.get("type")
                if kind == "start_turn":
                    busy = session.turn_task is not None and not session.turn_task.done()
                    if busy:
                        continue
                    asr_provider = str(cmd.get("asr_provider") or "local")
                    tts_provider = str(cmd.get("tts_provider") or "moss")
                    if asr_provider not in ("local", "deepseek"):
                        asr_provider = "local"
                    if tts_provider not in ("moss", "deepseek"):
                        tts_provider = "moss"
                    if (asr_provider == "deepseek" or tts_provider == "deepseek") and not config.api_key:
                        await session.send({"type": "error", "message": "DeepSeek ASR / TTS 需要配置 DEEPSEEK_API_KEY"})
                        continue
                    if tts_provider == "moss" and tts.backend is None:
                        await session.send({"type": "error", "message": f"MOSS-TTS-Nano 不可用: {tts.error}"})
                        continue
                    speculate = bool(cmd.get("speculate"))
                    try:
                        await session.start_turn(asr_provider, speculate=speculate)
                    except Exception as exc:  # noqa: BLE001
                        await session.send({"type": "error", "message": f"ASR 模型不可用: {exc}"})
                        continue
                    session.tts_provider = tts_provider
                    await session.send(
                        {
                            "type": "turn_started",
                            "model": args.model,
                            "asr_provider": asr_provider,
                            "tts_provider": tts_provider,
                        }
                    )
                elif kind == "speculate":
                    if session.listening:
                        session.start_speculation(str(cmd.get("text") or ""))
                elif kind == "end_turn":
                    if not session.listening:
                        continue
                    busy = session.turn_task is not None and not session.turn_task.done()
                    if busy:
                        continue
                    try:
                        session.end_silence_ms = int(cmd.get("silence_ms") or 0)
                    except (TypeError, ValueError):
                        session.end_silence_ms = 0
                    session.listening = False
                    session.turn_task = asyncio.create_task(handle_turn(session, time.perf_counter()))
                elif kind == "stop":
                    session.listening = False
                    session.stream = None
                    session.cancel_speculation()
                    if session.turn_task is not None and not session.turn_task.done():
                        session.turn_task.cancel()
                elif kind == "reset_history":
                    session.history.clear()
        except ConnectionClosed:
            pass
        finally:
            session.listening = False
            session.cancel_speculation()
            if session.turn_task is not None and not session.turn_task.done():
                session.turn_task.cancel()

    return handler


def process_request(connection, request) -> Response | None:
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return None
    path = request.path.split("?", 1)[0]
    if path in ("/", "/index.html", "/voice_chat_demo.html"):
        try:
            body = PAGE.read_bytes()
        except OSError:
            return Response(500, "Internal Server Error", Headers({"Content-Type": "text/plain"}), b"voice_chat_demo.html missing")
        return Response(200, "OK", Headers({"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}), body)
    if path == "/favicon.ico" and FAVICON.exists():
        return Response(200, "OK", Headers({"Content-Type": "image/svg+xml", "Cache-Control": "no-store"}), FAVICON.read_bytes())
    return Response(404, "Not Found", Headers({"Content-Type": "text/plain"}), b"not found")


async def run(args: argparse.Namespace) -> None:
    config = load_config(args.config, project_root=ROOT)
    pool = RecognizerPool()
    print(f"ASR model: {args.model} ({args.threads} threads)", flush=True)
    t0 = time.perf_counter()
    try:
        await pool.get(args.model, args.threads)
        print(f"ASR preloaded in {time.perf_counter() - t0:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"ASR preload failed: {exc}", flush=True)
    tts = TTSService(args.moss_model_dir, args.moss_voice, args.moss_threads)
    if tts.backend is None:
        print(f"TTS unavailable: {tts.error}", flush=True)
    else:
        print(f"TTS voice: {args.moss_voice or tts.backend.default_voice}, {args.moss_threads} threads; preloading...", flush=True)
        t0 = time.perf_counter()
        try:
            await asyncio.to_thread(tts.preload)
            print(f"TTS preloaded in {time.perf_counter() - t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            tts.error = f"preload failed: {exc}"
            tts.backend = None
            print(f"TTS preload failed: {exc}", flush=True)
    if config.api_key:
        print(f"LLM: {args.llm_model} (key source: {config.source or 'config'})", flush=True)
    else:
        print(f"LLM: {args.llm_model} — NO API KEY (set DEEPSEEK_API_KEY or delaybench.toml)", flush=True)
    print(f"Voice chat demo: http://{args.host}:{args.port}/", flush=True)
    # trust_env=False: ignore Windows system/env proxies that break direct connections here
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(args.llm_timeout, connect=10.0), trust_env=False)
    base = (args.llm_base_url or config.base_url or "https://api.deepseek.com").rstrip("/")
    deepseek_asr = (
        DeepSeekASR(config.api_key, base_url=base, timeout_s=args.llm_timeout, client=http_client)
        if config.api_key
        else None
    )
    handler = make_handler(pool, tts, args, config, http_client, deepseek_asr)
    try:
        async with serve(handler, args.host, args.port, process_request=process_request, max_size=None, ping_interval=None):
            await asyncio.Future()
    finally:
        await http_client.aclose()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--model", default=DEFAULT_ASR, help="local streaming Zipformer model id")
    ap.add_argument("--threads", type=int, default=4, help="ASR threads")
    ap.add_argument("--llm-model", default=DEFAULT_LLM)
    ap.add_argument("--llm-base-url", default=None)
    ap.add_argument("--llm-max-tokens", type=int, default=160)
    ap.add_argument("--llm-temperature", type=float, default=0.7)
    ap.add_argument("--llm-timeout", type=float, default=60.0)
    ap.add_argument("--llm-thinking", choices=["disabled", "enabled"], default="disabled")
    ap.add_argument("--history-turns", type=int, default=4)
    ap.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    ap.add_argument("--moss-model-dir", default=str(DEFAULT_MOSS_DIR))
    ap.add_argument("--moss-voice", default=None)
    ap.add_argument("--moss-threads", type=int, default=4)
    ap.add_argument("--deepseek-voice", default="stella")
    ap.add_argument("--config", default=None, help="delaybench.toml / .env path")
    args = ap.parse_args()
    args.moss_model_dir = Path(args.moss_model_dir).expanduser()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
