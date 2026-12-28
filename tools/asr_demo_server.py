"""Local DeepSeek ASR demo: browser WAV upload / microphone -> DeepSeek ASR.

Serves a single page at http://127.0.0.1:8767/ and a small JSON API:

  GET  /api/config                  provider status + probe list
  GET  /api/probe?id=PROBE_ID       probe WAV audio
  POST /api/transcribe              JSON {"probe_id": ...} or raw WAV bytes

The API key is read from the config file (see delaybench.config) or the
DEEPSEEK_API_KEY environment variable; it is never sent to the browser or
written to logs.

Usage:
  python tools/asr_demo_server.py
  python tools/asr_demo_server.py --port 8767 --config delaybench.toml
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from delaybench.accuracy import score  # noqa: E402
from delaybench.audio import wav_info  # noqa: E402
from delaybench.config import load_config  # noqa: E402
from delaybench.probes import load_asr_probes  # noqa: E402

PAGE = Path(__file__).resolve().parent / "asr_demo.html"
FAVICON = ROOT / "assets" / "favicon.svg"
AUDIO_DIR = ROOT / "probes" / "audio" / "asr"
DEFAULT_BASE = "https://api.deepseek.com"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class AsrDemoState:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout_s: float,
        probes_path: str | Path,
        audio_dir: str | Path,
        credential_source: str | None = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.audio_dir = Path(audio_dir)
        self.credential_source = credential_source
        self.probes = {p.id: p for p in load_asr_probes(probes_path)}
        self._probe_order = list(self.probes.values())
        self._probe_audio: dict[str, bytes] = {}
        self._probe_meta: dict[str, dict[str, Any]] = {}
        for probe in self._probe_order:
            path = self.audio_dir / probe.audio
            try:
                data = path.read_bytes()
                info = wav_info(data)
            except (OSError, ValueError):
                continue
            self._probe_audio[probe.id] = data
            self._probe_meta[probe.id] = info
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()
        if self.api_key:
            # The environment's certifi CA bundle may be outdated; use the
            # system trust store via the default SSL context.
            self._client = httpx.Client(
                timeout=httpx.Timeout(self.timeout_s),
                verify=ssl.create_default_context(),
            )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def config_payload(self) -> dict[str, Any]:
        probes = []
        for probe in self._probe_order:
            if probe.id not in self._probe_audio:
                continue
            meta = self._probe_meta[probe.id]
            probes.append(
                {
                    "id": probe.id,
                    "category": probe.category,
                    "language": probe.language,
                    "expected": probe.expected,
                    "audio_ms": meta["duration_ms"],
                    "url": f"/api/probe?id={probe.id}",
                }
            )
        return {
            "provider": "deepseek:asr",
            "label": "DeepSeek ASR（非流式，一次性返回完整转写）",
            "available": bool(self.api_key),
            "reason": "" if self.api_key else "missing DEEPSEEK_API_KEY",
            "credential_source": (
                "environment"
                if self.credential_source == "environment"
                else ("config file" if self.credential_source else None)
            ),
            "probes": probes,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }

    def probe_audio(self, probe_id: str) -> tuple[bytes | None, dict[str, Any] | None]:
        data = self._probe_audio.get(probe_id)
        if data is None:
            return None, None
        probe = self.probes[probe_id]
        meta = self._probe_meta[probe_id]
        return data, {
            "probe_id": probe.id,
            "expected": probe.expected,
            "language": probe.language,
            "category": probe.category,
            "audio_ms": meta["duration_ms"],
        }

    def transcribe(
        self, wav_bytes: bytes, *, probe_meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not self.api_key or self._client is None:
            raise RuntimeError("DeepSeek ASR is unavailable: missing DEEPSEEK_API_KEY")
        if not wav_bytes:
            raise ValueError("empty audio")
        try:
            info = wav_info(wav_bytes)
        except ValueError as exc:
            raise ValueError(f"invalid WAV audio: {exc}") from exc
        audio_ms = float(probe_meta["audio_ms"]) if probe_meta else float(info["duration_ms"])
        start = time.perf_counter()
        with self._lock:
            resp = self._client.post(
                f"{self.base_url}/v1/tools/asr",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code >= 400:
            body = " ".join((resp.text or "").split())[:300]
            raise RuntimeError(f"DeepSeek ASR HTTP {resp.status_code}: {body}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise RuntimeError("DeepSeek ASR returned non-JSON response") from exc
        text = str(payload.get("text") or "").strip()
        result: dict[str, Any] = {
            "ok": True,
            "provider": "deepseek:asr",
            "text": text,
            "latency_ms": latency_ms,
            "audio_ms": round(audio_ms, 2),
            "duration_ms": payload.get("duration_ms"),
            "request_id": payload.get("request_id"),
            "probe_id": probe_meta["probe_id"] if probe_meta else None,
            "expected": probe_meta["expected"] if probe_meta else None,
            "language": probe_meta["language"] if probe_meta else None,
        }
        if probe_meta:
            result["accuracy"] = score(
                probe_meta["expected"], text, probe_meta["language"]
            )
        return result


def make_handler(state: AsrDemoState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DelayBenchAsrDemo/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(
            self,
            status: int,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(
                status,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            if path in ("/", "/index.html", "/asr_demo.html"):
                try:
                    body = PAGE.read_bytes()
                except OSError:
                    self._send(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        b"tools/asr_demo.html is missing",
                        "text/plain; charset=utf-8",
                    )
                    return
                self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
                return
            if path == "/api/config":
                self._json(HTTPStatus.OK, state.config_payload())
                return
            if path == "/api/probe":
                query = parse_qs(parsed.query)
                probe_id = (query.get("id") or [""])[0]
                data, _meta = state.probe_audio(probe_id)
                if data is None:
                    self._json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "unknown probe id"})
                    return
                self._send(HTTPStatus.OK, data, "audio/wav")
                return
            if path == "/favicon.ico":
                if FAVICON.exists():
                    self._send(
                        HTTPStatus.OK,
                        FAVICON.read_bytes(),
                        "image/svg+xml",
                    )
                else:
                    self._send(HTTPStatus.NO_CONTENT, b"", "text/plain")
                return
            self._json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            if parsed.path != "/api/transcribe":
                self._json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "bad Content-Length"})
                return
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": f"audio must be 1..{MAX_UPLOAD_BYTES} bytes"},
                )
                return
            body = self.rfile.read(length)
            content_type = (self.headers.get("Content-Type") or "").lower()
            probe_meta = None
            try:
                if content_type.startswith("application/json"):
                    try:
                        cmd = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise ValueError(f"invalid JSON body: {exc}") from exc
                    probe_id = str(cmd.get("probe_id") or "")
                    wav_bytes, probe_meta = state.probe_audio(probe_id)
                    if wav_bytes is None:
                        raise ValueError(f"unknown probe id: {probe_id}")
                else:
                    wav_bytes = body
                result = state.transcribe(wav_bytes, probe_meta=probe_meta)
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001
                self._json(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": str(exc)[:400]})
                return
            self._json(HTTPStatus.OK, result)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--config",
        default=None,
        help="config file (TOML or .env) with DeepSeek credentials",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--probes", default=str(ROOT / "probes" / "asr.toml"))
    parser.add_argument("--audio-dir", default=str(AUDIO_DIR))
    args = parser.parse_args(argv)

    try:
        app_config = load_config(args.config, project_root=ROOT)
    except ValueError as exc:
        print(f"asr_demo: {exc}", file=sys.stderr)
        return 2
    base_url = args.base_url or app_config.base_url or DEFAULT_BASE
    state = AsrDemoState(
        api_key=app_config.api_key,
        base_url=base_url,
        timeout_s=args.timeout,
        probes_path=args.probes,
        audio_dir=args.audio_dir,
        credential_source=app_config.source,
    )
    if state.api_key:
        source = (
            "environment"
            if app_config.source == "environment"
            else f"config file: {app_config.source}"
        )
        print(f"DeepSeek credentials loaded from {source}", flush=True)
    else:
        print(
            "DEEPSEEK_API_KEY is not configured: the page will load but ASR is disabled.",
            flush=True,
        )
    print(
        f"deepseek:asr {'available' if state.api_key else 'unavailable'}; "
        f"{len(state._probe_audio)} probe audio files loaded",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"DeepSeek ASR demo: http://{args.host}:{args.port}/", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
