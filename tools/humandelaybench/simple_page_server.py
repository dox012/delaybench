"""Minimal stdlib HTTP server for standalone single-page browser demos.

Used by ``reaction_demo_server.py`` and ``human_tts_demo_server.py`` so those
demos run without third-party dependencies and without the sherpa-onnx stack.
"""

from __future__ import annotations

import argparse
import http.server
import json
import sys
from pathlib import Path
from typing import Callable


def serve(
    page: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    json_routes: dict[str, Callable[[], dict]] | None = None,
    favicon: Path | None = None,
    label: str = "demo",
    binary_routes: dict[str, Callable[[str], tuple[bytes, str] | None]] | None = None,
    post_routes: dict[str, Callable[[dict], dict]] | None = None,
) -> int:
    routes = json_routes or {}
    bin_routes = binary_routes or {}
    posts = post_routes or {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # keep console quiet
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/" + page.name):
                try:
                    body = page.read_bytes()
                except OSError:
                    self._send(500, f"{page.name} is missing".encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send(200, body, "text/html; charset=utf-8")
                return
            if path in routes:
                try:
                    payload = json.dumps(routes[path](), ensure_ascii=False).encode("utf-8")
                except Exception as exc:  # noqa: BLE001
                    payload = json.dumps({"error": str(exc)}).encode("utf-8")
                    self._send(500, payload, "application/json; charset=utf-8")
                    return
                self._send(200, payload, "application/json; charset=utf-8")
                return
            for prefix, fn in bin_routes.items():
                if path.startswith(prefix):
                    try:
                        result = fn(path)
                    except Exception:  # noqa: BLE001
                        result = None
                    if result is None:
                        self._send(404, b"not found", "text/plain; charset=utf-8")
                    else:
                        body, ctype = result
                        self._send(200, body, ctype)
                    return
            if path == "/favicon.ico" and favicon is not None and favicon.exists():
                self._send(200, favicon.read_bytes(), "image/svg+xml")
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in posts:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > 20_000_000:
                self._send(400, b'{"ok": false, "error": "bad content length"}', "application/json; charset=utf-8")
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:  # noqa: BLE001
                self._send(400, b'{"ok": false, "error": "bad json"}', "application/json; charset=utf-8")
                return
            try:
                result = posts[path](payload if isinstance(payload, dict) else {})
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(500, body, "application/json; charset=utf-8")

    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer((host, port), Handler) as httpd:
        print(f"{label}: http://{host}:{port}/", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("", flush=True)
    return 0


def run_cli(
    description: str,
    page: Path,
    default_port: int,
    json_routes=None,
    label: str = "demo",
    binary_routes=None,
    post_routes=None,
) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=default_port)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return serve(
        page=page,
        host=args.host,
        port=args.port,
        json_routes=json_routes,
        favicon=root / "assets" / "favicon.svg",
        label=label,
        binary_routes=binary_routes,
        post_routes=post_routes,
    )
