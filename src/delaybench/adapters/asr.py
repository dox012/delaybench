"""DeepSeek one-shot speech-to-text adapter."""

from __future__ import annotations

import ssl
import time

import httpx

from .base import ASRResult, DelayBenchError


def _safe_error(text: str, limit: int = 200) -> str:
    return " ".join((text or "").split())[:limit]


class DeepSeekASR:
    """POST a WAV to DeepSeek /v1/tools/asr and return the full transcript."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://api.deepseek.com",
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ):
        if not api_key:
            raise DelayBenchError(
                "missing DEEPSEEK_API_KEY; set it in the environment before running ASR"
            )
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self.name = "deepseek:asr"

    @property
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            # Use the system trust store; some environments ship an outdated
            # certifi bundle that fails against DeepSeek's certificate chain.
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s),
                verify=ssl.create_default_context(),
            )
        return self._client

    async def transcribe(self, wav_bytes: bytes) -> ASRResult:
        if not wav_bytes:
            raise DelayBenchError("empty WAV input")
        t0 = time.perf_counter()
        try:
            resp = await self._http.post(
                f"{self.base_url}/v1/tools/asr",
                headers={"Authorization": f"Bearer {self._key}"},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            )
        except httpx.TimeoutException as exc:
            raise DelayBenchError(f"ASR timed out after {self.timeout_s:g}s") from exc
        except httpx.HTTPError as exc:
            raise DelayBenchError(f"ASR connection failed: {type(exc).__name__}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise DelayBenchError(
                f"ASR HTTP {resp.status_code}: {_safe_error(resp.text)}"
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise DelayBenchError("ASR returned non-JSON response") from exc
        text = str(payload.get("text") or "").strip()
        return ASRResult(text=text, latency_ms=round(latency_ms, 2))

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
