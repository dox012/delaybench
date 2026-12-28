"""Standalone human ASR latency demo (listen-and-repeat / shadowing).

Serves tools/human_asr_demo.html on http://127.0.0.1:8770/ (stdlib HTTP only),
the ASR probe list at /api/probes (from probes/asr.toml), the probe WAVs at
/audio/asr/<name>, and POST /api/score which transcribes a recorded
repetition with a local sherpa-onnx streaming model and scores it with
delaybench.accuracy (CER for zh, WER for en).
"""

from __future__ import annotations

import base64
import sys
import threading
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from simple_page_server import run_cli  # noqa: E402

ASR_MANIFEST = ROOT / "probes" / "asr.toml"
ASR_AUDIO_DIR = ROOT / "probes" / "audio" / "asr"
SCORE_MODEL = "zipformer-multilingual-2025-02-10"
SAMPLE_RATE = 16000

_score_lock = threading.Lock()
_recognizer = None
_recognizer_error: str | None = None


def load_probes() -> dict:
    with ASR_MANIFEST.open("rb") as fh:
        data = tomllib.load(fh)
    defaults = data.get("defaults", {})
    probes = []
    for p in data.get("probe", []):
        audio = p.get("audio")
        if not audio or not p.get("expected"):
            continue
        if not (ASR_AUDIO_DIR / Path(audio).name).is_file():
            continue
        probes.append(
            {
                "id": p.get("id", ""),
                "category": p.get("category", ""),
                "language": p.get("language", defaults.get("language", "zh")),
                "expected": p["expected"],
                "audio_url": "/audio/asr/" + Path(audio).name,
            }
        )
    return {"source": "probes/asr.toml", "probes": probes}


def serve_audio(path: str) -> tuple[bytes, str] | None:
    name = path.rsplit("/", 1)[-1]
    if not name or not name.lower().endswith(".wav"):
        return None
    target = (ASR_AUDIO_DIR / Path(name).name).resolve()
    try:
        target.relative_to(ASR_AUDIO_DIR.resolve())
    except ValueError:
        return None
    if not target.is_file():
        return None
    return target.read_bytes(), "audio/wav"


def _get_recognizer():
    global _recognizer, _recognizer_error
    if _recognizer is not None:
        return _recognizer
    with _score_lock:
        if _recognizer is not None:
            return _recognizer
        try:
            from run_oss_bench import build_recognizer, load_models

            models = {m["id"]: m for m in load_models()}
            if SCORE_MODEL not in models:
                raise RuntimeError(f"scoring model missing from manifest: {SCORE_MODEL}")
            _recognizer = build_recognizer(models[SCORE_MODEL], 4, "cpu")
            _recognizer_error = None
        except Exception as exc:  # noqa: BLE001
            _recognizer_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(_recognizer_error) from exc
    return _recognizer


def preload_scorer() -> None:
    try:
        _get_recognizer()
    except Exception:  # noqa: BLE001
        pass


def score_recorded(payload: dict) -> dict:
    """Transcribe a 16 kHz mono int16 PCM recording and score it against expected text."""
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"numpy is required for scoring: {exc}") from exc

    expected = str(payload.get("expected") or "")
    language = str(payload.get("language") or "zh")
    raw_b64 = str(payload.get("pcm_b64") or "")
    if not raw_b64:
        return {"ok": False, "error": "empty audio"}
    recorded_ms = None
    try:
        raw = base64.b64decode(raw_b64, validate=False)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"bad audio encoding: {exc}"}
    if len(raw) < 2:
        return {"ok": False, "error": "audio too short"}
    if len(raw) % 2:
        raw = raw[:-1]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    # Streaming Zipformer needs trailing silence (bench uses 2.4 s) to flush the final tokens.
    samples = np.concatenate([samples, np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)])

    rec = _get_recognizer()
    with _score_lock:
        stream = rec.create_stream()
        for off in range(0, len(samples), 3200):
            stream.accept_waveform(SAMPLE_RATE, samples[off:off + 3200])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = rec.get_result(stream)

    from delaybench.accuracy import score

    result = score(expected, text, language)
    return {
        "ok": True,
        "text": text,
        "model": SCORE_MODEL,
        "exact": bool(result.get("exact_match")),
        **result,
    }


def main() -> int:
    threading.Thread(target=preload_scorer, daemon=True).start()
    return run_cli(
        "Human ASR latency test: listen to probe WAVs and repeat them aloud; "
        "latency is measured from the microphone and repetition is auto-scored by a local model.",
        page=TOOLS / "human_asr_demo.html",
        default_port=8770,
        json_routes={"/api/probes": load_probes},
        binary_routes={"/audio/asr/": serve_audio},
        post_routes={"/api/score": score_recorded},
        label="Human ASR demo",
    )


if __name__ == "__main__":
    raise SystemExit(main())
