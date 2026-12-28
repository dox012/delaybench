"""Benchmark local open-source streaming ASR models on the DelayBench ASR probes.

Protocol (same for every model):
  * 16 kHz mono PCM WAV is replayed in real time in --chunk-ms chunks (default 100).
  * After the last speech chunk, trailing silence is sent in the same paced
    chunks (--tail-silence-ms, default 2400) so the model can flush its lookahead.
  * first_partial_ms: speech start -> first non-empty partial during speech.
  * eos_to_complete_ms: end of speech (ideal wall time of the last speech chunk)
    -> first partial/final text equal to the final transcript. This models how
    long a caller waits after speech ends until a complete transcript exists.
  * Accuracy is scored on the final transcript with delaybench.accuracy.score
    (CER primary for zh probes, WER primary for en probes; punctuation/spaces
    ignored).
  * compute_rtf = total decode compute time / audio duration (lower is better;
    < 1 means the model keeps up with real time on this CPU).

Usage:
  python tools/run_oss_bench.py                      # run all models with files present
  python tools/run_oss_bench.py --only id1,id2
  python tools/run_oss_bench.py --force              # rerun existing results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
import traceback
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sherpa_onnx = None


def _ensure_sherpa(provider: str):
    global sherpa_onnx
    if sherpa_onnx is not None:
        return sherpa_onnx
    if provider == "cuda":
        from cuda_env import setup_cuda_dlls

        setup_cuda_dlls()
    import sherpa_onnx as _so

    sherpa_onnx = _so
    return sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delaybench.accuracy import normalize_chars, score  # noqa: E402
from delaybench.probes import load_asr_probes  # noqa: E402
from delaybench.stats import summarize  # noqa: E402

MANIFEST = ROOT / "tools/oss_models.toml"
OUT_DIR = ROOT / "results/oss"


@dataclass
class RunConfig:
    chunk_ms: int = 100
    tail_silence_ms: int = 2400
    threads: int = 4
    repeats: int = 1
    pace_tail: bool = True
    provider: str = "cpu"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_models() -> list[dict]:
    with MANIFEST.open("rb") as fh:
        return tomllib.load(fh).get("model", [])


def model_files_present(model: dict, probes: list) -> bool:
    model = dict(model)
    # X-ASR local-only entry: one encoder per chunk size is enough to infer names
    # when explicit file names are absent.
    base = Path(model["dir"])
    if not base.is_absolute():
        base = ROOT / base
    names = [model.get(k) for k in ("tokens", "encoder", "decoder", "joiner", "model")]
    return all(name is None or (base / name).exists() for name in names)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(
                f"{path}: expected 16-bit mono PCM, got {w.getnchannels()}ch "
                f"{w.getsampwidth() * 8}bit"
            )
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, rate


def build_recognizer(model: dict, threads: int, provider: str = "cpu"):
    sh = _ensure_sherpa(provider)
    base = Path(model["dir"])
    if not base.is_absolute():
        base = ROOT / base
    kind = model["kind"]
    common = dict(
        tokens=str(base / model["tokens"]),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider=provider,
        enable_endpoint_detection=False,
    )
    if kind == "transducer":
        return sh.OnlineRecognizer.from_transducer(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            joiner=str(base / model["joiner"]),
            model_type=model.get("model_type", ""),
            **common,
        )
    if kind == "paraformer":
        return sh.OnlineRecognizer.from_paraformer(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            **common,
        )
    if kind == "zipformer2_ctc":
        return sh.OnlineRecognizer.from_zipformer2_ctc(
            model=str(base / model["model"]),
            **common,
        )
    if kind == "nemo_ctc":
        return sh.OnlineRecognizer.from_nemo_ctc(
            model=str(base / model["model"]),
            **common,
        )
    raise ValueError(f"unknown model kind: {kind!r}")


def run_probe(rec, probe, samples: np.ndarray, rate: int, cfg: RunConfig) -> dict:
    chunk_n = max(1, int(round(rate * cfg.chunk_ms / 1000)))
    stream = rec.create_stream()
    last = ""
    first_partial_ms: float | None = None
    changes: list[tuple[float, str, str]] = []
    compute_s = 0.0
    audio_s = len(samples) / rate
    t0 = time.perf_counter()

    # ---- speech phase (real-time paced) ----
    for i, off in enumerate(range(0, len(samples), chunk_n)):
        chunk = samples[off : off + chunk_n]
        c0 = time.perf_counter()
        stream.accept_waveform(rate, chunk)
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = rec.get_result(stream)
        compute_s += time.perf_counter() - c0
        now = time.perf_counter()
        if text != last:
            last = text
            if text and first_partial_ms is None:
                first_partial_ms = (now - t0) * 1000.0
            changes.append((now, "speech", text))
        target = t0 + (i + 1) * cfg.chunk_ms / 1000.0
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    eos_wall = t0 + audio_s
    eos_t = time.perf_counter()
    overrun_ms = max(0.0, (eos_t - eos_wall) * 1000.0)

    # ---- trailing silence phase (paced in real time so EOS->complete is wall time) ----
    tail_n = int(round(rate * cfg.tail_silence_ms / 1000.0))
    for j, off in enumerate(range(0, tail_n, chunk_n)):
        n = min(chunk_n, tail_n - off)
        silence = np.zeros(n, dtype=np.float32)
        c0 = time.perf_counter()
        stream.accept_waveform(rate, silence)
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = rec.get_result(stream)
        compute_s += time.perf_counter() - c0
        now = time.perf_counter()
        if text != last:
            last = text
            changes.append((now, "tail", text))
        if cfg.pace_tail:
            target = eos_wall + (j + 1) * cfg.chunk_ms / 1000.0
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    # ---- flush ----
    c0 = time.perf_counter()
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    final = rec.get_result(stream)
    compute_s += time.perf_counter() - c0
    finalize_t = time.perf_counter()
    if final != last:
        changes.append((finalize_t, "finalize", final))

    final_norm = normalize_chars(final)
    eos_to_complete_ms: float | None = None
    completed_phase: str | None = None
    if final_norm:
        for ts, phase, txt in changes:
            if normalize_chars(txt) == final_norm:
                eos_to_complete_ms = round(max(0.0, (ts - eos_wall) * 1000.0), 1)
                completed_phase = phase
                break
        if eos_to_complete_ms is None:
            eos_to_complete_ms = round(max(0.0, (finalize_t - eos_wall) * 1000.0), 1)
            completed_phase = "finalize"

    wall_s = time.perf_counter() - t0
    compute_ms = round(compute_s * 1000.0, 1)
    audio_ms = audio_s * 1000.0
    sc = score(probe.expected, final, probe.language)
    return {
        "probe_id": probe.id,
        "category": probe.category,
        "language": probe.language,
        "audio_ms": round(audio_ms, 1),
        "first_partial_ms": round(first_partial_ms, 1) if first_partial_ms is not None else None,
        "eos_to_complete_ms": eos_to_complete_ms,
        "completed_phase": completed_phase,
        "partial_updates": sum(1 for _, p, _ in changes if p in ("speech", "tail")),
        "final_updates_at_flush": sum(1 for _, p, _ in changes if p == "finalize"),
        "compute_ms": compute_ms,
        "compute_rtf": round(compute_s / audio_s, 4) if audio_s else None,
        "wall_s": round(wall_s, 2),
        "overrun_ms": round(overrun_ms, 1),
        "text": final,
        "expected": probe.expected,
        **sc,
    }


def summarize_model(records: list[dict], cfg: RunConfig, model: dict) -> dict:
    ok = [r for r in records if r.get("text") is not None]
    lat_ready = [r for r in ok if r.get("eos_to_complete_ms") is not None]
    partials = [r["first_partial_ms"] for r in ok if r.get("first_partial_ms") is not None]
    zh = [r for r in ok if r["language"] == "zh"]
    en = [r for r in ok if r["language"] == "en"]
    mean_or_none = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # noqa: E731
    rtfs = [r["compute_rtf"] for r in ok if r.get("compute_rtf") is not None]
    total_audio_s = sum(r["audio_ms"] for r in ok) / 1000.0
    total_compute_s = sum(r["compute_ms"] for r in ok) / 1000.0
    total_wall_s = sum(r["wall_s"] for r in ok)
    return {
        "n": len(ok),
        "supported_languages": model.get("langs", []),
        "first_partial_ms": {
            **summarize(partials),
            "missing": len(ok) - len(partials),
        },
        "eos_to_complete_ms": {
            **summarize(r["eos_to_complete_ms"] for r in lat_ready),
            "missing": len(ok) - len(lat_ready),
            "completed_at_flush": sum(1 for r in ok if r.get("completed_phase") == "finalize"),
            "completed_in_speech": sum(1 for r in ok if r.get("completed_phase") == "speech"),
        },
        "accuracy": {
            "mean_error_rate": mean_or_none([r["error_rate"] for r in ok]),
            "zh_cer": mean_or_none([r["cer"] for r in zh]),
            "en_wer": mean_or_none([r["wer"] for r in en]),
            "exact_match_rate": mean_or_none([1.0 if r["exact_match"] else 0.0 for r in ok]),
            "n_zh": len(zh),
            "n_en": len(en),
        },
        "compute_rtf": {
            "mean": round(float(np.mean(rtfs)), 4) if rtfs else None,
            "p50": round(float(np.median(rtfs)), 4) if rtfs else None,
            "max": round(float(np.max(rtfs)), 4) if rtfs else None,
            "total_audio_s": round(total_audio_s, 2),
            "total_compute_s": round(total_compute_s, 2),
            "total_wall_s": round(total_wall_s, 2),
            "cpu_load": round(total_compute_s / total_wall_s, 4) if total_wall_s else None,
            "max_overrun_ms": max((r.get("overrun_ms", 0.0) for r in ok), default=0.0),
        },
        "config": {
            "chunk_ms": cfg.chunk_ms,
            "tail_silence_ms": cfg.tail_silence_ms,
            "threads": cfg.threads,
            "repeats": cfg.repeats,
            "pace_tail": cfg.pace_tail,
            "provider": cfg.provider,
        },
    }


def run_model(model: dict, probes, audio_dir: Path, cfg: RunConfig) -> dict:
    if model.get("tail_silence_ms"):
        cfg = RunConfig(
            chunk_ms=cfg.chunk_ms,
            tail_silence_ms=int(model["tail_silence_ms"]),
            threads=cfg.threads,
            repeats=cfg.repeats,
            pace_tail=cfg.pace_tail,
            provider=cfg.provider,
        )
    t_load = time.perf_counter()
    rec = build_recognizer(model, cfg.threads, cfg.provider)
    load_s = time.perf_counter() - t_load
    supported = set(model.get("langs", []))
    selected = [p for p in probes if p.language in supported]

    records = []
    probe_meta = []
    for _ in range(cfg.repeats):
        for probe in selected:
            samples, rate = read_wav(audio_dir / probe.audio)
            records.append(run_probe(rec, probe, samples, rate, cfg))
            probe_meta.append(
                {
                    "id": probe.id,
                    "category": probe.category,
                    "language": probe.language,
                    "expected": probe.expected,
                    "audio_s": round(len(samples) / rate, 3),
                }
            )
            r = records[-1]
            print(
                f"  {probe.id:22s} fp={str(r['first_partial_ms']):>7s}ms "
                f"eos={str(r['eos_to_complete_ms']):>7s}ms err={r['error_rate']:.3f} "
                f"rtf={r['compute_rtf']:.3f} {r['text']}",
                flush=True,
            )

    return {
        "schema": 1,
        "track": "oss_streaming_asr",
        "benchmark": "DelayBench",
        "created_at": utc_now(),
        "model": {
            "id": model["id"],
            "name": model.get("name", model["id"]),
            "kind": model.get("kind"),
            "engine": model.get("engine"),
            "langs": model.get("langs", []),
            "chunk_ms": model.get("chunk_ms"),
            "model_type": model.get("model_type", ""),
            "notes": model.get("notes", ""),
            "source": model.get("source", ""),
            "dir": model["dir"],
        },
        "config": {
            "chunk_ms": cfg.chunk_ms,
            "tail_silence_ms": cfg.tail_silence_ms,
            "threads": cfg.threads,
            "repeats": cfg.repeats,
            "pace_tail": cfg.pace_tail,
            "load_s": round(load_s, 2),
            "sample_rate": 16000,
        },
        "probes": probe_meta,
        "records": records,
        "summary": summarize_model(records, cfg, model),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated model ids")
    ap.add_argument("--force", action="store_true", help="rerun models that already have results")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--tail-silence-ms", type=int, default=2400)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--no-pace-tail", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    models = load_models()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        models = [m for m in models if m["id"] in wanted]
    probes = load_asr_probes(ROOT / "probes/asr.toml")
    audio_dir = ROOT / "probes/audio/asr"
    cfg = RunConfig(
        chunk_ms=args.chunk_ms,
        tail_silence_ms=args.tail_silence_ms,
        threads=args.threads,
        repeats=args.repeats,
        pace_tail=not args.no_pace_tail,
        provider=args.provider,
    )
    out_dir = ROOT / "results" / ("oss" if args.provider == "cpu" else f"oss_{args.provider}")
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for model in models:
        out_path = out_dir / f"{model['id']}.json"
        err_path = out_dir / f"{model['id']}.error.txt"
        if args.list:
            ready = model_files_present(model, probes)
            if out_path.exists():
                status = "done"
            elif err_path.exists():
                status = "error"
            else:
                status = "ready" if ready else "missing files"
            print(f"{model['id']:38s} {status}")
            continue
        if out_path.exists() and not args.force:
            print(f"skip {model['id']} (result exists)", flush=True)
            continue
        if err_path.exists() and not args.force:
            print(f"skip {model['id']} (previous error: {err_path.name})", flush=True)
            continue
        if not model_files_present(model, probes):
            print(f"skip {model['id']} (model files missing)", flush=True)
            continue
        print(f"=== {model['id']} ({model.get('name', '')}) ===", flush=True)
        t0 = time.time()
        try:
            payload = run_model(model, probes, audio_dir, cfg)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            errors.append((model["id"], tb))
            print(f"FAILED {model['id']}:\n{tb}", flush=True)
            (out_dir / f"{model['id']}.error.txt").write_text(tb, encoding="utf-8")
            continue
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        err_path.unlink(missing_ok=True)
        s = payload["summary"]
        print(
            f"done {model['id']} in {time.time()-t0:.0f}s  "
            f"first_partial_p50={s['first_partial_ms']['p50_ms']} "
            f"eos_p50={s['eos_to_complete_ms']['p50_ms']} "
            f"err={s['accuracy']['mean_error_rate']} "
            f"rtf={s['compute_rtf']['mean']}",
            flush=True,
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
