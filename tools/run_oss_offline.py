"""Benchmark local open-source OFFLINE (non-streaming) ASR models.

Protocol:
  * The whole 16 kHz mono PCM utterance is handed to the recognizer at once
    (no chunking, no real-time pacing, no trailing silence).
  * decode_ms is wall-clock time for accept_waveform + decode_stream (model
    loading excluded and reported separately as load_s).
  * Accuracy is scored with delaybench.accuracy.score (CER primary for zh,
    WER primary for en; punctuation/whitespace ignored).

Usage:
  python tools/run_oss_offline.py
  python tools/run_oss_offline.py --only qwen3-asr-0.6b-int8,funasr-nano-int8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
import traceback
import wave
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

from delaybench.accuracy import score  # noqa: E402
from delaybench.probes import load_asr_probes  # noqa: E402
from delaybench.stats import summarize  # noqa: E402

MANIFEST = ROOT / "tools/oss_offline_models.toml"
OUT_DIR = ROOT / "results/oss_offline"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_models() -> list[dict]:
    with MANIFEST.open("rb") as fh:
        return tomllib.load(fh).get("model", [])


def model_files_present(model: dict) -> bool:
    base = ROOT / model["dir"]
    fields = (
        "conv_frontend", "encoder", "decoder", "tokenizer", "tokens",
        "model", "encoder_adaptor", "llm", "embedding",
        "preprocess", "encode", "uncached_decode", "cached_decode",
    )
    if not all((base / model[f]).exists() for f in fields if model.get(f)):
        return False
    return all((base / local).exists() for local in model.get("files", {}))


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit mono PCM")
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, rate


def build_recognizer(model: dict, threads: int, language: str, provider: str = "cpu"):
    sh = _ensure_sherpa(provider)
    base = ROOT / model["dir"]
    kind = model["kind"]
    if kind == "qwen3_asr":
        return sh.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(base / model["conv_frontend"]),
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            tokenizer=str(base / model["tokenizer"]),
            num_threads=threads,
            sample_rate=16000,
            provider=provider,
        )
    if kind == "funasr_nano":
        return sh.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=str(base / model["encoder_adaptor"]),
            llm=str(base / model["llm"]),
            embedding=str(base / model["embedding"]),
            tokenizer=str(base / model["tokenizer"]),
            num_threads=threads,
            sample_rate=16000,
            provider=provider,
            itn=False,
        )
    if kind == "sense_voice":
        return sh.OfflineRecognizer.from_sense_voice(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            provider=provider,
            use_itn=False,
        )
    if kind == "dolphin":
        return sh.OfflineRecognizer.from_dolphin_ctc(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            provider=provider,
        )
    if kind == "whisper":
        return sh.OfflineRecognizer.from_whisper(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            tokens=str(base / model["tokens"]),
            language=language,
            task="transcribe",
            num_threads=threads,
            provider=provider,
        )
    if kind == "paraformer_offline":
        return sh.OfflineRecognizer.from_paraformer(
            paraformer=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            provider=provider,
        )
    if kind == "fire_red_asr":
        return sh.OfflineRecognizer.from_fire_red_asr(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            provider=provider,
        )
    if kind == "telespeech_ctc":
        return sh.OfflineRecognizer.from_telespeech_ctc(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            feature_dim=40,
            decoding_method="greedy_search",
            provider=provider,
        )
    if kind == "moonshine":
        return sh.OfflineRecognizer.from_moonshine(
            preprocessor=str(base / model["preprocess"]),
            encoder=str(base / model["encode"]),
            uncached_decoder=str(base / model["uncached_decode"]),
            cached_decoder=str(base / model["cached_decode"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            provider=provider,
        )
    if kind == "omnilingual_ctc":
        return sh.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            decoding_method="greedy_search",
            provider=provider,
        )
    if kind == "cohere_transcribe":
        return sh.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            language=language or "en",
            use_punct=True,
            use_itn=True,
            provider=provider,
        )
    if kind == "medasr_ctc":
        return sh.OfflineRecognizer.from_medasr_ctc(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            decoding_method="greedy_search",
            provider=provider,
        )
    if kind == "zipformer_ctc":
        return sh.OfflineRecognizer.from_zipformer_ctc(
            model=str(base / model["model"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=provider,
        )
    if kind == "nemo_transducer":
        return sh.OfflineRecognizer.from_transducer(
            encoder=str(base / model["encoder"]),
            decoder=str(base / model["decoder"]),
            joiner=str(base / model["joiner"]),
            tokens=str(base / model["tokens"]),
            num_threads=threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=provider,
            model_type="nemo_transducer",
        )
    raise ValueError(f"unknown offline model kind: {kind!r}")


def run_model(model: dict, probes, audio_dir: Path, threads: int, repeats: int, provider: str = "cpu") -> dict:
    t_load = time.perf_counter()
    recognizers = {}
    langs = model.get("langs", [])
    for lang in langs:
        if model["kind"] in ("whisper", "cohere_transcribe"):
            recognizers[lang] = build_recognizer(model, threads, lang, provider)
        else:
            recognizers[lang] = build_recognizer(model, threads, "", provider)
            break
    load_s = time.perf_counter() - t_load

    records = []
    probe_meta = []
    selected = [p for p in probes if p.language in langs]
    for rep in range(repeats):
        for probe in selected:
            samples, rate = read_wav(audio_dir / probe.audio)
            rec = recognizers.get(probe.language) or next(iter(recognizers.values()))
            stream = rec.create_stream()
            t0 = time.perf_counter()
            stream.accept_waveform(rate, samples)
            rec.decode_stream(stream)
            decode_ms = (time.perf_counter() - t0) * 1000.0
            text = (stream.result.text or "").strip()
            audio_ms = len(samples) / rate * 1000.0
            sc = score(probe.expected, text, probe.language)
            rec_row = {
                "probe_id": probe.id,
                "category": probe.category,
                "language": probe.language,
                "audio_ms": round(audio_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "compute_rtf": round(decode_ms / audio_ms, 4) if audio_ms else None,
                "trial": rep,
                "text": text,
                "expected": probe.expected,
                **sc,
            }
            records.append(rec_row)
            probe_meta.append(
                {
                    "id": probe.id,
                    "category": probe.category,
                    "language": probe.language,
                    "expected": probe.expected,
                    "audio_s": round(len(samples) / rate, 3),
                }
            )
            print(
                f"  {probe.id:22s} {decode_ms:8.1f}ms rtf={rec_row['compute_rtf']:.3f} "
                f"err={sc['error_rate']:.3f} {text}",
                flush=True,
            )

    zh = [r for r in records if r["language"] == "zh"]
    en = [r for r in records if r["language"] == "en"]
    mean_or_none = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # noqa: E731
    summary = {
        "n": len(records),
        "supported_languages": langs,
        "accuracy": {
            "mean_error_rate": mean_or_none([r["error_rate"] for r in records]),
            "zh_cer": mean_or_none([r["cer"] for r in zh]),
            "en_wer": mean_or_none([r["wer"] for r in en]),
            "exact_match_rate": mean_or_none([1.0 if r["exact_match"] else 0.0 for r in records]),
            "n_zh": len(zh),
            "n_en": len(en),
        },
        "decode_ms": summarize(r["decode_ms"] for r in records),
        "compute_rtf": {
            "mean": round(float(np.mean([r["compute_rtf"] for r in records])), 4),
            "p50": round(float(np.median([r["compute_rtf"] for r in records])), 4),
            "max": round(float(np.max([r["compute_rtf"] for r in records])), 4),
            "total_audio_s": round(sum(r["audio_ms"] for r in records) / 1000.0, 2),
            "total_decode_s": round(sum(r["decode_ms"] for r in records) / 1000.0, 2),
        },
        "load_s": round(load_s, 2),
    }
    return {
        "schema": 1,
        "track": "oss_offline_asr",
        "benchmark": "DelayBench",
        "created_at": utc_now(),
        "model": {
            "id": model["id"],
            "name": model.get("name", model["id"]),
            "kind": model.get("kind"),
            "engine": model.get("engine"),
            "langs": langs,
            "notes": model.get("notes", ""),
            "source": model.get("source", ""),
            "dir": model["dir"],
        },
        "config": {
            "threads": threads,
            "repeats": repeats,
            "sample_rate": 16000,
            "mode": "one-shot offline decode of the full utterance",
            "provider": provider,
            "load_s": round(load_s, 2),
        },
        "probes": probe_meta,
        "records": records,
        "summary": summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated model ids")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    models = load_models()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        models = [m for m in models if m["id"] in wanted]
    probes = load_asr_probes(ROOT / "probes/asr.toml")
    audio_dir = ROOT / "probes/audio/asr"
    out_dir = ROOT / "results" / ("oss_offline" if args.provider == "cpu" else f"oss_offline_{args.provider}")
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for model in models:
        out_path = out_dir / f"{model['id']}.json"
        err_path = out_dir / f"{model['id']}.error.txt"
        if args.list:
            if out_path.exists():
                status = "done"
            elif err_path.exists():
                status = "error"
            elif model_files_present(model):
                status = "ready"
            else:
                status = "missing files"
            print(f"{model['id']:30s} {status}")
            continue
        if out_path.exists() and not args.force:
            print(f"skip {model['id']} (result exists)", flush=True)
            continue
        if err_path.exists() and not args.force:
            print(f"skip {model['id']} (previous error)", flush=True)
            continue
        if not model_files_present(model):
            print(f"skip {model['id']} (model files missing)", flush=True)
            continue
        print(f"=== {model['id']} ({model.get('name', '')}) ===", flush=True)
        t0 = time.time()
        try:
            payload = run_model(model, probes, audio_dir, args.threads, args.repeats, args.provider)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            errors.append(model["id"])
            err_path.write_text(tb, encoding="utf-8")
            print(f"FAILED {model['id']}:\n{tb}", flush=True)
            continue
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        err_path.unlink(missing_ok=True)
        s = payload["summary"]
        print(
            f"done {model['id']} in {time.time()-t0:.0f}s  decode_p50={s['decode_ms']['p50_ms']}ms "
            f"err={s['accuracy']['mean_error_rate']} rtf={s['compute_rtf']['mean']}",
            flush=True,
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
