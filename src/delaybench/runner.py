"""Trial scheduling, execution, and result aggregation."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .accuracy import score as score_accuracy
from .analysis import (
    DURATION_BUCKET_EDGES_S,
    build_asr_duration_curve,
    build_tts_length_curve,
)
from .audio import wav_info
from .probes import AsrProbe, TtsProbe
from .stats import mean_or_none, summarize


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_error(exc: Exception, limit: int = 240) -> str:
    return f"{type(exc).__name__}: {' '.join(str(exc).split())[:limit]}"


def make_schedule(probes: list, repeats: int, seed: int | None = 0) -> list[tuple[int, Any]]:
    """Return (round, probe) pairs, shuffling probes inside each round.

    Shuffling every round spreads each probe across the run instead of measuring
    all repeats of one probe back-to-back while network conditions drift.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    rng = random.Random(seed)
    schedule: list[tuple[int, Any]] = []
    for round_index in range(repeats):
        order = list(probes)
        rng.shuffle(order)
        schedule.extend((round_index, probe) for probe in order)
    return schedule


def _accuracy_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r.get("ok") and r.get("error_rate") is not None]
    return {
        "scored": len(ok),
        "mean_error_rate": mean_or_none(r.get("error_rate") for r in ok),
        "mean_cer": mean_or_none(r.get("cer") for r in ok),
        "mean_wer": mean_or_none(r.get("wer") for r in ok),
        "exact_match_rate": (
            round(sum(1 for r in ok if r.get("exact_match")) / len(ok), 4) if ok else None
        ),
    }


def _streaming_summary(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [r["streaming"] for r in records if isinstance(r.get("streaming"), dict)]
    if not rows:
        return None
    return {
        "n": len(rows),
        "with_first_text": sum(1 for s in rows if s.get("first_text_ms") is not None),
        "first_text_ms": summarize(s.get("first_text_ms") for s in rows),
        "eos_to_final_ms": summarize(s.get("eos_to_final_ms") for s in rows),
        "compute_ms": summarize(s.get("compute_ms") for s in rows),
        "rtf": summarize(s.get("rtf") for s in rows),
        "partial_updates": summarize(s.get("partial_updates") for s in rows),
    }


def _asr_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r.get("ok")]
    group = {
        "n": len(records),
        "ok": len(ok),
        "errors": len(records) - len(ok),
        "latency_ms": summarize(r.get("latency_ms") for r in ok),
        "audio_ms": summarize(r.get("audio_ms") for r in ok),
        "accuracy": _accuracy_summary(records),
    }
    streaming = _streaming_summary(ok)
    if streaming is not None:
        group["streaming"] = streaming
    return group


def _summarize_asr(
    records: list[dict[str, Any]],
    duration_buckets_s: tuple[float, ...] = DURATION_BUCKET_EDGES_S,
) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_category[rec["category"]].append(rec)
        by_probe[rec["probe_id"]].append(rec)
    return {
        "duration_curve": build_asr_duration_curve(records, duration_buckets_s),
        "overall": _asr_group(records),
        "by_category": {k: _asr_group(v) for k, v in sorted(by_category.items())},
        "by_probe": {k: _asr_group(v) for k, v in sorted(by_probe.items())},
    }


def _tts_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r.get("ok")]
    audible = [r for r in ok if r.get("audible")]
    return {
        "n": len(records),
        "ok": len(ok),
        "errors": len(records) - len(ok),
        "silent": len(ok) - len(audible),
        "latency_ms": summarize(r.get("latency_ms") for r in audible),
        "first_audio_ms": summarize(r.get("first_audio_ms") for r in audible),
        "leading_silence_ms": summarize(r.get("leading_silence_ms") for r in audible),
        "total_ms": summarize(r.get("total_ms") for r in ok),
        "audio_ms": summarize(r.get("audio_ms") for r in ok),
        "rtf": summarize(r.get("rtf") for r in ok),
        "connect_ms": summarize(r.get("connect_ms") for r in ok),
    }


def _summarize_tts(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_category[rec["category"]].append(rec)
        by_probe[rec["probe_id"]].append(rec)
    return {
        "length_curve": build_tts_length_curve(records),
        "overall": _tts_group(records),
        "by_category": {k: _tts_group(v) for k, v in sorted(by_category.items())},
        "by_probe": {k: _tts_group(v) for k, v in sorted(by_probe.items())},
    }


async def run_asr(
    adapter,
    probes: list[AsrProbe],
    audio_dir: str | Path,
    *,
    repeats: int = 5,
    warmup: int = 0,
    seed: int | None = 0,
    duration_buckets_s: tuple[float, ...] = DURATION_BUCKET_EDGES_S,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    audio_dir = Path(audio_dir)
    wavs: dict[str, bytes] = {}
    audio_meta: dict[str, dict[str, float | int]] = {}
    for probe in probes:
        path = audio_dir / probe.audio
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise FileNotFoundError(f"ASR probe audio not found: {path}") from exc
        if not data:
            raise ValueError(f"ASR probe audio is empty: {path}")
        wavs[probe.id] = data
        audio_meta[probe.id] = wav_info(data)

    schedule = make_schedule(probes, repeats, seed)
    try:
        for i in range(max(0, warmup)):
            probe = probes[i % len(probes)]
            try:
                await adapter.transcribe(wavs[probe.id])
            except Exception:
                # Recorded trials will surface the provider error with context.
                pass

        records: list[dict[str, Any]] = []
        for round_index, probe in schedule:
            base = {
                "probe_id": probe.id,
                "category": probe.category,
                "language": probe.language,
                "trial": round_index,
                "audio_ms": audio_meta[probe.id]["duration_ms"],
            }
            try:
                result = await adapter.transcribe(wavs[probe.id])
                scored = score_accuracy(probe.expected, result.text, probe.language)
                record = {
                    **base,
                    "ok": True,
                    "latency_ms": result.latency_ms,
                    "text": result.text,
                    "expected": probe.expected,
                    **scored,
                }
                if result.streaming:
                    record["streaming"] = result.streaming
                records.append(record)
            except Exception as exc:
                records.append(
                    {
                        **base,
                        "ok": False,
                        "latency_ms": None,
                        "error": _safe_error(exc),
                    }
                )
    finally:
        await adapter.aclose()

    return {
        "schema": 1,
        "track": "asr",
        "benchmark": "DelayBench",
        "version": __version__,
        "created_at": _utc_now(),
        "provider": adapter.name,
        "config": config or {},
        "probes": [asdict(p) for p in probes],
        "records": records,
        "summary": _summarize_asr(records, duration_buckets_s),
    }


async def run_tts(
    adapter,
    probes: list[TtsProbe],
    *,
    repeats: int = 5,
    warmup: int = 0,
    seed: int | None = 0,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    schedule = make_schedule(probes, repeats, seed)
    try:
        for i in range(max(0, warmup)):
            try:
                await adapter.synthesize(probes[i % len(probes)].text)
            except Exception:
                # Recorded trials will surface the provider error with context.
                pass

        records: list[dict[str, Any]] = []
        for round_index, probe in schedule:
            base = {
                "probe_id": probe.id,
                "category": probe.category,
                "language": probe.language,
                "text_chars": len(probe.text),
                "trial": round_index,
            }
            try:
                m = await adapter.synthesize(probe.text)
                records.append(
                    {
                        **base,
                        "ok": True,
                        "latency_ms": m.latency_ms,
                        "first_audio_ms": m.first_audio_ms,
                        "leading_silence_ms": m.leading_silence_ms,
                        "total_ms": m.total_ms,
                        "audio_ms": m.audio_ms,
                        "rtf": m.rtf,
                        "connect_ms": m.connect_ms,
                        "frames": m.frames,
                        "bytes": m.bytes,
                        "audible": m.audible,
                    }
                )
            except Exception as exc:
                records.append(
                    {
                        **base,
                        "ok": False,
                        "latency_ms": None,
                        "error": _safe_error(exc),
                    }
                )
    finally:
        await adapter.aclose()

    return {
        "schema": 1,
        "track": "tts",
        "benchmark": "DelayBench",
        "version": __version__,
        "created_at": _utc_now(),
        "provider": adapter.name,
        "config": config or {},
        "probes": [asdict(p) for p in probes],
        "records": records,
        "summary": _summarize_tts(records),
    }


def fake_asr_responses(probes: list[AsrProbe], audio_dir: str | Path) -> dict[str, str]:
    """Map WAV hashes to expected text so offline ASR demos exercise accuracy."""
    audio_dir = Path(audio_dir)
    out: dict[str, str] = {}
    for probe in probes:
        data = (audio_dir / probe.audio).read_bytes()
        out[hashlib.sha256(data).hexdigest()] = probe.expected
    return out
