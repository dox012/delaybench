"""Command line interface for DelayBench."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .adapters.asr import DeepSeekASR
from .adapters.base import DelayBenchError
from .adapters.fake import FakeASR, FakeTTS
from .adapters.tts import DeepSeekTTS
from .probes import (
    ProbeError,
    load_asr_probes,
    load_tts_probes,
    select_probes,
)
from .report import to_markdown
from .runner import fake_asr_responses, run_asr, run_tts

DEFAULT_ASR_BASE = "https://api.deepseek.com"
DEFAULT_TTS_BASE = "https://api.deepseek.com"


def _api_key() -> str:
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def _parse_buckets(raw: str) -> tuple[float, ...]:
    try:
        edges = tuple(sorted(float(part.strip()) for part in raw.split(",") if part.strip()))
    except ValueError as exc:
        raise ValueError("--duration-buckets must be comma-separated seconds") from exc
    if not edges:
        raise ValueError("--duration-buckets needs at least one edge")
    return edges


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=["deepseek", "fake"], default="deepseek")
    parser.add_argument("--repeats", type=int, default=5, help="trials per probe (default: 5)")
    parser.add_argument("--warmup", type=int, default=0, help="unrecorded warmup calls (default: 0)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed (default: 0)")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N probes")
    parser.add_argument("--probe-id", action="append", default=None, help="run only this probe id (repeatable)")
    parser.add_argument("--out", default=None, help="JSON output path")
    parser.add_argument("--md", default=None, help="Markdown report output path")


def _write_and_print(payload: dict, out: str | None, md: str | None, track: str) -> int:
    out_path = Path(out or f"results/{track}.json")
    md_path = Path(md or f"results/{track}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    text = to_markdown(payload)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"JSON: {out_path}")
    print(f"Markdown: {md_path}")
    overall = payload["summary"]["overall"]
    return 0 if overall["ok"] > 0 else 1


def _cmd_asr(args: argparse.Namespace) -> int:
    probes = load_asr_probes(args.probes)
    probes = select_probes(probes, args.probe_id, args.limit)
    audio_dir = Path(args.audio_dir)
    if args.provider == "fake":
        adapter = FakeASR(
            latency_ms=args.fake_latency_ms,
            responses=fake_asr_responses(probes, audio_dir),
        )
    else:
        adapter = DeepSeekASR(
            _api_key(),
            base_url=args.base_url,
            timeout_s=args.timeout,
        )
    config = {
        "repeats": args.repeats,
        "warmup": args.warmup,
        "seed": args.seed,
        "audio_dir": str(audio_dir),
        "duration_buckets_s": list(args.duration_buckets_s),
        "base_url": args.base_url,
        "timeout_s": args.timeout,
    }
    payload = asyncio.run(
        run_asr(
            adapter,
            probes,
            audio_dir,
            repeats=args.repeats,
            warmup=args.warmup,
            seed=args.seed,
            duration_buckets_s=args.duration_buckets_s,
            config=config,
        )
    )
    return _write_and_print(payload, args.out, args.md, "asr")


def _cmd_tts(args: argparse.Namespace) -> int:
    probes = load_tts_probes(args.probes)
    probes = select_probes(probes, args.probe_id, args.limit)
    if args.provider == "fake":
        adapter = FakeTTS(
            first_audio_ms=args.fake_latency_ms,
            connect_mode=args.connect,
        )
    else:
        adapter = DeepSeekTTS(
            _api_key(),
            base_url=args.base_url,
            voice=args.voice,
            connect_mode=args.connect,
            timeout_s=args.timeout,
            silence_rms=args.silence_rms,
        )
    config = {
        "repeats": args.repeats,
        "warmup": args.warmup,
        "seed": args.seed,
        "base_url": args.base_url,
        "voice": args.voice,
        "connect_mode": args.connect,
        "timeout_s": args.timeout,
        "silence_rms": args.silence_rms,
    }
    payload = asyncio.run(
        run_tts(
            adapter,
            probes,
            repeats=args.repeats,
            warmup=args.warmup,
            seed=args.seed,
            config=config,
        )
    )
    return _write_and_print(payload, args.out, args.md, "tts")


def _cmd_list(args: argparse.Namespace) -> int:
    if args.track == "asr":
        probes = load_asr_probes(args.probes or "probes/asr.toml")
        print(f"{len(probes)} ASR probe(s) in {args.probes or 'probes/asr.toml'}:")
        for p in probes:
            print(f"  {p.id:<24} {p.category:<10} {p.language:<3} {p.audio}")
    else:
        probes = load_tts_probes(args.probes or "probes/tts.toml")
        print(f"{len(probes)} TTS probe(s) in {args.probes or 'probes/tts.toml'}:")
        for p in probes:
            preview = p.text if len(p.text) <= 40 else p.text[:37] + "..."
            print(f"  {p.id:<24} {p.category:<12} {p.language:<3} {preview}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="delaybench",
        description="DelayBench: a latency-first voice benchmark for ASR and TTS.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    asr = sub.add_parser("asr", help="run the ASR latency track")
    _add_common(asr)
    asr.add_argument("--probes", default="probes/asr.toml")
    asr.add_argument("--audio-dir", default="probes/audio/asr")
    asr.add_argument("--base-url", default=DEFAULT_ASR_BASE)
    asr.add_argument("--timeout", type=float, default=60.0)
    asr.add_argument(
        "--duration-buckets",
        default="0,1.5,3,5",
        help="comma-separated upper edges in seconds for the latency-vs-duration table",
    )
    asr.add_argument("--fake-latency-ms", type=float, default=80.0)
    asr.set_defaults(func=_cmd_asr)

    tts = sub.add_parser("tts", help="run the TTS latency track")
    _add_common(tts)
    tts.add_argument("--probes", default="probes/tts.toml")
    tts.add_argument("--base-url", default=DEFAULT_TTS_BASE)
    tts.add_argument("--voice", default="stella")
    tts.add_argument("--connect", choices=["warm", "cold"], default="warm")
    tts.add_argument("--timeout", type=float, default=60.0)
    tts.add_argument("--silence-rms", type=float, default=200.0)
    tts.add_argument("--fake-latency-ms", type=float, default=120.0)
    tts.set_defaults(func=_cmd_tts)

    listing = sub.add_parser("list", help="list probes in a manifest")
    listing.add_argument("--track", choices=["asr", "tts"], default="tts")
    listing.add_argument("--probes", default=None)
    listing.set_defaults(func=_cmd_list)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "duration_buckets", None) is not None:
            args.duration_buckets_s = _parse_buckets(args.duration_buckets)
        return args.func(args)
    except (DelayBenchError, ProbeError, FileNotFoundError, ValueError) as exc:
        print(f"delaybench: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("delaybench: interrupted", file=sys.stderr)
        return 130
