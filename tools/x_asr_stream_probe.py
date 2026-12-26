"""X-ASR streaming probe against DelayBench ASR WAVs using sherpa-onnx (CPU).

Download a chunk model (160ms or 480ms) into models/x-asr/chunk-<N>ms-model/:
  tokens.txt, encoder-<N>ms.onnx, decoder-<N>ms.onnx, joiner-<N>ms.onnx
See HuggingFace: GilgameshWind/X-ASR-zh-en (deployment/models/).

Usage:
  .venv/Scripts/python tools/x_asr_stream_probe.py --realtime --realtime-tail --tail-silence-ms 1500
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delaybench.accuracy import normalize_chars, score  # noqa: E402
from delaybench.probes import load_asr_probes  # noqa: E402


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, path
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, rate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models/x-asr/chunk-480ms-model"))
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--probe-id", action="append", default=None)
    ap.add_argument("--show-timeline", action="store_true")
    ap.add_argument("--tail-silence-ms", type=int, default=0)
    ap.add_argument("--realtime-tail", action="store_true")
    args = ap.parse_args()

    d = Path(args.model_dir)
    suffix = d.name.split("-")[1]  # e.g. 480ms
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / f"encoder-{suffix}.onnx"),
        decoder=str(d / f"decoder-{suffix}.onnx"),
        joiner=str(d / f"joiner-{suffix}.onnx"),
        num_threads=args.threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
        model_type="zipformer2",
        enable_endpoint_detection=False,
    )

    probes = load_asr_probes(ROOT / "probes/asr.toml")
    if args.probe_id:
        probes = [p for p in probes if p.id in set(args.probe_id)]

    print(f"model={d.name} chunk_ms={args.chunk_ms} realtime={args.realtime} threads={args.threads}")
    print(f"{'probe':22s} {'audio_s':>7s} {'first_part_ms':>13s} {'post_eos_ms':>11s} {'wall_s':>7s} {'err':>6s}  final")
    total_audio = 0.0
    total_wall = 0.0
    for probe in probes:
        samples, rate = read_wav(ROOT / "probes/audio/asr" / probe.audio)
        chunk_n = int(rate * args.chunk_ms / 1000)
        stream = rec.create_stream()
        last = ""
        first_part = None
        events: list[tuple[float, str]] = []
        t0 = time.perf_counter()
        audio_s = len(samples) / rate
        for i, off in enumerate(range(0, len(samples), chunk_n)):
            chunk = samples[off : off + chunk_n]
            stream.accept_waveform(rate, chunk)
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = rec.get_result(stream)
            if text != last:
                last = text
                if text and first_part is None:
                    first_part = (time.perf_counter() - t0) * 1000.0
                if args.show_timeline:
                    events.append(((time.perf_counter() - t0) * 1000.0, text))
            if args.realtime:
                target = t0 + (i + 1) * (args.chunk_ms / 1000.0)
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        eos_t = time.perf_counter()
        eos_wall = t0 + (len(samples) / rate)
        tail_events: list[tuple[float, str]] = []
        tail_n = int(rate * args.tail_silence_ms / 1000)
        for j, off in enumerate(range(0, tail_n, chunk_n)):
            stream.accept_waveform(rate, np.zeros(min(chunk_n, tail_n - off), dtype=np.float32))
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = rec.get_result(stream)
            if text != last:
                last = text
                tail_events.append((time.perf_counter(), text))
                if args.show_timeline:
                    events.append(((time.perf_counter() - t0) * 1000.0, "[tail] " + text))
            if args.realtime_tail:
                target = eos_wall + (j + 1) * (args.chunk_ms / 1000.0)
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        final = rec.get_result(stream)
        finalize_t = time.perf_counter()
        if args.realtime_tail:
            complete_at = next(
                (ts for ts, txt in tail_events if normalize_chars(txt) == normalize_chars(final)),
                finalize_t,
            )
            post_eos = max(0.0, (complete_at - eos_wall) * 1000.0)
        else:
            post_eos = (finalize_t - eos_t) * 1000.0
        wall = time.perf_counter() - t0
        sc = score(probe.expected, final, probe.language)
        total_audio += audio_s
        total_wall += wall
        fp = f"{first_part:13.1f}" if first_part is not None else f"{'-':>13s}"
        print(f"{probe.id:22s} {audio_s:7.2f} {fp} {post_eos:11.1f} {wall:7.2f} {sc['error_rate']:6.3f}  {final}")
        if args.show_timeline:
            for ms, txt in events:
                print(f"    {ms:8.1f}ms  {txt}")
            print(f"    expected: {probe.expected}")
    print(f"\ntotal audio={total_audio:.2f}s wall={total_wall:.2f}s compute_rtf={total_wall/total_audio:.3f}" if not args.realtime else f"\ntotal audio={total_audio:.2f}s wall={total_wall:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
