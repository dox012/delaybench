"""Generate deterministic ASR probe WAVs on Windows using built-in SAPI voices.

The generated files are offline fixtures for latency measurement, not a
claim about natural human speech. Replace them with real recordings of the
sentences in probes/asr.toml when validating accuracy more seriously.
"""

from __future__ import annotations

import argparse
import array
import math
import os
import subprocess
import sys
import tempfile
import tomllib
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROBES = ROOT / "probes" / "asr.toml"
DEFAULT_AUDIO_DIR = ROOT / "probes" / "audio" / "asr"

PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($env:DB_VOICE) { $synth.SelectVoice($env:DB_VOICE) }
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo -ArgumentList (
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
$synth.SetOutputToWaveFile($env:DB_OUT, $fmt)
$synth.Speak($env:DB_TEXT)
$synth.Dispose()
"""


def _trim_wav(src: Path, dst: Path, pad_ms: float, threshold: float) -> tuple[float, float]:
    with wave.open(str(src), "rb") as w:
        params = w.getparams()
        raw = w.readframes(w.getnframes())
    if params.sampwidth != 2 or params.nchannels != 1:
        raise RuntimeError(f"unexpected SAPI output format: {params}")
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    rate = params.framerate
    window = max(1, int(rate * 0.010))
    active: list[int] = []
    for start in range(0, len(samples), window):
        chunk = samples[start : start + window]
        if not chunk:
            break
        rms = math.sqrt(sum(int(s) * int(s) for s in chunk) / len(chunk))
        if rms >= threshold:
            active.append(start)
    if not active:
        raise RuntimeError("synthesized audio contains no speech above threshold")
    pad = int(rate * pad_ms / 1000.0)
    first = max(0, active[0] - pad)
    last = min(len(samples), active[-1] + window + pad)
    trimmed = samples[first:last]
    if sys.byteorder != "little":
        trimmed.byteswap()
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(trimmed.tobytes())
    return len(samples) / rate, len(trimmed) / rate


def synthesize(probes_path: Path, audio_dir: Path, overwrite: bool, pad_ms: float) -> None:
    if os.name != "nt":
        raise SystemExit("SAPI probe synthesis is only available on Windows")
    with probes_path.open("rb") as fh:
        data = tomllib.load(fh)
    defaults = data.get("defaults", {})
    rows = data.get("probe", [])
    if not rows:
        raise SystemExit(f"no probes in {probes_path}")
    audio_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        audio_name = row.get("audio")
        text = row.get("expected")
        if not audio_name or not text:
            continue
        dst = audio_dir / audio_name
        if dst.exists() and not overwrite:
            print(f"skip {audio_name} (exists)")
            continue
        voice = row.get("voice", defaults.get("voice", ""))
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.wav"
            env = {
                **os.environ,
                "DB_TEXT": text,
                "DB_OUT": str(raw_path),
                "DB_VOICE": voice,
            }
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", PS_SCRIPT],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"SAPI failed for {audio_name}: {(proc.stderr or proc.stdout).strip()[:400]}"
                )
            if not raw_path.exists():
                raise RuntimeError(f"SAPI produced no file for {audio_name}")
            before, after = _trim_wav(raw_path, dst, pad_ms, threshold=120.0)
        print(f"wrote {audio_name}: {before:.2f}s -> {after:.2f}s using {voice or 'default voice'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pad-ms", type=float, default=80.0)
    args = parser.parse_args(argv)
    synthesize(args.probes, args.audio_dir, args.overwrite, args.pad_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
