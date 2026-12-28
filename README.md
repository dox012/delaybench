<p align="center">
  <img src="assets/logo.svg" alt="DelayBench logo" width="96" height="96">
</p>

# DelayBench

**DelayBench** is a latency-first voice benchmark for ASR and TTS.

It uses a small, stratified set of fixed probes and repeated trials to produce
stable P50/P95 latency measurements. Accuracy is reported as a secondary signal
(CER/WER for ASR, audible output for TTS).

- **ASR track**: duration-stratified speech utterances → latency-vs-duration
  curve (fixed overhead, ms per audio second, duration buckets), CER/WER, exact
  match
- **TTS track**: fixed texts → audible TTFA distribution, TTFA-vs-length flatness
  check, total-stream-vs-length curve, RTF
- **Duplex track**: planned; see [Roadmap](#roadmap)

## Design principles

1. **Latency first.** Results lead with latency distributions; accuracy is
   reported next to it, not instead of it.
2. **ASR is a curve, not one average.** Non-streaming ASR must upload and decode
   the whole utterance after speech ends, so its latency grows with audio
   duration. The primary ASR view is therefore latency vs audio duration: a
   fitted fixed overhead plus marginal cost per second, and P50/P95 per duration
   band. A single overall mean depends on the test set's duration mix and is
   shown only as a secondary aggregate.
3. **TTS TTFA is a distribution, not a length curve.** Streaming TTS returns
   the opening as soon as it is synthesized, so first-audio latency is roughly
   flat with text length. Total stream time still grows with length, so TTFA
   and total/RTF are reported separately.
4. **Small but stratified probes.** A handful of probes cover the factors that
   actually move latency: audio duration, pauses, language and text clause
   structure. Repeating a single probe does not replace that coverage.
5. **Repeated, interleaved trials.** Every round shuffles all probes, so one
   probe's repeats are spread across the run instead of sitting back-to-back
   while network conditions drift.
6. **Tail percentiles.** Reports show P50, P75, P95 and spread. Mean alone hides
   the variance users feel.
7. **Explicit timing boundaries.** Warm versus cold connection setup is a
   first-class option, and every latency definition is written down below.
8. **No key handling.** Credentials are read only from `DEEPSEEK_API_KEY`; they
   are never written to reports or passed on the command line.

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

Offline smoke test (deterministic fake provider):

```bash
delaybench tts --provider fake --repeats 2
delaybench asr --provider fake --repeats 1
```

Run the real DeepSeek tracks:

```bash
export DEEPSEEK_API_KEY=...          # PowerShell: $env:DEEPSEEK_API_KEY="..."
delaybench tts --repeats 5 --connect warm
delaybench asr --repeats 5 --warmup 1
```

Outputs default to `results/tts.json` + `results/tts.md` and
`results/asr.json` + `results/asr.md`.

Useful options:

| Option | Meaning |
|---|---|
| `--repeats N` | Trials per probe (default 5) |
| `--warmup N` | Unrecorded calls before measurement |
| `--seed N` | Shuffle seed (default 0) |
| `--limit N` / `--probe-id ID` | Run a subset of probes |
| `--connect warm\|cold` | TTS connection setup included or excluded |
| `--voice stella` | DeepSeek TTS voice |
| `--duration-buckets 0,1.5,3,5` | ASR curve bucket edges in seconds |
| `--out PATH` / `--md PATH` | Report destinations |
| `list --track asr\|tts` | Show the probe list |

## Open-source streaming ASR leaderboard

An open-source streaming ASR leaderboard built with these tools is published at
**https://dox012.github.io/delaybench/** (GitHub Pages source: [`docs/index.html`](docs/index.html);
standalone copy: [`leaderboard.html`](leaderboard.html)).

The `tools/` pipeline covers 26 streaming configurations and 26 offline baselines
(Chinese/English):

- `tools/oss_models.toml`, `tools/oss_offline_models.toml` — model manifests
- `tools/fetch_oss_models.py` — resumable parallel downloader (hf-mirror); models land in `models/` (gitignored)
- `tools/run_oss_bench.py` — real-time streaming replay (100 ms chunks, trailing-silence flush,
  first-partial and EOS→complete latency, CER/WER, compute RTF); `--provider cpu|cuda`
- `tools/run_oss_offline.py` — one-shot offline baselines; `--provider cpu|cuda`
- `tools/cuda_env.py` — CUDA/cuDNN DLL loader for the CUDA sherpa-onnx wheel on Windows
- `tools/build_leaderboard.py` — builds `leaderboard.html` and `docs/index.html`
- `tools/compare_gpu_cpu.py` — CPU-vs-GPU comparison report (`results/gpu_vs_cpu.md`)
- [`MODELS.md`](MODELS.md) — generated list of every tested model with its source link (also linked from the leaderboard model names)

Headline findings (synthetic 10 zh + 2 en probes, one local run):

- Streaming EOS→complete is fastest on CPU: Zipformer zh-en 2023-02 (53 ms P50),
  Zipformer zh 14M (75 ms), Zipformer-small-CTC zh (165 ms); X-ASR zh-en is 0% CER at 525–743 ms.
- The CUDA execution provider is slower for streaming and small int8 models (per-chunk
  launch/fallback overhead); GPU only wins for large offline models such as FireRedASR
  (2.93 s → 0.68 s) and Whisper base/small.

```bash
python tools/fetch_oss_models.py
python tools/run_oss_bench.py && python tools/run_oss_offline.py
python tools/build_leaderboard.py
```

### Live microphone demo (CPU, local)

`tools/live_demo_server.py` serves a single-page UI at
`http://127.0.0.1:8765/` that captures the microphone in the browser, resamples
to 16 kHz mono PCM in 100 ms chunks and streams it over WebSocket to a local
sherpa-onnx `OnlineRecognizer`. Partial transcripts update while you speak;
「结束本句」 flushes the utterance into the confirmed list. Audio never leaves
the machine.

```bash
python tools/live_demo_server.py            # default model: zipformer-multilingual-2025-02-10
python tools/live_demo_server.py --port 8765 --model zipformer-zh-14M-2023-02-23
```

The model dropdown lists every streaming model whose files are already under
`models/`; switching models loads on demand and caches the recognizer. A
browser on `http://127.0.0.1` may use the microphone without HTTPS.

## Metrics

### ASR

Latency runs from the start of the upload request until the full transcript is
returned. DeepSeek ASR is one-shot, so there is no partial-transcript latency in
this track.

The primary report is **Latency vs audio duration**:

- Linear fit over per-probe means: `latency_ms ≈ intercept + slope × audio_s`
  - `intercept`: fixed request/upload/decode overhead
  - `slope`: additional milliseconds per second of audio
- Duration-bucket table: P50/P95/mean per band (default edges
  `0,1.5,3,5` seconds, configurable with `--duration-buckets`)
- Sorted curve points: one row per probe

Accuracy (secondary):

- `error_rate`: CER for CJK references, WER for space-separated languages
- `cer` / `wer`: both rates, reported separately
- `exact_match`: normalized text equality

The overall latency aggregate is kept in JSON and shown at the end of the
Markdown report as secondary, because it depends on the probe set's duration
mix.

### TTS

- `first_audio_ms`: send start → first non-empty PCM frame
- `leading_silence_ms`: low-energy prefix in the returned PCM (RMS below `--silence-rms`,
  default 200 ≈ −44 dBFS)
- `audible_ttfa_ms` (reported as `latency_ms`): `first_audio_ms + leading_silence_ms`,
  modeling playback that begins when the first PCM frame arrives
- `total_ms`: send start → `finish` event
- `rtf`: `total_ms / audio_ms`
- `text_chars`: character count of the probe text, including punctuation

The primary report is the **Audible TTFA distribution** across probes. Two fits
are also reported:

- **TTFA vs text length**: expected to be nearly flat for streaming TTS
- **Stream time vs text length**: expected to grow with text length, with RTF
  falling as fixed overhead is amortized

`--connect warm` opens the WebSocket before the timer starts and reports the
connection cost separately as `connect_ms`. `--connect cold` includes connection
setup in the timings. Reports keep both, plus the raw trial records in JSON.

### Why ASR uses a duration curve but TTS TTFA does not

The two services sit on opposite sides of the streaming boundary:

- **ASR is non-streaming here.** The whole WAV is uploaded after speech ends and
  the transcript arrives only after the full clip is decoded. Upload size and
  decoding both scale with duration, so duration lands directly on the critical
  path. The observed fit was roughly `latency_ms ≈ 760 + 164 × audio_s`
  (R² = 0.96), while probe-to-probe random noise was much smaller than the
  long-vs-short difference.
- **TTS is streaming.** The server starts returning PCM as soon as the opening
  is synthesized; it does not wait for the whole utterance to finish. TTFA
  therefore depends mostly on connection/service overhead and the opening
  clause, not total text length. Total stream time still scales with length.

A streaming ASR would move transcription work onto the speaking interval and
should greatly reduce the `slope`, leaving mostly end-of-speech tail and
connection overhead. That is the main architectural reason the curve is steep
today.

### Interpreting results

- Cloud latency varies with network path, time of day and provider load.
  Compare A/B runs that are interleaved or taken close together.
- P95 from fewer than ~20 trials per condition is unstable; increase
  `--repeats` before treating tail numbers as meaningful.
- A single run is a sample, not a leaderboard score. Keep the JSON records.

## Probes

Probe manifests are plain TOML:

- `probes/asr.toml` references 12 WAV files in `probes/audio/asr/`, arranged
  with three probes in each default duration band (`0-1.5s`, `1.5-3s`, `3-5s`,
  `5s+`) and varied language/pause/content
- `probes/tts.toml` lists 8 fixed Chinese sentences across short, daily,
  long-clause, story, mixed-script and question categories, spanning 3-44
  characters

Shipped ASR WAVs were synthesized on Windows with built-in SAPI voices and
trimmed to 80 ms of edge padding. They are deterministic fixtures for latency
measurement, not a claim about natural human speech. Replace them with human
recordings of the same `expected` sentences for a more serious accuracy check.

Regenerate the fixtures on Windows:

```bash
python tools/synthesize_asr_probes.py --overwrite
```

Each probe is repeated `--repeats` times. With 8 TTS probes and 12 ASR probes,
the defaults produce 40 TTS and 60 ASR trials.

Empirical variance from a 5-repeat DeepSeek run: ASR within-probe CV was about
21% and the latency-vs-duration slope was large and consistent; TTS within-probe
CV was about 14% while probe-to-probe differences were small (between-probe
stdev about 29 ms). Five repeats is enough to see ~80-110 ms shifts in the
aggregate; use more repeats for tail percentiles or per-bucket P95.

## Roadmap

- **Duplex track**: a small set of scripted full-duplex scenarios (barge-in stop
  latency, backchannel false-interrupt rate, pause handling, self-echo
  suppression) using replayed user audio and measured client-side timing.
- Optional OpenAI-compatible ASR adapter.
- Optional streaming/partial ASR metrics.

## License

MIT. See [LICENSE](LICENSE).
