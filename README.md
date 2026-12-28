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
8. **No key in reports or command line.** Credentials are read from a config
   file (`delaybench.toml`, `--config PATH`, or `.env`) or the
   `DEEPSEEK_API_KEY` environment variable; they are never written to reports,
   logs, or passed as command-line arguments.

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

# Optional: local CPU streaming ASR and local CPU TTS via sherpa-onnx
pip install -e ".[sherpa]"
# Optional: MOSS-TTS-Nano native streaming TTS (onnxruntime + sentencepiece)
pip install -e ".[moss]"
# Optional: M5-TTS-50M ONNX streaming TTS (onnxruntime + scipy + soundfile + tokenizers)
pip install -e ".[m5]"
```

## Quick start

Offline smoke test (deterministic fake provider):

```bash
delaybench tts --provider fake --repeats 2
delaybench asr --provider fake --repeats 1
```

Configure the DeepSeek API key in a local config file (gitignored
`delaybench.toml`) or via the environment:

```toml
# delaybench.toml
[deepseek]
api_key = "sk-..."
base_url = "https://api.deepseek.com"   # optional
```

```bash
delaybench tts --repeats 5 --connect warm
delaybench asr --repeats 5 --warmup 1
# optional explicit config file (TOML or .env):
delaybench tts --config path/to/delaybench.toml --repeats 5
```

Credential resolution order: explicit `--config PATH` (or `DELAYBENCH_CONFIG`)
→ `DEEPSEEK_API_KEY` environment variable → default config files
`delaybench.toml`, `.delaybench.toml`, `.env` in the project root / current
directory, then `~/.config/delaybench/config.toml` (and
`%APPDATA%/delaybench/config.toml`). `.env` files use
`DEEPSEEK_API_KEY=...`; TOML files use `[deepseek] api_key = "..."` (or
top-level `deepseek_api_key`). `delaybench.toml` and `.env` are gitignored.

Outputs default to `results/tts.json` + `results/tts.md` and
`results/asr.json` + `results/asr.md`.

Run local CPU streaming ASR with sherpa-onnx (no API key, no network during the
run). Download a streaming model directory from the
[sherpa-onnx pre-trained models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html)
docs, for example the X-ASR zh-en streaming Zipformer:

```bash
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2
tar xjf sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2
delaybench asr --provider sherpa-onnx \
  --model-dir sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05 \
  --repeats 5
```

The model directory must contain `tokens.txt` plus `encoder*.onnx`,
`decoder*.onnx` and (for transducer models) `joiner*.onnx`. Streaming
transducer and streaming paraformer exports are auto-detected; if both int8 and
fp32 files are present, `--precision auto` prefers `.int8.onnx`.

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
| `--provider sherpa-onnx` | Local CPU streaming ASR (ASR track only) |
| `--model-dir PATH` | sherpa-onnx model directory (required for `sherpa-onnx`) |
| `--precision auto\|int8\|fp32` | Model file precision (`auto` prefers int8) |
| `--model-type auto\|transducer\|paraformer` | sherpa-onnx model family (default auto) |
| `--num-threads N` | ONNX Runtime intra-op threads (default 2) |
| `--decoding-method greedy_search\|modified_beam_search` | Streaming decoder method |
| `--feed-ms MS` | Audio chunk size fed to the recognizer (default 20) |
| `--unpaced` | Feed audio as fast as possible instead of real-time pacing |
| `--tail-padding-s S` | Trailing silence flushed after input ends (default 1.2) |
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

### Live ASR demo (microphone + optional DeepSeek ASR)

`tools/live_demo_server.py` serves a single-page microphone ASR UI at
`http://127.0.0.1:8767/` with one engine selector:

- **本地流式 ASR（sherpa-onnx，CPU）** — captures the browser microphone,
  resamples to 16 kHz mono PCM in 100 ms chunks and streams them over
  WebSocket to a local sherpa-onnx `OnlineRecognizer`. Partial transcripts
  update while you speak; 「结束本句」 confirms the sentence (with 1.2 s tail
  silence flush) and keeps listening. Models under `models/` are listed
  automatically; a cached X-ASR 480ms int8 model is also detected. Audio never
  leaves the machine.
- **DeepSeek ASR（云端，一次性，可选）** — records the same microphone input;
  clicking 「结束本句」 uploads the recorded 16 kHz mono WAV and shows the full
  transcript plus end-to-end latency, audio duration and latency/audio ratio.
  DeepSeek ASR is one-shot/non-streaming (no partial text). The API key is read
  from `delaybench.toml` / `--config` / `.env` / `DEEPSEEK_API_KEY` and is
  never sent to the browser.

```bash
python tools/live_demo_server.py            # http://127.0.0.1:8767/
python tools/live_demo_server.py --port 8767 --config delaybench.toml
```

The underlying WebSocket also accepts `deepseek_probe` / `deepseek_audio`
commands, and HTTP helpers `GET /api/config`, `GET /api/probe?id=PROBE_ID`,
`GET /models` are available for scripting. A browser on `http://127.0.0.1` may
use the microphone without HTTPS.

### Human latency demos (standalone, browser-only)

Four small standalone demos collect **human baselines** with the same browser
microphone/timing techniques; all live in `tools/humandelaybench/`, use only
the Python standard library (`simple_page_server.py`) and run fully locally.

```bash
python tools/humandelaybench/reaction_demo_server.py      # http://127.0.0.1:8768/
python tools/humandelaybench/human_tts_demo_server.py     # http://127.0.0.1:8769/
python tools/humandelaybench/human_asr_demo_server.py     # http://127.0.0.1:8770/
python tools/humandelaybench/human_dialog_demo_server.py  # http://127.0.0.1:8771/
```

**Human reaction speed (`reaction_demo.html`)**: after a random 1.2–2.8 s
wait it plays an 880 Hz beep; the user reacts by pressing Space or, in voice
mode, by starting to speak (AudioWorklet onset detection after a ~0.6 s
ambient-noise calibration). Early reactions are counted as false starts and
retried; valid trials report P50, P95, min/max, per-trial times, and a
comparison with the locally measured streaming ASR EOS→complete P50 values and
the ~200 ms conversational turn-gap reference. Timing compensates for
`AudioContext.outputLatency` but remains browser-grade (tens of ms of
sound-card/mic jitter), not a lab-grade measurement.

**Human TTS latency (`human_tts_demo.html`)**: treats the person as a
"TTS engine". The page serves the Chinese TTS probe sentences from
`probes/tts.toml` (`GET /api/texts`); after a random 0.7–1.4 s 「准备…」 delay
a sentence appears and the user reads it aloud immediately. AudioWorklet onset
and end-of-speech detection (0.9 s trailing silence) measure **首音延迟 (Human
TTFA)** = text shown → first voiced sound, **读完耗时** = text shown → last
voiced sound, speech rate (chars/s) and RTF (total / speech time). It reports
P50/P95 plus a per-sentence table and compares with the DeepSeek TTS reference
(measured audible TTFA P50 ≈ 1373 ms, total P50 ≈ 1606 ms, RTF P50 ≈ 0.44) and
points at `tools/tts_demo_server.py` for machine TTS runs.

**Human ASR latency (`human_asr_demo.html`)**: treats the person as an
"ASR engine" using a **listen-and-repeat (shadowing)** task instead of typing,
so keyboard/IME speed does not pollute the latency. The page serves the
DelayBench ASR probe set from `probes/asr.toml` (`GET /api/probes`) and the
probe WAVs (`/audio/asr/<name>`); each prompt plays once through Web Audio
while the microphone is captured through an AudioWorklet (after a ~0.6 s
ambient-noise calibration); the user repeats immediately, overlapping the
audio or after it ends, and stops naturally (~0.9 s trailing silence). Metrics
mirror the machine ASR benchmark: **首声延迟** = audible audio start → mic
onset, **尾延迟 (EOS→repeat end)** = audio end → last voiced sample (0 and
marked 「语音中完成」 if finished before the audio ends), plus the repetition
recording (16 kHz mono PCM) POSTed to `/api/score`, which transcribes it with
the local `zipformer-multilingual-2025-02-10` streaming model (2.4 s trailing
silence flush) and scores CER (zh) / WER (en) with the same normalization as
`delaybench.accuracy`. Headphones are recommended so the probe audio does not
leak into the microphone. Results show P50/P95, exact-match rate, mean error
rate, per-probe table, and references to the locally measured streaming-model
EOS/first-partial latencies and the DeepSeek ASR run. Human repetition includes
speech planning and articulation, and the judge model adds its own ~0–1%
error, so the numbers are a scale reference rather than like-for-like.

**Human dialog response latency (`human_dialog_demo.html`)**: measures the
turn-taking gap in a spoken exchange. Prompts are the same `probes/asr.toml`
utterances (`GET /api/prompts`, `/audio/asr/<name>`); each plays once and the
user replies naturally in their own words (no fixed answer, no typing). The
AudioWorklet detects the first voiced sample (after a ~0.6 s ambient-noise
calibration) and end of speech (~0.9 s silence). Metrics: **响应启动延迟** =
prompt audio end → response onset (signed; negative = user started before the
prompt finished, counted as overlap/barge-in), **回应时长**, and total
completion from prompt end to response end. Two reply modes support latency
decomposition: **自由回应** (answer naturally) and **固定回应** (always reply
just 「好的」, isolating prompt-end detection + vocal onset without content
planning; the fixed−free difference approximates thinking/formulation time).
Results show P50/P95, overlap count, a per-prompt table, the ~200 ms
conversational turn-gap reference and machine references (streaming ASR EOS
P50, DeepSeek ASR / TTS). Headphones are recommended to avoid speaker leakage
into the microphone.

### Live TTS demo (local server)

`tools/tts_demo_server.py` serves a single-page UI at
`http://127.0.0.1:8766/`. Type or pick text and click 「合成并播放」: the local
server streams PCM16 24 kHz mono chunks from the provider over WebSocket as
they arrive, and the page schedules them through Web Audio as soon as the first
chunk arrives. The page shows the browser-observed time to the first PCM chunk
next to the DelayBench server metrics (first audio, leading silence, audible
TTFA, total stream time, RTF), keeps a history with replay, and 「停止」 cancels
both playback and the upstream stream.

The default `deepseek` provider streams from DeepSeek TTS and reads the key
from the config file (`delaybench.toml`, `--config PATH`, or `.env`) or the
`DEEPSEEK_API_KEY` environment variable; the key is never sent to the browser.
The server logs only the credential source (config path or `environment`), not
the key. With `--deepseek-transport auto` (default) it tries the documented
WebSocket endpoint first and automatically falls back to
`POST /v1/tools/tts` (chunked PCM response streaming) if the WebSocket
handshake/connect fails before audio starts; `websocket` and `http` force one
transport. The page status and history record which transport was used. Each
synthesis opens a fresh connection, so connection setup is included in
first-audio latency and reported separately as `connect_ms`. Without a key, or
with `--provider tone`, an offline sine-tone placeholder is available to
exercise the streaming and playback path; it is not speech.

```bash
# Uses ./delaybench.toml (or --config PATH / DEEPSEEK_API_KEY)
python tools/tts_demo_server.py      # http://127.0.0.1:8766/
python tools/tts_demo_server.py --port 8766 --voice stella
python tools/tts_demo_server.py --config path/to/delaybench.toml
```

#### Local CPU TTS provider (sherpa-onnx)

Pass `--local-model-dir PATH` to load a specific sherpa-onnx offline TTS model
on CPU, or let the server **auto-discover** local TTS models under `models/`
and `~/.cache/delaybench/models/` (plus any `--models-dir` roots). Requires the
`sherpa` extra: `sherpa-onnx` + `numpy`. Supported layouts (auto-detected,
`--local-model-type` overrides): **VITS, Piper, Matcha, Kokoro, Kitten,
Supertonic, Pocket TTS** and **ZipVoice**. Matcha/ZipVoice vocoders are also
looked up in the model directory's parent; ASR model directories are ignored.
Discovered models are ordered Matcha → Piper → VITS → Kokoro → Kitten →
Supertonic → Pocket → ZipVoice, and the first one is the default
(`--local-model ID` picks another).

When several local models are available, the page shows a 「本地模型」 dropdown.
The default model is preloaded at startup; switching models loads the selected
model in the background (about 1–2 s the first time) and caches it for later
switches. Every model runs in a worker thread and forwards chunks to the
browser as `OfflineTts.generate` produces them; synthesis is serialized per
model instance; `connect_ms` is 0 for this provider. When `--provider auto` is
used, the default is DeepSeek if a DeepSeek key is configured, otherwise local
if available, otherwise MOSS, otherwise tone.

These models are **offline TTS**, not native streaming synthesis: the model
generates an utterance (or sentence) chunk by chunk and the callback delivers
each finished chunk to the browser immediately. Short sentences are often a
single chunk; first-audio latency is the time until the first generated chunk
is ready, which is why fast models such as Matcha still feel instant on CPU.

```bash
# Auto-discover models already unpacked under models/ or ~/.cache/delaybench/models/
python tools/tts_demo_server.py
# Optional: add another model root, or choose the default model id
python tools/tts_demo_server.py --models-dir D:\my_tts_models --local-model kokoro-multi-lang-v1_0

# VITS (Chinese, 22.05 kHz, many speakers; e.g. vits-zh-hf-theresa)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-zh-hf-theresa.tar.bz2
tar xjf vits-zh-hf-theresa.tar.bz2
python tools/tts_demo_server.py --local-model-dir vits-zh-hf-theresa

# Matcha (Chinese, 22.05 kHz; needs the separate vocoder)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-baker.tar.bz2
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx
tar xjf matcha-icefall-zh-baker.tar.bz2
python tools/tts_demo_server.py --local-model-dir matcha-icefall-zh-baker \
  --local-vocoder vocos-22khz-univ.onnx

# Kokoro multilingual (Chinese + English, 24 kHz)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2
tar xjf kokoro-multi-lang-v1_0.tar.bz2
python tools/tts_demo_server.py --local-model-dir kokoro-multi-lang-v1_0 \
  --local-voice "speaker 47"

# Supertonic int8 (en/ko/es/pt/fr, 44.1 kHz; --local-lang selects language,
# --local-steps N controls flow steps; default 8)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2
tar xjf sherpa-onnx-supertonic-tts-int8-2026-03-06.tar.bz2
python tools/tts_demo_server.py --local-model-dir sherpa-onnx-supertonic-tts-int8-2026-03-06 --local-lang en

# Pocket TTS int8 (voice cloning; reference audio auto-picked from test_wavs/)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
tar xjf sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
python tools/tts_demo_server.py --local-model-dir sherpa-onnx-pocket-tts-int8-2026-01-26

# Kitten nano int8 (English, 8 voices, 24 kHz; sherpa-onnx 2.x needs a lexicon)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_8-int8.tar.bz2
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
tar xjf kitten-nano-en-v0_8-int8.tar.bz2
mv lexicon-en-us.txt kitten-nano-en-v0_8-int8/
python tools/tts_demo_server.py --local-model-dir kitten-nano-en-v0_8-int8

# ZipVoice distill int8 (zh-en zero-shot voice cloning; 24 kHz vocoder required)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx
tar xjf sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
python tools/tts_demo_server.py --local-model-dir sherpa-onnx-zipvoice-distill-int8-zh-en-emilia \
  --local-vocoder vocos_24khz.onnx

# Piper Chinese (use a sherpa-onnx package that ships lexicon.txt, e.g. xiao_ya)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium.tar.bz2
tar xjf vits-piper-zh_CN-xiao_ya-medium.tar.bz2
python tools/tts_demo_server.py --local-model-dir vits-piper-zh_CN-xiao_ya-medium
```

Notes on the newer families:

- **Piper / Kitten**: sherpa-onnx 2.x removed the built-in espeak-ng frontend,
  so `espeak-ng-data/` alone is not enough. Piper packages need a shipped
  `lexicon.txt` (e.g. `vits-piper-zh_CN-xiao_ya-medium`; the raw upstream
  `zh_CN-huayan-medium` package has no lexicon and will fail), and Kitten needs
  `lexicon-en-us.txt` in its model directory.
- **Supertonic**: `generate` needs a `GenerationConfig` with
  `extra["lang"]`; the server passes `--local-lang` (default `en`) and
  `--local-steps` (default 8; 2–4 is faster and still intelligible).
- **Pocket TTS / ZipVoice**: zero-shot voice cloning need a reference clip;
  the server auto-picks the first WAV in the model's `test_wavs/` (or
  `--local-reference-audio`). ZipVoice also needs the matching transcript,
  auto-read from `test_wavs/prompt.txt` (or `--local-reference-text`).
- The page auto-selects an English sample when a Kitten/Pocket/Supertonic
  model is loaded; Piper/ZipVoice work with the Chinese samples.

Other local options: `--local-threads N` (default 4; raise to 8 for heavier
models like Kokoro on multicore CPUs), `--local-speed S` (default 1.0),
`--local-voice "speaker N"` (default speaker for the default model),
`--local-lang`, `--local-steps`, `--local-reference-audio`,
`--local-reference-text`, `--local-data-dir`, `--local-dict-dir`,
`--local-rule-fsts` (defaults auto-discover `espeak-ng-data/`, `dict/` and all
`*.fst` in the model directory), `--models-dir PATH` (extra auto-discovery
root, repeatable) and `--local-model ID` (default model when several are
available).

Voice selection:

- The dropdown lists all speakers when a model has at most 64 speakers
  (Kokoro v1.0 has 54), otherwise the first 20 (`speaker 0`, ...).
  `--local-voice "speaker N"` sets the default and can pick any valid ID
  (for example VITS `vits-zh-hf-theresa` has 804 speakers).
- For `kokoro-multi-lang-v1_0`, speaker 0 is an **English** voice. Chinese
  voices are `speaker 45–48` (female) and `speaker 49–52` (male); the demo
  defaults to `speaker 47` (`zf_xiaoxiao`). Picking speaker 0 for Chinese text
  gives a noticeably foreign pronunciation.
- `matcha-icefall-zh-baker` is a single clean Chinese voice and the fastest
  model in the smoke tests; VITS `vits-zh-hf-theresa` has many speakers whose
  timbre varies.
- `kokoro-int8-multi-lang-v1_1` (103 speakers) is also auto-detected: 0–2 are
  English, 3–57 Chinese female (`speaker 3` = `zf_001` is the default), and
  58–102 Chinese male. On the test machine its int8 ONNX export was much
  slower than v1.0 (RTF > 1 at 4 threads); benchmark before preferring it.

#### MOSS-TTS-Nano provider (native streaming, ONNX CPU)

MOSS-TTS-Nano (OpenMOSS) is a native streaming autoregressive TTS model
(audio tokenizer + ~100M LLM). The demo exposes it as the `moss` provider: it
decodes audio tokens frame-by-frame and streams 48 kHz PCM chunks immediately
(the server downmixes its stereo output to mono for the browser). It supports
18 built-in voices (`Junhao` is the default; use `--moss-voice NAME`) and
Chinese/English/other languages without reference audio.

The pure ONNX/numpy runtime from OpenMOSS is vendored as
`tools/moss_ort_runtime.py` (Apache-2.0), so torch and WeTextProcessing are
not required; text is encoded with SentencePiece and phrase splitting is done
by the demo backend. Install `onnxruntime` and `sentencepiece`
(`pip install -e ".[moss]"`), place the HuggingFace ONNX repos under
`~/.cache/delaybench/models/moss-tts-nano/{MOSS-TTS-Nano-100M-ONNX,MOSS-Audio-Tokenizer-Nano-ONNX}`
(auto-detected) or pass `--moss-model-dir PATH`.

```bash
python tools/tts_demo_server.py \
  --moss-model-dir ~/.cache/delaybench/models/moss-tts-nano \
  --moss-voice Junhao --moss-threads 4
```

Other MOSS options: `--moss-sample-mode fixed|greedy|full` (default `fixed`),
`--moss-threads N` (default 4), `--moss-voice NAME`; `--provider moss` makes
it the default provider. The page selects the provider `MOSS-TTS-Nano（本地流式 CPU）`
and its voice list comes from the manifest.

#### M5-TTS-50M provider (ONNX CPU streaming)

M5-TTS (ASLP-lab) is a 50M-parameter multilingual/multi-dialect LM with
zero-shot voice cloning and CPU streaming. The demo integrates the pure ONNX
path (`ASLP-lab/M5-TTS-50M-ONNX`) in `tools/m5_tts_backend.py`: it uses the
cached codec decoder, tokenizer and ONNX Runtime directly (no torch or
WeTextProcessing; target text is passed through without TN normalization).
The ONNX checkpoint supports reference-based cloning only, so the `m5` provider
has one fixed voice (`reference`) cloned from the reference WAV/transcript.

Download the ONNX files into `~/.cache/delaybench/models/m5-tts-50m-onnx/`:
`manifest.json`, `tokenizer.json`, `text_embeddings.npy`, `audio_embeddings.npy`,
`backbone.onnx`, `depth_frame.onnx`, `codec_encoder.onnx`,
`codec_decoder_cached.onnx`, `codec_cached.json`, plus a reference WAV
(default `<model-dir>/reference.wav`; the upstream
`assets/aslp_default_voice.wav` with transcript
`猪携带该疾病，然后通过蚊子传染给人类。` is used as the default).
`tokenizers` must be `0.22.x` (1.x changed the API incompatibly).

```bash
pip install -e ".[m5]"
python tools/tts_demo_server.py \
  --m5-model-dir ~/.cache/delaybench/models/m5-tts-50m-onnx \
  --m5-threads 4 --m5-lang Chinese
```

Options: `--m5-prompt-wav PATH`, `--m5-prompt-text TEXT` (reference cloning),
`--m5-lang Chinese|English|German|French|Japanese|Korean`, `--m5-seed N`
(default 1234), `--m5-threads N` (default 4); `--provider m5` selects it as the
default provider. Output is 24 kHz mono PCM streamed in ~0.22–0.32 s chunks.
On the test machine (4 threads) first audio was ~0.4 s, RTF ~0.83–0.88, and
leading silence varied (0.13–0.52 s); MOSS-TTS-Nano remains lower latency on
this CPU, while M5-TTS is reported to have lower content error.

### End-to-end voice chat demo (local Zipformer + DeepSeek Flash + local MOSS-TTS-Nano)

`tools/voice_chat_demo_server.py` serves `http://127.0.0.1:8772/`: a full-duplex-style
turn-based voice loop that runs **entirely on CPU for the speech models**:

1. browser microphone → 16 kHz PCM → local streaming Zipformer ASR
   (`--model zipformer-multilingual-2025-02-10` by default, `--threads 4`);
   auto-endpoints after 0.8 s of silence (configurable 0.6/0.8/1.0 s) or on
   「结束本句」;
2. final transcript → DeepSeek Chat Completions streaming
   (`--llm-model deepseek-flash`, `thinking: {type: disabled}` by default for
   low TTFT; key from `delaybench.toml` / `DEEPSEEK_API_KEY` / `--config`);
3. when the LLM answer completes, it is sent in ONE piece to the local
   **MOSS-TTS-Nano** ONNX streaming backend (`--moss-voice Junhao`,
   `--moss-threads 4`), which streams PCM chunks continuously (one stream call
   per answer avoids inter-segment gaps / prosody resets that caused audible
   stuttering in an earlier per-clause streaming version);
4. browser plays PCM chunks back-to-back with Web Audio (first chunk scheduled
   with an 80 ms jitter buffer so irregular chunk arrivals do not underrun),
   then automatically resumes listening after playback.

The page also has provider selectors for A/B comparison: ASR = local streaming
Zipformer or **DeepSeek ASR** (one-shot upload to `/v1/tools/asr`); TTS = local
**MOSS-TTS-Nano** or **DeepSeek TTS** (streaming WebSocket
`/v1/tools/tts?voice_id=stella&format=pcm`, `--deepseek-voice`). Each timing row
shows the engine pair plus the TTS connect/startup column.

The page shows the conversation, per-turn timing breakdown and P50/P95
(`说完→助手首音`, `断句→首音`, server `断句→首包`, `ASR 收尾`, `LLM 首字`,
`LLM 首片`, `TTS 首包`, `TTS 总耗时`, `音频 / RTF`). Server-side breakdown
measured from `end_turn`: streaming ASR flush completes in ~1 ms (decoding
happened live), MOSS-TTS-Nano first PCM chunk ~160–200 ms (RTF ~0.5–0.9),
so the local speech parts add ~0.2–0.4 s on top of the LLM time. Total
end-to-end from the user's last word includes the silence-endpointing wait.

Setup: `pip install -e ".[moss]"` (onnxruntime + sentencepiece) and put the
MOSS ONNX repos under `~/.cache/delaybench/models/moss-tts-nano/`:
`OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX` and
`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` (`--moss-model-dir PATH`).

```bash
python tools/voice_chat_demo_server.py                 # http://127.0.0.1:8772/
python tools/voice_chat_demo_server.py --llm-model deepseek-flash --model zipformer-small-ctc-zh-2025-04-01
python tools/voice_chat_demo_server.py --config delaybench.toml
```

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

#### Streaming ASR (`--provider sherpa-onnx`)

The sherpa-onnx adapter feeds each WAV into `OnlineRecognizer` in 20 ms chunks
(`--feed-ms`), paced against the wall clock by default (`--unpaced` disables
pacing). The ASR duration curve above then uses `latency_ms` from the end of
the audio feed to the final transcript, which should be nearly flat with audio
duration. The report adds a **Streaming measurements** section with:

- `first_text_ms`: start of audio → first non-empty partial result (or the
  final transcript if no partial appeared before the end of audio). Bounded
  below by the model's built-in chunk size (e.g. 160 / 480 / 960 ms)
- `eos_to_final_ms` (reported as `latency_ms`): end of the real audio feed →
  final transcript, including tail padding and final decode
- `compute_ms` / `rtf`: wall time inside `decode_stream` calls and the ratio to
  audio duration
- `partial_updates`: number of times the non-empty partial text changed

The default `--tail-padding-s 1.2` is sized for X-ASR; shorter padding (for
example 0.66 s) can drop the last character(s) of an utterance. These timings
are client-side decode timings only; they exclude microphone capture, VAD
endpointing and playback.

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

## License

MIT. See [LICENSE](LICENSE).
