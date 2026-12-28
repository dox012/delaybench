# humandelaybench — human latency baselines

Four standalone browser demos that treat a person as the system under test and
measure their latency with the Web Audio API + microphone. Pure local, no
third-party Python dependencies (served by `simple_page_server.py`).

| Demo | File | Port | Measures |
|---|---|---:|---|
| 反应速度 | `reaction_demo.html` | 8768 | 听到提示音 → 按空格 / 开口发声（P50/P95，抢跑不计） |
| 人类 TTS | `human_tts_demo.html` | 8769 | 文字出现 → 开口首音（Human TTFA）、读完耗时、语速、RTF；文本来自 `probes/tts.toml` |
| 人类 ASR（听后复述） | `human_asr_demo.html` | 8770 | 音频开始 → 开口复述（首声）、音频结束 → 复述结束（尾延迟）、CER/WER（本地模型自动打分）；音频来自 `probes/asr.toml` |
| 对话响应 | `human_dialog_demo.html` | 8771 | 对方说完 → 你开口回应（响应启动延迟，含抢话负值）、回应时长；支持「自由回应 / 固定回应（只答「好的」）」两种模式拆解思考与发声启动；提示来自 `probes/asr.toml` |

## Run

From the repository root:

```bash
python tools/humandelaybench/reaction_demo_server.py      # http://127.0.0.1:8768/
python tools/humandelaybench/human_tts_demo_server.py     # http://127.0.0.1:8769/
python tools/humandelaybench/human_asr_demo_server.py     # http://127.0.0.1:8770/
python tools/humandelaybench/human_dialog_demo_server.py  # http://127.0.0.1:8771/
```

Each accepts `--host` / `--port`. Need a Chromium-based browser (or Firefox)
on `http://127.0.0.1` for microphone access; wear headphones for the demos
that play audio while listening (TTS / ASR / dialog) so speaker output does
not leak into the microphone.

## Notes

- `human_asr_demo_server.py` POSTs the repetition recording to `/api/score`,
  which uses the local `zipformer-multilingual-2025-02-10` model (from
  `models/`, installed via `tools/fetch_oss_models.py` + `sherpa-onnx`) to
  transcribe and score CER/WER; if the model is missing the page still runs
  but scoring fails with a clear message.
- Latency is browser-grade: audio output is compensated with
  `AudioContext.outputLatency`, but sound-card and microphone jitter is tens
  of milliseconds.
- All data stays on the machine; nothing is uploaded.
