import asyncio
import io
import wave

from delaybench.adapters.base import DelayBenchError
from delaybench.adapters.fake import FakeASR, FakeTTS
from delaybench.probes import AsrProbe, TtsProbe
from delaybench.report import to_markdown
from delaybench.runner import fake_asr_responses, make_schedule, run_asr, run_tts


def _write_wav(path, rate=16_000, frames=1600):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames)


def _asr_setup(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "a.wav", frames=1600)
    _write_wav(audio_dir / "b.wav", frames=3200)
    probes = [
        AsrProbe(id="a", category="short", expected="你好。", audio="a.wav", language="zh"),
        AsrProbe(id="b", category="long", expected="Please open it.", audio="b.wav", language="en"),
    ]
    return audio_dir, probes


def test_make_schedule_counts_and_seed():
    probes = [TtsProbe(id=str(i), category="x", text="t") for i in range(3)]
    first = make_schedule(probes, repeats=2, seed=42)
    second = make_schedule(probes, repeats=2, seed=42)
    assert first == second
    assert len(first) == 6
    assert sorted(round_index for round_index, _ in first) == [0, 0, 0, 1, 1, 1]
    for probe in probes:
        assert sum(1 for _, p in first if p.id == probe.id) == 2


def test_run_asr_accuracy_and_summary(tmp_path):
    audio_dir, probes = _asr_setup(tmp_path)
    adapter = FakeASR(latency_ms=100.0, responses=fake_asr_responses(probes, audio_dir))
    payload = asyncio.run(
        run_asr(adapter, probes, audio_dir, repeats=3, seed=1, config={"repeats": 3})
    )
    assert payload["track"] == "asr"
    assert payload["benchmark"] == "DelayBench"
    assert len(payload["records"]) == 6
    overall = payload["summary"]["overall"]
    assert overall["n"] == 6
    assert overall["ok"] == 6
    assert overall["errors"] == 0
    assert overall["latency_ms"]["p50_ms"] == 100.0
    assert overall["accuracy"]["mean_error_rate"] == 0.0
    assert overall["accuracy"]["exact_match_rate"] == 1.0
    assert set(payload["summary"]["by_probe"]) == {"a", "b"}
    assert payload["summary"]["by_probe"]["a"]["n"] == 3
    assert set(payload["summary"]["by_category"]) == {"short", "long"}
    curve = payload["summary"]["duration_curve"]
    assert curve["fit"]["n"] == 2
    assert curve["fit"]["slope"] == 0.0
    assert curve["fit"]["intercept"] == 100.0
    assert len(curve["points"]) == 2
    assert [p["audio_s"] for p in curve["points"]] == [0.1, 0.2]
    assert len(curve["buckets"]) == 1
    assert curve["buckets"][0]["bucket"] == "0-1.5s"


def test_run_asr_records_errors():
    # Build a tiny self-contained setup in a temporary directory.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        audio_dir = root / "audio"
        audio_dir.mkdir()
        _write_wav(audio_dir / "a.wav")
        probes = [AsrProbe(id="a", category="short", expected="你好", audio="a.wav")]

        class BrokenASR:
            name = "broken:asr"

            async def transcribe(self, wav_bytes):
                raise DelayBenchError("provider down")

            async def aclose(self):
                return None

        payload = asyncio.run(run_asr(BrokenASR(), probes, audio_dir, repeats=2, seed=0, warmup=1))
    overall = payload["summary"]["overall"]
    assert overall["n"] == 2
    assert overall["ok"] == 0
    assert overall["errors"] == 2
    assert overall["latency_ms"]["n"] == 0
    assert "provider down" in payload["records"][0]["error"]


def test_run_tts_warm_and_cold():
    probes = [
        TtsProbe(id="short", category="short", text="你好。"),
        TtsProbe(id="long", category="long", text="今天天气不错。"),
    ]
    warm = asyncio.run(
        run_tts(
            FakeTTS(first_audio_ms=20.0, leading_silence_ms=10.0, connect_ms=30.0, connect_mode="warm"),
            probes,
            repeats=2,
            seed=0,
        )
    )
    assert warm["track"] == "tts"
    assert len(warm["records"]) == 4
    overall = warm["summary"]["overall"]
    assert overall["ok"] == 4
    assert overall["latency_ms"]["p50_ms"] == 30.0
    assert overall["first_audio_ms"]["p50_ms"] == 20.0
    assert overall["leading_silence_ms"]["p50_ms"] == 10.0
    assert overall["connect_ms"]["p50_ms"] == 30.0
    assert all(r["text_chars"] > 0 for r in warm["records"])
    curve = warm["summary"]["length_curve"]
    assert len(curve["points"]) == 2
    assert curve["fit_total_ms"]["slope"] > 0

    cold = asyncio.run(
        run_tts(
            FakeTTS(first_audio_ms=20.0, leading_silence_ms=10.0, connect_ms=30.0, connect_mode="cold"),
            probes,
            repeats=1,
            seed=0,
        )
    )
    assert cold["summary"]["overall"]["latency_ms"]["p50_ms"] == 60.0
    assert cold["summary"]["overall"]["first_audio_ms"]["p50_ms"] == 50.0


def test_reports_render(tmp_path):
    audio_dir, probes = _asr_setup(tmp_path)
    adapter = FakeASR(responses=fake_asr_responses(probes, audio_dir))
    asr_payload = asyncio.run(run_asr(adapter, probes, audio_dir, repeats=1, seed=0))
    asr_md = to_markdown(asr_payload)
    assert "# DelayBench — ASR" in asr_md
    assert "## Latency vs audio duration" in asr_md
    assert "### Duration buckets" in asr_md
    assert "### Curve points" in asr_md
    assert "## Overall aggregate (secondary)" in asr_md
    assert "Exact match" in asr_md
    assert "| a | 0.10 | 1 |" in asr_md

    tts_payload = asyncio.run(
        run_tts(FakeTTS(), [TtsProbe(id="short", category="short", text="你好。")], repeats=1, seed=0)
    )
    tts_md = to_markdown(tts_payload)
    assert "# DelayBench — TTS" in tts_md
    assert "## Audible TTFA distribution" in tts_md
    assert "## TTFA vs text length" in tts_md
    assert "## Stream time vs text length" in tts_md
    assert "Audible TTFA P50" in tts_md
    assert "| short | 3 | 1 |" in tts_md


def test_report_lists_errors(tmp_path):
    audio_dir, probes = _asr_setup(tmp_path)

    class BrokenASR:
        name = "broken"

        async def transcribe(self, wav_bytes):
            raise RuntimeError("upstream exploded")

        async def aclose(self):
            return None

    payload = asyncio.run(run_asr(BrokenASR(), probes, audio_dir, repeats=1, seed=0))
    md = to_markdown(payload)
    assert "## Errors" in md
    assert "upstream exploded" in md
