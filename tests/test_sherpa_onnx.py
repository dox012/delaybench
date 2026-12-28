import asyncio
import io
import time
import wave

import pytest

from delaybench.adapters.base import DelayBenchError
from delaybench.adapters.fake import FakeASR
from delaybench.adapters.sherpa_onnx import (
    SherpaOnnxStreamingASR,
    discover_model_files,
)
from delaybench.probes import AsrProbe
from delaybench.report import to_markdown
from delaybench.runner import run_asr


def _wav_bytes(seconds: float = 0.3, rate: int = 16_000) -> bytes:
    frames = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x01" * frames)
    return buf.getvalue()


class _FakeStream:
    def __init__(self):
        self.samples = 0
        self.ready = False
        self.finished = False
        self.text = ""
        self.accepted = []

    def accept_waveform(self, rate, waveform):
        self.samples += len(waveform)
        self.accepted.append(len(waveform))
        self.ready = True

    def input_finished(self):
        self.finished = True


class _FakeRecognizer:
    """Minimal OnlineRecognizer stand-in driven by accepted sample counts."""

    def __init__(self, text_at: int = 2000, final_text: str = "你好。"):
        self.text_at = text_at
        self.final_text = final_text
        self.streams = []

    def create_stream(self):
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream):
        return stream.ready

    def decode_stream(self, stream):
        stream.ready = False
        if stream.finished:
            stream.text = self.final_text
        elif stream.samples >= self.text_at:
            stream.text = self.final_text.split("。")[0]

    def get_result(self, stream):
        return stream.text


def _touch(path):
    path.write_bytes(b"fake")


def test_discover_model_files_prefers_int8_and_falls_back(tmp_path):
    _touch(tmp_path / "tokens.txt")
    _touch(tmp_path / "encoder-epoch-99-avg-1.onnx")
    _touch(tmp_path / "encoder-epoch-99-avg-1.int8.onnx")
    _touch(tmp_path / "decoder.onnx")
    _touch(tmp_path / "decoder.int8.onnx")
    _touch(tmp_path / "joiner.onnx")
    _touch(tmp_path / "joiner.int8.onnx")

    auto = discover_model_files(tmp_path)
    assert auto.model_type == "transducer"
    assert auto.encoder.name.endswith(".int8.onnx")
    assert auto.decoder.name.endswith(".int8.onnx")
    assert auto.joiner is not None and auto.joiner.name.endswith(".int8.onnx")

    fp32 = discover_model_files(tmp_path, precision="fp32")
    assert fp32.encoder.name == "encoder-epoch-99-avg-1.onnx"
    assert fp32.decoder.name == "decoder.onnx"
    assert fp32.joiner is not None and fp32.joiner.name == "joiner.onnx"


def test_discover_model_files_paraformer_and_errors(tmp_path):
    _touch(tmp_path / "tokens.txt")
    _touch(tmp_path / "encoder.onnx")
    _touch(tmp_path / "decoder.onnx")

    files = discover_model_files(tmp_path)
    assert files.model_type == "paraformer"
    assert files.joiner is None

    with pytest.raises(DelayBenchError, match="joiner"):
        discover_model_files(tmp_path, model_type="transducer")

    with pytest.raises(DelayBenchError, match="int8"):
        discover_model_files(tmp_path, precision="int8")

    (tmp_path / "tokens.txt").unlink()
    with pytest.raises(DelayBenchError, match="tokens.txt"):
        discover_model_files(tmp_path)

    with pytest.raises(DelayBenchError, match="model directory not found"):
        discover_model_files(tmp_path / "nope")


def test_adapter_requires_model_or_recognizer():
    with pytest.raises(DelayBenchError, match="model_dir"):
        SherpaOnnxStreamingASR()


def test_streaming_unpaced_metrics():
    recognizer = _FakeRecognizer(text_at=2000, final_text="你好。")
    adapter = SherpaOnnxStreamingASR(
        recognizer=recognizer,
        feed_ms=100.0,
        realtime=False,
        tail_padding_s=0.1,
    )
    assert adapter.name == "sherpa-onnx:streaming-transducer"
    result = asyncio.run(adapter.transcribe(_wav_bytes(0.5)))
    assert result.text == "你好。"
    st = result.streaming
    assert st is not None
    assert st["chunks"] == 5
    assert st["first_text_ms"] is not None and st["first_text_ms"] >= 0.0
    assert st["eos_to_final_ms"] == result.latency_ms
    assert st["eos_to_final_ms"] >= 0.0
    assert st["compute_ms"] >= 0.0
    assert st["rtf"] is not None and st["rtf"] >= 0.0
    assert st["partial_updates"] >= 1
    # 5 real chunks + 1 tail padding chunk
    stream = recognizer.streams[0]
    assert len(stream.accepted) == 6
    assert stream.finished is True


def test_streaming_realtime_paces_audio_feed():
    recognizer = _FakeRecognizer(text_at=3200, final_text="你好。")
    adapter = SherpaOnnxStreamingASR(
        recognizer=recognizer,
        feed_ms=100.0,
        realtime=True,
        tail_padding_s=0.0,
    )
    t0 = time.perf_counter()
    result = asyncio.run(adapter.transcribe(_wav_bytes(0.3)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    st = result.streaming
    assert st is not None
    assert st["chunks"] == 3
    assert elapsed_ms >= 250.0
    # Text appears on the chunk fed at ~100 ms, so first text cannot be instant.
    assert st["first_text_ms"] is not None and st["first_text_ms"] >= 70.0


def test_streaming_run_asr_summary_and_report(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "a.wav").write_bytes(_wav_bytes(0.3))
    probe = AsrProbe(
        id="a", category="short", expected="你好。", audio="a.wav", language="zh"
    )
    adapter = SherpaOnnxStreamingASR(
        recognizer=_FakeRecognizer(text_at=2000, final_text="你好。"),
        feed_ms=100.0,
        realtime=False,
        tail_padding_s=0.1,
    )
    payload = asyncio.run(
        run_asr(adapter, [probe], audio_dir, repeats=2, seed=0, config={"feed_ms": 100})
    )
    assert len(payload["records"]) == 2
    rec = payload["records"][0]
    assert rec["ok"] is True
    assert rec["text"] == "你好。"
    assert rec["error_rate"] == 0.0
    assert rec["streaming"]["chunks"] == 3
    assert rec["latency_ms"] == rec["streaming"]["eos_to_final_ms"]

    overall = payload["summary"]["overall"]
    st = overall["streaming"]
    assert st["n"] == 2
    assert st["with_first_text"] == 2
    assert st["first_text_ms"]["p50_ms"] is not None
    assert st["eos_to_final_ms"]["p50_ms"] == payload["summary"]["by_probe"]["a"][
        "streaming"
    ]["eos_to_final_ms"]["p50_ms"]
    assert payload["summary"]["duration_curve"]["fit"]["n"] == 1

    md = to_markdown(payload)
    assert "## Streaming measurements" in md
    assert "### Streaming per probe" in md
    assert "For streaming runs" in md
    assert "| a | 0.30 | 2 |" in md


def test_non_streaming_asr_has_no_streaming_summary(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "a.wav").write_bytes(_wav_bytes(0.1))
    probe = AsrProbe(
        id="a", category="short", expected="你好。", audio="a.wav", language="zh"
    )
    payload = asyncio.run(
        run_asr(FakeASR(latency_ms=10.0), [probe], audio_dir, repeats=1, seed=0)
    )
    assert "streaming" not in payload["summary"]["overall"]
    assert "## Streaming measurements" not in to_markdown(payload)
