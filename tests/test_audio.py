import array
import io
import wave

import pytest

from delaybench.audio import (
    TTSStreamMeter,
    leading_silence_ms,
    read_wav_mono_float32,
    wav_info,
)


def _pcm(samples: list[int]) -> bytes:
    arr = array.array("h", samples)
    return arr.tobytes()


def _wav_bytes(rate: int = 16_000, samples: list[int] | None = None) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(_pcm(samples or [0] * rate))
    return buf.getvalue()


def test_wav_info():
    info = wav_info(_wav_bytes(rate=16_000, samples=[0] * 8000))
    assert info["sample_rate"] == 16_000
    assert info["channels"] == 1
    assert info["sample_width"] == 2
    assert info["frames"] == 8000
    assert info["duration_ms"] == 500.0


def test_wav_info_rejects_garbage():
    with pytest.raises(ValueError):
        wav_info(b"not a wav")


def test_read_wav_mono_float32_normalizes_samples():
    rate, samples = read_wav_mono_float32(
        _wav_bytes(rate=16_000, samples=[0, 16384, -16384])
    )
    assert rate == 16_000
    assert samples == [0.0, 0.5, -0.5]


def test_read_wav_mono_float32_rejects_stereo_and_garbage():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(_pcm([0, 0, 0, 0]))
    with pytest.raises(ValueError, match="mono"):
        read_wav_mono_float32(buf.getvalue())
    with pytest.raises(ValueError, match="WAV"):
        read_wav_mono_float32(b"not a wav")


def test_leading_silence():
    rate = 24_000
    samples = [0] * int(rate * 0.05) + [1000] * int(rate * 0.05)
    assert leading_silence_ms(_pcm(samples), rate, rms_threshold=200) == 50.0


def test_leading_silence_without_audio():
    assert leading_silence_ms(b"", 24_000) is None
    assert leading_silence_ms(_pcm([0] * 2400), 24_000) is None


def test_tts_stream_meter_perceived_ttfa():
    rate = 24_000
    meter = TTSStreamMeter(start_time=100.0, rate=rate, silence_rms=200.0)
    silent = _pcm([0] * int(rate * 0.05))
    tone = _pcm([1000] * int(rate * 0.05))
    meter.note_audio(silent, at=100.200)
    meter.note_audio(tone, at=100.300)
    meter.note_finish(at=100.500)
    result = meter.result()
    assert result["first_audio_ms"] == 200.0
    assert result["leading_silence_ms"] == 50.0
    assert result["audible_ttfa_ms"] == 250.0
    assert result["total_ms"] == 500.0
    assert result["audio_ms"] == 100.0
    assert result["rtf"] == 5.0
    assert result["frames"] == 2
    assert result["audible"] is True


def test_tts_stream_meter_silent_stream():
    meter = TTSStreamMeter(start_time=10.0, rate=24_000)
    meter.note_audio(_pcm([0] * 2400), at=10.1)
    meter.note_finish(at=10.2)
    result = meter.result()
    assert result["first_audio_ms"] == 100.0
    assert result["leading_silence_ms"] is None
    assert result["audible_ttfa_ms"] is None
    assert result["audible"] is False
