import pytest

from delaybench.adapters.asr import DeepSeekASR
from delaybench.adapters.base import DelayBenchError
from delaybench.adapters.tts import DeepSeekTTS, _ws_url


def test_deepseek_asr_requires_key():
    with pytest.raises(DelayBenchError, match="DEEPSEEK_API_KEY"):
        DeepSeekASR(None)


def test_deepseek_tts_requires_key():
    with pytest.raises(DelayBenchError, match="DEEPSEEK_API_KEY"):
        DeepSeekTTS(None)


def test_ws_url_conversion():
    assert (
        _ws_url("https://api.deepseek.com", "stella")
        == "wss://api.deepseek.com/v1/tools/tts?voice_id=stella&format=pcm"
    )
    assert (
        _ws_url("http://localhost:8000/v1/", "tide")
        == "ws://localhost:8000/v1/tools/tts?voice_id=tide&format=pcm"
    )


def test_invalid_connect_mode_rejected():
    with pytest.raises(DelayBenchError, match="connect_mode"):
        DeepSeekTTS("key", connect_mode="lukewarm")
