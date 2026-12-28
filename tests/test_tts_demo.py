import array
import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from tts_demo_server import (  # noqa: E402
    DeepSeekTTSBackend,
    LocalSherpaTTSBackend,
    LocalTTSPool,
    ToneTTSBackend,
    _lookup_prompt_text,
    create_app,
    discover_local_models,
    discover_local_tts_model,
    load_samples,
    make_local_model_spec,
    make_process_request,
)
from delaybench.adapters.base import DelayBenchError  # noqa: E402


def _fast_tone(**kwargs) -> ToneTTSBackend:
    opts = dict(
        first_delay_s=0.001,
        chunk_s=0.02,
        chunk_interval_s=0.001,
        max_duration_s=0.2,
        ms_per_char=100.0,
    )
    opts.update(kwargs)
    return ToneTTSBackend(**opts)


async def _collect(agen):
    return [item async for item in agen]


def test_create_app_provider_selection():
    app = create_app(api_key="", provider="auto")
    assert app.config["default_provider"] == "tone"
    assert "deepseek" not in app.backends
    assert "local" not in app.backends
    assert {p["id"] for p in app.config["providers"]} == {"deepseek", "local", "moss", "m5", "tone"}
    ds = next(p for p in app.config["providers"] if p["id"] == "deepseek")
    assert ds["available"] is False
    assert "DEEPSEEK_API_KEY" in ds["reason"]
    local = next(p for p in app.config["providers"] if p["id"] == "local")
    assert local["available"] is False
    assert "local-model-dir" in local["reason"]
    assert len(app.config["samples"]) >= 6

    with_key = create_app(api_key="test-key", provider="auto")
    assert with_key.config["default_provider"] == "deepseek"
    assert "deepseek" in with_key.backends
    ds_ok = next(p for p in with_key.config["providers"] if p["id"] == "deepseek")
    assert ds_ok["available"] is True
    assert ds_ok["voices"] == with_key.config["voices"]
    assert ds_ok["default_voice"] == with_key.config["default_voice"]

    tone_with_key = create_app(api_key="test-key", provider="tone", voice="tide")
    assert tone_with_key.config["default_provider"] == "tone"
    assert tone_with_key.config["default_voice"] == "tide"
    assert "tide" in tone_with_key.config["voices"]

    with pytest.raises(DelayBenchError, match="DEEPSEEK_API_KEY"):
        create_app(api_key="", provider="deepseek")
    with pytest.raises(DelayBenchError, match="local-model-dir"):
        create_app(api_key="", provider="local")


def test_tone_backend_streams_pcm_and_metrics():
    backend = _fast_tone()
    events = asyncio.run(_collect(backend.stream("你好", "tone")))
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "done"
    audio = b"".join(payload for kind, payload in events if kind == "audio")
    assert len(audio) > 0 and len(audio) % 2 == 0

    start = events[0][1]
    assert start["sample_rate"] == 24000
    assert start["provider"] == "tone"
    metrics = events[-1][1]
    assert metrics["audio_ms"] == round((len(audio) / 2) / 24000 * 1000, 2)
    assert metrics["first_audio_ms"] is not None and metrics["first_audio_ms"] >= 0
    assert metrics["leading_silence_ms"] == 0.0
    assert metrics["audible"] is True
    assert metrics["latency_ms"] == metrics["audible_ttfa_ms"]
    assert metrics["audible_ttfa_ms"] == round(
        metrics["first_audio_ms"] + metrics["leading_silence_ms"], 2
    )
    assert metrics["total_ms"] >= metrics["first_audio_ms"]
    assert metrics["rtf"] is not None and metrics["rtf"] > 0
    assert metrics["frames"] == len([k for k, _ in events if k == "audio"])


def test_deepseek_backend_against_fake_upstream():
    silence = array.array("h", [0] * 1200).tobytes()
    tone = array.array("h", [1000] * 1200).tobytes()

    async def scenario():
        received = []

        async def upstream(ws):
            received.append(json.loads(await ws.recv()))
            received.append(json.loads(await ws.recv()))
            await ws.send(silence)
            await ws.send(tone)
            await ws.send(json.dumps({"event": "finish", "code": "success"}))

        async with serve(upstream, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = DeepSeekTTSBackend(
                "test-key",
                base_url=f"http://127.0.0.1:{port}",
                timeout_s=5.0,
            )
            events = await _collect(backend.stream("你好", "stella"))
        return events, received

    events, received = asyncio.run(scenario())
    assert received == [
        {"event": "text", "text": "你好"},
        {"event": "finish_text"},
    ]
    assert events[0][0] == "start"
    start = events[0][1]
    assert start["provider"] == "deepseek"
    assert start["voice"] == "stella"
    assert start["sample_rate"] == 24000
    audio = b"".join(payload for kind, payload in events if kind == "audio")
    assert audio == silence + tone

    metrics = events[-1][1]
    assert metrics["audio_ms"] == 100.0
    assert metrics["leading_silence_ms"] == 50.0
    assert metrics["first_audio_ms"] is not None and metrics["first_audio_ms"] >= 0
    assert metrics["audible_ttfa_ms"] == round(metrics["first_audio_ms"] + 50.0, 2)
    assert metrics["latency_ms"] == metrics["audible_ttfa_ms"]
    assert metrics["total_ms"] >= metrics["first_audio_ms"]
    assert metrics["audible"] is True
    assert metrics["connect_ms"] is not None and metrics["connect_ms"] >= 0
    assert metrics["frames"] == 2
    assert metrics["bytes"] == len(silence) + len(tone)


def test_deepseek_backend_surfaces_upstream_error():
    async def scenario():
        async def upstream(ws):
            await ws.recv()
            await ws.recv()
            await ws.send(
                json.dumps({"event": "finish", "code": "failed", "message": "bad voice"})
            )

        async with serve(upstream, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = DeepSeekTTSBackend(
                "test-key",
                base_url=f"http://127.0.0.1:{port}",
                timeout_s=5.0,
            )
            await _collect(backend.stream("你好", "stella"))

    with pytest.raises(DelayBenchError, match="bad voice"):
        asyncio.run(scenario())


def _http_get(url: str):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_demo_server_end_to_end_tone_and_http():
    async def scenario():
        app = create_app(api_key="", provider="auto", tone_backend=_fast_tone())
        async with serve(
            app.ws_handler,
            "127.0.0.1",
            0,
            process_request=make_process_request(app.config),
            max_size=None,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            base = f"127.0.0.1:{port}"

            status_code, html = await asyncio.to_thread(_http_get, f"http://{base}/")
            assert status_code == 200
            assert "实时流式语音合成" in html
            assert "合成并播放" in html
            status_code, cfg_text = await asyncio.to_thread(
                _http_get, f"http://{base}/config"
            )
            assert status_code == 200
            assert json.loads(cfg_text)["default_provider"] == "tone"

            async with ws_connect(f"ws://{base}/") as ws:
                config = json.loads(await ws.recv())
                assert config["type"] == "config"
                assert config["default_provider"] == "tone"
                assert {p["id"] for p in config["providers"]} == {"deepseek", "local", "moss", "m5", "tone"}

                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "r1",
                            "provider": "tone",
                            "voice": "tone",
                            "text": "你好",
                        }
                    )
                )
                start = None
                audio = bytearray()
                done = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        audio.extend(raw)
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "start":
                        start = msg
                    elif msg["type"] == "done":
                        done = msg
                        break
                assert start is not None and start["req_id"] == "r1"
                assert len(audio) > 0 and len(audio) % 2 == 0
                assert done is not None and done["req_id"] == "r1"
                metrics = done["metrics"]
                assert metrics["bytes"] == len(audio)
                assert metrics["audible"] is True
                assert metrics["audio_ms"] > 0

                # Unavailable provider is rejected with a matching req_id.
                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "r2",
                            "provider": "deepseek",
                            "voice": "stella",
                            "text": "你好",
                        }
                    )
                )
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert err["type"] == "error"
                assert err["req_id"] == "r2"
                assert "unavailable" in err["message"]

                # Empty text is rejected.
                await ws.send(
                    json.dumps(
                        {"type": "speak", "req_id": "r3", "provider": "tone", "text": "  "}
                    )
                )
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert err["type"] == "error" and "empty" in err["message"]

                # Stop cancels an in-flight stream and reports stopped.
                app.backends["tone"] = _fast_tone(
                    chunk_s=0.05, chunk_interval_s=0.05, max_duration_s=1.0, ms_per_char=500.0
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "r4",
                            "provider": "tone",
                            "voice": "tone",
                            "text": "你好世界",
                        }
                    )
                )
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "start":
                        break
                await ws.send(json.dumps({"type": "stop"}))
                saw_done = False
                stopped = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "done":
                        saw_done = True
                    if msg["type"] == "stopped":
                        stopped = msg
                        break
                assert saw_done is False
                assert stopped is not None and stopped["req_id"] == "r4"

    asyncio.run(scenario())


def test_discover_local_tts_model_layouts(tmp_path):
    vits = tmp_path / "vits"
    vits.mkdir()
    for name in ("tokens.txt", "lexicon.txt", "theresa.onnx", "number.fst"):
        (vits / name).write_bytes(b"x")
    files = discover_local_tts_model(vits)
    assert files.model_type == "vits"
    assert files.model is not None and files.model.name == "theresa.onnx"
    assert files.lexicon.endswith("lexicon.txt")
    assert "number.fst" in files.rule_fsts
    assert files.dict_dir == ""

    matcha = tmp_path / "matcha"
    matcha.mkdir()
    (matcha / "dict").mkdir()
    for name in (
        "tokens.txt",
        "lexicon.txt",
        "model-steps-3.onnx",
        "vocos-22khz-univ.onnx",
        "phone.fst",
        "date.fst",
    ):
        (matcha / name).write_bytes(b"x")
    files = discover_local_tts_model(matcha)
    assert files.model_type == "matcha"
    assert files.acoustic_model is not None and files.acoustic_model.name == "model-steps-3.onnx"
    assert files.vocoder is not None and files.vocoder.name == "vocos-22khz-univ.onnx"
    assert files.dict_dir.endswith("dict")
    assert "phone.fst" in files.rule_fsts

    no_vocoder = tmp_path / "matcha-no-vocoder"
    no_vocoder.mkdir()
    for name in ("tokens.txt", "lexicon.txt", "model-steps-3.onnx"):
        (no_vocoder / name).write_bytes(b"x")
    with pytest.raises(DelayBenchError, match="vocoder"):
        discover_local_tts_model(no_vocoder)

    kokoro = tmp_path / "kokoro"
    kokoro.mkdir()
    (kokoro / "espeak-ng-data").mkdir()
    (kokoro / "dict").mkdir()
    for name in (
        "tokens.txt",
        "model.onnx",
        "voices.bin",
        "lexicon-us-en.txt",
        "lexicon-zh.txt",
        "date-zh.fst",
    ):
        (kokoro / name).write_bytes(b"x")
    files = discover_local_tts_model(kokoro)
    assert files.model_type == "kokoro"
    assert files.voices is not None and files.voices.name == "voices.bin"
    assert "lexicon-us-en.txt" in files.lexicon and "lexicon-zh.txt" in files.lexicon
    assert files.data_dir.endswith("espeak-ng-data")
    assert files.dict_dir.endswith("dict")
    assert "date-zh.fst" in files.rule_fsts

    with pytest.raises(DelayBenchError, match="tokens.txt"):
        discover_local_tts_model(tmp_path)
    with pytest.raises(DelayBenchError, match="not found"):
        discover_local_tts_model(tmp_path / "missing")
    with pytest.raises(DelayBenchError, match="unsupported"):
        discover_local_tts_model(vits, model_type="bogus")


class _FakeOfflineTts:
    sample_rate = 24000
    num_speakers = 3

    def __init__(self, chunks=None):
        self.calls = []
        self.chunks = chunks or [(0.1, 0.5), (0.0, 1.0)]

    def generate(self, text, sid=0, speed=1.0, callback=None):
        import numpy as np

        self.calls.append((text, sid, speed))
        for amp, progress in self.chunks:
            if callback is not None:
                keep = callback(np.full(2400, amp, dtype=np.float32), progress)
                if keep == 0:
                    break
        return None


def test_local_backend_streams_and_metrics():
    pytest.importorskip("numpy")
    fake = _FakeOfflineTts()
    backend = LocalSherpaTTSBackend(tts=fake, speed=1.25)
    assert backend.voices == ["speaker 0", "speaker 1", "speaker 2"]
    assert backend.sample_rate == 24000

    events = asyncio.run(_collect(backend.stream("你好", "speaker 2")))
    kinds = [kind for kind, _ in events]
    assert kinds == ["start", "audio", "audio", "done"]
    start = events[0][1]
    assert start["provider"] == "local"
    assert start["sample_rate"] == 24000
    assert start["voice"] == "speaker 2"
    audio = b"".join(payload for kind, payload in events if kind == "audio")
    assert len(audio) == 2400 * 2 * 2

    metrics = events[-1][1]
    assert metrics["audio_ms"] == 200.0
    assert metrics["frames"] == 2
    assert metrics["bytes"] == len(audio)
    assert metrics["leading_silence_ms"] == 0.0
    assert metrics["audible"] is True
    assert metrics["first_audio_ms"] is not None and metrics["first_audio_ms"] >= 0
    assert metrics["audible_ttfa_ms"] == round(metrics["first_audio_ms"], 2)
    assert metrics["total_ms"] >= metrics["first_audio_ms"]
    assert fake.calls == [("你好", 2, 1.25)]


def test_local_backend_cancel_stops_generation():
    np = pytest.importorskip("numpy")

    class SlowTts:
        sample_rate = 16000
        num_speakers = 1

        def __init__(self):
            self.iterations = 0

        def generate(self, text, sid=0, speed=1.0, callback=None):
            for i in range(100):
                self.iterations += 1
                keep = callback(np.full(160, 0.05, dtype=np.float32), i / 100.0)
                if keep == 0:
                    break
                time.sleep(0.005)

    slow = SlowTts()

    async def scenario():
        backend = LocalSherpaTTSBackend(tts=slow)
        gen = backend.stream("你好", "speaker 0")
        first = await gen.__anext__()
        assert first[0] == "start"
        while True:
            kind, _payload = await gen.__anext__()
            if kind == "audio":
                break
        await gen.aclose()
        await asyncio.sleep(0.05)
        return slow.iterations

    iterations = asyncio.run(scenario())
    assert 1 <= iterations < 50


def test_demo_server_local_provider_ws():
    pytest.importorskip("numpy")
    fake = _FakeOfflineTts()
    backend = LocalSherpaTTSBackend(tts=fake)

    async def scenario():
        app = create_app(
            api_key="",
            provider="auto",
            local_backend=backend,
            tone_backend=_fast_tone(),
        )
        assert app.config["default_provider"] == "local"
        local_cfg = next(p for p in app.config["providers"] if p["id"] == "local")
        assert local_cfg["available"] is True
        assert local_cfg["voices"] == ["speaker 0", "speaker 1", "speaker 2"]
        assert local_cfg["default_voice"] == "speaker 0"
        assert "local" in app.backends

        async with serve(app.ws_handler, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with ws_connect(f"ws://127.0.0.1:{port}/") as ws:
                config = json.loads(await ws.recv())
                assert config["default_provider"] == "local"
                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "l1",
                            "provider": "local",
                            "voice": "speaker 1",
                            "text": "你好",
                        }
                    )
                )
                start = None
                audio = bytearray()
                done = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        audio.extend(raw)
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "start":
                        start = msg
                    elif msg["type"] == "done":
                        done = msg
                        break
                assert start is not None
                assert start["provider"] == "local"
                assert start["sample_rate"] == 24000
                assert start["voice"] == "speaker 1"
                assert done is not None
                assert done["voice"] == "speaker 1"
                assert done["metrics"]["bytes"] == len(audio) == 2400 * 2 * 2
                assert done["metrics"]["audio_ms"] == 200.0

    asyncio.run(scenario())
    assert fake.calls == [("你好", 1, 1.0)]


def test_local_backend_default_and_explicit_voices():
    class Kokoro54:
        sample_rate = 24000
        num_speakers = 54

    kok = LocalSherpaTTSBackend(tts=Kokoro54(), model_type="kokoro")
    assert len(kok.voices) == 54
    assert kok.default_voice == "speaker 47"

    explicit = LocalSherpaTTSBackend(tts=_FakeOfflineTts(), voice="speaker 2")
    assert explicit.default_voice == "speaker 2"
    assert explicit.voices == ["speaker 0", "speaker 1", "speaker 2"]

    class Big804:
        sample_rate = 22050
        num_speakers = 804

    big = LocalSherpaTTSBackend(tts=Big804(), voice="speaker 500")
    assert big.default_voice == "speaker 500"
    assert len(big.voices) == 21
    assert big.voices[-1] == "speaker 500"

    with pytest.raises(DelayBenchError, match="out of range"):
        LocalSherpaTTSBackend(tts=_FakeOfflineTts(), voice="speaker 9")
    with pytest.raises(DelayBenchError, match="invalid"):
        LocalSherpaTTSBackend(tts=_FakeOfflineTts(), voice="stella")


def _write_model_dir(path: Path, kind: str):
    path.mkdir(parents=True, exist_ok=True)
    if kind == "vits":
        for name in ("tokens.txt", "lexicon.txt", "theresa.onnx", "number.fst"):
            (path / name).write_bytes(b"x")
    elif kind == "kokoro":
        for name in ("tokens.txt", "model.onnx", "voices.bin", "lexicon-zh.txt"):
            (path / name).write_bytes(b"x")
    elif kind == "matcha":
        for name in ("tokens.txt", "lexicon.txt", "model-steps-3.onnx", "phone.fst"):
            (path / name).write_bytes(b"x")
    elif kind == "asr":
        for name in ("tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx"):
            (path / name).write_bytes(b"x")


def test_discover_local_models_prioritizes_and_skips_asr(tmp_path):
    _write_model_dir(tmp_path / "vits-zh", "vits")
    matcha_parent = tmp_path / "matcha-wrapper"
    _write_model_dir(matcha_parent / "matcha-zh", "matcha")
    (matcha_parent / "vocos-22khz-univ.onnx").write_bytes(b"x")
    _write_model_dir(tmp_path / "kokoro-zh", "kokoro")
    _write_model_dir(tmp_path / "x-asr-model", "asr")

    specs = discover_local_models([tmp_path])
    assert [s.model_type for s in specs] == ["matcha", "vits", "kokoro"]
    assert [s.id for s in specs] == ["matcha-zh", "vits-zh", "kokoro-zh"]
    assert specs[0].name.startswith("Matcha · ")

    matcha_files = discover_local_tts_model(tmp_path / "matcha-wrapper" / "matcha-zh")
    assert matcha_files.model_type == "matcha"
    assert matcha_files.vocoder is not None
    assert matcha_files.vocoder.name == "vocos-22khz-univ.onnx"


def test_local_tts_pool_lazy_loading_and_caching(tmp_path):
    pytest.importorskip("numpy")
    _write_model_dir(tmp_path / "model-a", "vits")
    _write_model_dir(tmp_path / "model-b", "kokoro")
    spec_a = make_local_model_spec(tmp_path / "model-a")
    spec_b = make_local_model_spec(tmp_path / "model-b")
    created = []

    def factory(spec):
        created.append(spec.id)
        fake = _FakeOfflineTts()
        if spec.model_type == "kokoro":
            fake.num_speakers = 54
            fake.sample_rate = 16000
        return LocalSherpaTTSBackend(tts=fake, model_type=spec.model_type)

    async def scenario():
        pool = LocalTTSPool([spec_a, spec_b], backend_factory=factory)
        assert pool.default_model_id == "model-a"
        assert [m["id"] for m in pool.model_list()] == ["model-a", "model-b"]
        info_a = await pool.describe("model-a")
        info_a2 = await pool.describe("model-a")
        assert created == ["model-a"]
        assert info_a["model_type"] == "vits"
        assert info_a["voices"] == ["speaker 0", "speaker 1", "speaker 2"]
        assert info_a2["model"] == "model-a"

        info_b = await pool.describe("model-b")
        assert created == ["model-a", "model-b"]
        assert info_b["model_type"] == "kokoro"
        assert len(info_b["voices"]) == 54
        assert info_b["default_voice"] == "speaker 47"
        assert info_b["sample_rate"] == 16000

        backend = await pool.get_backend("model-b")
        assert backend is await pool.get_backend("model-b")

        events = await _collect(pool.stream("你好", "speaker 2", "model-a"))
        assert events[-1][1]["audio_ms"] == 200.0

        with pytest.raises(DelayBenchError, match="unknown local TTS model"):
            await pool.describe("missing")
        with pytest.raises(DelayBenchError, match="unknown local TTS model"):
            await _collect(pool.stream("你好", "speaker 0", "missing"))

    asyncio.run(scenario())
    assert created == ["model-a", "model-b"]


def test_demo_server_switch_local_models_over_ws(tmp_path):
    pytest.importorskip("numpy")
    _write_model_dir(tmp_path / "model-a", "vits")
    _write_model_dir(tmp_path / "model-b", "kokoro")
    spec_a = make_local_model_spec(tmp_path / "model-a")
    spec_b = make_local_model_spec(tmp_path / "model-b")
    factory_calls = []

    def factory(spec):
        factory_calls.append(spec.id)
        fake = _FakeOfflineTts()
        if spec.model_type == "kokoro":
            fake.num_speakers = 54
            fake.sample_rate = 16000
        return LocalSherpaTTSBackend(tts=fake, model_type=spec.model_type)

    async def scenario():
        app = create_app(
            api_key="",
            provider="auto",
            local_models=[spec_a, spec_b],
            local_model_default="model-a",
            local_backend_factory=factory,
            tone_backend=_fast_tone(),
        )
        assert app.config["default_provider"] == "local"
        local_cfg = next(p for p in app.config["providers"] if p["id"] == "local")
        assert local_cfg["available"] is True
        assert [m["id"] for m in local_cfg["models"]] == ["model-a", "model-b"]
        assert local_cfg["default_model"] == "model-a"
        assert local_cfg["voices"] == []
        assert isinstance(app.backends["local"], LocalTTSPool)

        async with serve(app.ws_handler, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with ws_connect(f"ws://127.0.0.1:{port}/") as ws:
                config = json.loads(await ws.recv())
                assert config["default_provider"] == "local"
                local = next(p for p in config["providers"] if p["id"] == "local")
                assert len(local["models"]) == 2

                await ws.send(
                    json.dumps(
                        {"type": "load_model", "provider": "local", "model": "model-a"}
                    )
                )
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert msg["type"] == "model_loading"
                info = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert info["type"] == "model_info"
                assert info["model"] == "model-a"
                assert info["model_type"] == "vits"
                assert info["voices"] == ["speaker 0", "speaker 1", "speaker 2"]
                assert info["default_voice"] == "speaker 0"

                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "a1",
                            "provider": "local",
                            "model": "model-a",
                            "voice": "speaker 1",
                            "text": "你好",
                        }
                    )
                )
                start = None
                done = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        continue
                    m = json.loads(raw)
                    if m["type"] == "start":
                        start = m
                    elif m["type"] == "done":
                        done = m
                        break
                assert start is not None and start["model"] == "model-a"
                assert done is not None and done["model"] == "model-a"
                assert done["metrics"]["audio_ms"] == 200.0

                await ws.send(
                    json.dumps(
                        {"type": "load_model", "provider": "local", "model": "model-b"}
                    )
                )
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert msg["type"] == "model_loading"
                info = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert info["type"] == "model_info"
                assert info["model"] == "model-b"
                assert info["model_type"] == "kokoro"
                assert len(info["voices"]) == 54
                assert info["default_voice"] == "speaker 47"
                assert info["sample_rate"] == 16000

                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "b1",
                            "provider": "local",
                            "model": "model-b",
                            "voice": "speaker 47",
                            "text": "你好",
                        }
                    )
                )
                done = None
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        continue
                    m = json.loads(raw)
                    if m["type"] == "done":
                        done = m
                        break
                assert done is not None and done["model"] == "model-b"

                # Unknown model is rejected both on load and on speak.
                await ws.send(
                    json.dumps(
                        {"type": "load_model", "provider": "local", "model": "nope"}
                    )
                )
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert msg["type"] == "model_loading"
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert err["type"] == "error"
                assert "unknown local TTS model" in err["message"]

                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "bad1",
                            "provider": "local",
                            "model": "nope",
                            "voice": "speaker 0",
                            "text": "你好",
                        }
                    )
                )
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert err["type"] == "error" and err["req_id"] == "bad1"
                assert "unknown local model" in err["message"]

    asyncio.run(scenario())
    assert factory_calls == ["model-a", "model-b"]


def test_discover_new_model_families(tmp_path):
    # Supertonic layout (no tokens.txt)
    supertonic = tmp_path / "supertonic-model"
    _write_model_dir(supertonic, "vits")
    for name in list((supertonic).iterdir()):
        if name.name != "tokens.txt":
            name.unlink()
    (supertonic / "tokens.txt").unlink(missing_ok=True)
    for name in (
        "duration_predictor.int8.onnx",
        "text_encoder.int8.onnx",
        "vector_estimator.int8.onnx",
        "vocoder.int8.onnx",
        "tts.json",
        "unicode_indexer.bin",
        "voice.bin",
    ):
        (supertonic / name).write_bytes(b"x")
    files = discover_local_tts_model(supertonic)
    assert files.model_type == "supertonic"
    assert files.duration_predictor.name == "duration_predictor.int8.onnx"
    assert files.text_encoder.name == "text_encoder.int8.onnx"
    assert files.vector_estimator.name == "vector_estimator.int8.onnx"
    assert files.vocoder.name == "vocoder.int8.onnx"
    assert files.tts_json.name == "tts.json"
    assert files.unicode_indexer.name == "unicode_indexer.bin"
    assert files.voice_style.name == "voice.bin"

    # Pocket TTS layout (no tokens.txt)
    pocket = tmp_path / "pocket-model"
    pocket.mkdir()
    for name in (
        "lm_flow.int8.onnx",
        "lm_main.int8.onnx",
        "encoder.onnx",
        "decoder.int8.onnx",
        "text_conditioner.onnx",
        "vocab.json",
        "token_scores.json",
    ):
        (pocket / name).write_bytes(b"x")
    files = discover_local_tts_model(pocket)
    assert files.model_type == "pocket"
    assert files.lm_flow.name == "lm_flow.int8.onnx"
    assert files.lm_main.name == "lm_main.int8.onnx"
    assert files.encoder.name == "encoder.onnx"
    assert files.decoder.name == "decoder.int8.onnx"
    assert files.text_conditioner.name == "text_conditioner.onnx"
    assert files.vocab_json.name == "vocab.json"
    assert files.token_scores_json.name == "token_scores.json"

    # Kitten layout: voices.bin + espeak-ng-data, no lexicon -> kitten (not kokoro)
    kitten = tmp_path / "kitten-nano-en"
    kitten.mkdir()
    (kitten / "espeak-ng-data").mkdir()
    for name in ("tokens.txt", "model.int8.onnx", "voices.bin"):
        (kitten / name).write_bytes(b"x")
    files = discover_local_tts_model(kitten)
    assert files.model_type == "kitten"
    assert files.model.name == "model.int8.onnx"
    assert files.voices.name == "voices.bin"

    # ZipVoice layout with vocoder in the parent directory
    zip_parent = tmp_path / "zipvoice-wrapper"
    zip_dir = zip_parent / "zipvoice-model"
    zip_dir.mkdir(parents=True)
    (zip_parent / "vocos_24khz.onnx").write_bytes(b"x")
    for name in ("tokens.txt", "lexicon.txt", "encoder.int8.onnx", "decoder.int8.onnx"):
        (zip_dir / name).write_bytes(b"x")
    files = discover_local_tts_model(zip_dir)
    assert files.model_type == "zipvoice"
    assert files.encoder.name == "encoder.int8.onnx"
    assert files.decoder.name == "decoder.int8.onnx"
    assert files.vocoder.name == "vocos_24khz.onnx"
    assert "lexicon.txt" in files.lexicon

    # Piper layout: single onnx + onnx.json + tokens, no lexicon
    piper = tmp_path / "piper-zh"
    piper.mkdir()
    for name in ("tokens.txt", "zh_CN-xiao_ya-medium.onnx", "zh_CN-xiao_ya-medium.onnx.json"):
        (piper / name).write_bytes(b"x")
    files = discover_local_tts_model(piper)
    assert files.model_type == "piper"
    assert files.model.name == "zh_CN-xiao_ya-medium.onnx"

    specs = discover_local_models([tmp_path])
    assert {s.model_type for s in specs} == {
        "supertonic", "pocket", "kitten", "zipvoice", "piper",
    }
    assert [s.model_type for s in specs] == [
        "piper", "kitten", "supertonic", "pocket", "zipvoice",
    ]


def test_lookup_prompt_text_and_english_samples(tmp_path):
    wavs = tmp_path / "test_wavs"
    wavs.mkdir()
    (wavs / "leijun-1.wav").write_bytes(b"x")
    (wavs / "prompt.txt").write_text(
        "leijun-1.wav 那还是36年前, 1987年.\n",
        encoding="utf-8",
    )
    assert _lookup_prompt_text(wavs / "leijun-1.wav") == "那还是36年前, 1987年."
    assert _lookup_prompt_text(wavs / "missing.wav") is None

    samples = load_samples()
    assert any(s.get("language") == "en" for s in samples)
    assert any(s.get("language") == "zh" for s in samples)


def test_audio_frames_are_even_aligned_with_odd_chunks():
    pcm_chunks = [b"\x01\x02\x03", b"\x04\x05\x06", b"\x06\x07\x08\x09"]

    class OddTone(ToneTTSBackend):
        id = "tone"
        label = "odd tone"
        sample_rate = 24000

        async def stream(self, text, voice, model=None):
            yield ("start", {"sample_rate": 24000, "voice": "v", "provider": "tone"})
            for chunk in pcm_chunks:
                yield ("audio", chunk)
            yield (
                "done",
                {
                    "sample_rate": 24000,
                    "first_audio_ms": 1.0,
                    "leading_silence_ms": 0.0,
                    "audible_ttfa_ms": 1.0,
                    "latency_ms": 1.0,
                    "total_ms": 2.0,
                    "audio_ms": 0.2,
                    "rtf": 0.01,
                    "frames": 3,
                    "bytes": sum(len(c) for c in pcm_chunks),
                    "audible": True,
                    "connect_ms": 0.0,
                },
            )

    async def scenario():
        app = create_app(api_key="", provider="tone", tone_backend=OddTone())
        async with serve(app.ws_handler, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with ws_connect(f"ws://127.0.0.1:{port}/") as ws:
                await ws.recv()  # config
                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "odd1",
                            "provider": "tone",
                            "voice": "v",
                            "text": "hi",
                        }
                    )
                )
                frames = []
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        frames.append(raw)
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "done":
                        break
                return frames

    frames = asyncio.run(scenario())
    assert len(frames) >= 2
    assert all(len(f) % 2 == 0 for f in frames)
    assert b"".join(frames) == b"".join(pcm_chunks)


def test_kokoro_v1_1_discovery_and_default_voice(tmp_path):
    kok = tmp_path / "kokoro-int8-multi-lang-v1_1"
    kok.mkdir()
    (kok / "espeak-ng-data").mkdir()
    for name in ("tokens.txt", "model.int8.onnx", "voices.bin", "lexicon-zh.txt"):
        (kok / name).write_bytes(b"x")
    files = discover_local_tts_model(kok)
    assert files.model_type == "kokoro"
    assert files.model.name == "model.int8.onnx"
    assert files.voices.name == "voices.bin"

    class Kokoro103:
        sample_rate = 24000
        num_speakers = 103

    backend = LocalSherpaTTSBackend(tts=Kokoro103(), model_type="kokoro")
    assert len(backend.voices) == 103
    assert backend.default_voice == "speaker 3"


def test_moss_provider_injection_and_websocket():
    class FakeMoss:
        id = "moss"
        label = "MOSS-TTS-Nano（本地流式 CPU）"
        voices = ["Junhao", "Ava"]
        default_voice = "Junhao"
        sample_rate = 48000
        num_speakers = 2

        async def stream(self, text, voice, model=None):
            yield (
                "start",
                {
                    "sample_rate": 48000,
                    "voice": voice,
                    "provider": "moss",
                    "connect_ms": 0.0,
                    "transport": "onnx",
                },
            )
            yield ("audio", b"\x00\x10" * 480)
            yield (
                "done",
                {
                    "sample_rate": 48000,
                    "first_audio_ms": 160.0,
                    "leading_silence_ms": 0.0,
                    "audible_ttfa_ms": 160.0,
                    "latency_ms": 160.0,
                    "total_ms": 300.0,
                    "audio_ms": 20.0,
                    "rtf": 0.5,
                    "frames": 1,
                    "bytes": 960,
                    "audible": True,
                    "connect_ms": 0.0,
                },
            )

    async def scenario():
        app = create_app(api_key="", provider="moss", moss_backend=FakeMoss())
        assert app.config["default_provider"] == "moss"
        moss_cfg = next(p for p in app.config["providers"] if p["id"] == "moss")
        assert moss_cfg["available"] is True
        assert moss_cfg["voices"] == ["Junhao", "Ava"]
        assert moss_cfg["default_voice"] == "Junhao"
        async with serve(app.ws_handler, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with ws_connect(f"ws://127.0.0.1:{port}/") as ws:
                await ws.recv()
                await ws.send(
                    json.dumps(
                        {
                            "type": "speak",
                            "req_id": "m1",
                            "provider": "moss",
                            "voice": "Ava",
                            "text": "你好",
                        }
                    )
                )
                start = None
                done = None
                frames = []
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    if isinstance(raw, bytes):
                        frames.append(raw)
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "start":
                        start = msg
                    elif msg["type"] == "done":
                        done = msg
                        break
                assert start is not None and start["transport"] == "onnx"
                assert start["voice"] == "Ava"
                assert b"".join(frames) == b"\x00\x10" * 480
                assert done is not None and done["metrics"]["sample_rate"] == 48000

    asyncio.run(scenario())


def test_m5_provider_injection():
    class FakeM5:
        id = "m5"
        label = "M5-TTS-50M（本地流式 CPU）"
        voices = ["reference"]
        default_voice = "reference"
        sample_rate = 24000
        num_speakers = 1

        async def stream(self, text, voice, model=None):
            yield (
                "start",
                {
                    "sample_rate": 24000,
                    "voice": voice,
                    "provider": "m5",
                    "connect_ms": 0.0,
                    "transport": "onnx",
                },
            )
            yield ("audio", b"\x00\x08" * 240)
            yield (
                "done",
                {
                    "sample_rate": 24000,
                    "first_audio_ms": 400.0,
                    "leading_silence_ms": 100.0,
                    "audible_ttfa_ms": 500.0,
                    "latency_ms": 500.0,
                    "total_ms": 800.0,
                    "audio_ms": 20.0,
                    "rtf": 0.8,
                    "frames": 1,
                    "bytes": 480,
                    "audible": True,
                    "connect_ms": 0.0,
                },
            )

    app = create_app(api_key="", provider="m5", m5_backend=FakeM5())
    assert app.config["default_provider"] == "m5"
    m5_cfg = next(p for p in app.config["providers"] if p["id"] == "m5")
    assert m5_cfg["available"] is True
    assert m5_cfg["voices"] == ["reference"]
    assert m5_cfg["default_voice"] == "reference"
    assert "m5" in app.backends

    with pytest.raises(DelayBenchError, match="m5-model-dir"):
        create_app(api_key="", provider="m5")
