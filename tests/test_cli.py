import json
import wave
from pathlib import Path

from delaybench.cli import main

ROOT = Path(__file__).resolve().parent.parent


def _write_wav(path: Path, frames: int = 1600) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\x00\x00" * frames)


def test_cli_tts_fake(tmp_path, capsys):
    out = tmp_path / "tts.json"
    md = tmp_path / "tts.md"
    code = main(
        [
            "tts",
            "--provider",
            "fake",
            "--probes",
            str(ROOT / "probes" / "tts.toml"),
            "--repeats",
            "1",
            "--out",
            str(out),
            "--md",
            str(md),
        ]
    )
    assert code == 0
    assert out.exists() and md.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["track"] == "tts"
    assert payload["summary"]["overall"]["ok"] == len(payload["probes"])
    assert "Audible TTFA" in md.read_text(encoding="utf-8")
    assert "JSON:" in capsys.readouterr().out


def test_cli_asr_fake(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "one.wav", frames=1600)
    _write_wav(audio_dir / "two.wav", frames=2400)
    probes_toml = tmp_path / "asr.toml"
    probes_toml.write_text(
        '[[probe]]\nid = "one"\ncategory = "short"\nexpected = "你好。"\naudio = "one.wav"\n\n'
        '[[probe]]\nid = "two"\ncategory = "daily"\nexpected = "打开计算器。"\naudio = "two.wav"\n',
        encoding="utf-8",
    )
    out = tmp_path / "asr.json"
    md = tmp_path / "asr.md"
    code = main(
        [
            "asr",
            "--provider",
            "fake",
            "--probes",
            str(probes_toml),
            "--audio-dir",
            str(audio_dir),
            "--repeats",
            "2",
            "--seed",
            "7",
            "--out",
            str(out),
            "--md",
            str(md),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["overall"]["n"] == 4
    assert payload["summary"]["overall"]["ok"] == 4
    assert payload["summary"]["overall"]["accuracy"]["exact_match_rate"] == 1.0
    assert "Exact match" in md.read_text(encoding="utf-8")


def test_cli_missing_key_returns_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "one.wav")
    probes_toml = tmp_path / "asr.toml"
    probes_toml.write_text(
        '[[probe]]\nid = "one"\ncategory = "short"\nexpected = "你好。"\naudio = "one.wav"\n',
        encoding="utf-8",
    )
    empty_config = tmp_path / "empty.toml"
    empty_config.write_text("[deepseek]\napi_key = \"\"\n", encoding="utf-8")
    code = main(
        [
            "asr",
            "--config",
            str(empty_config),
            "--probes",
            str(probes_toml),
            "--audio-dir",
            str(audio_dir),
            "--repeats",
            "1",
            "--out",
            str(tmp_path / "x.json"),
            "--md",
            str(tmp_path / "x.md"),
        ]
    )
    assert code == 2
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err


def test_cli_sherpa_requires_model_dir(tmp_path, capsys):
    code = main(
        [
            "asr",
            "--provider",
            "sherpa-onnx",
            "--probes",
            str(ROOT / "probes" / "asr.toml"),
            "--audio-dir",
            str(ROOT / "probes" / "audio" / "asr"),
            "--repeats",
            "1",
            "--out",
            str(tmp_path / "x.json"),
            "--md",
            str(tmp_path / "x.md"),
        ]
    )
    assert code == 2
    assert "--model-dir" in capsys.readouterr().err


def test_cli_sherpa_missing_model_dir_path(tmp_path, capsys):
    code = main(
        [
            "asr",
            "--provider",
            "sherpa-onnx",
            "--probes",
            str(ROOT / "probes" / "asr.toml"),
            "--audio-dir",
            str(ROOT / "probes" / "audio" / "asr"),
            "--model-dir",
            str(tmp_path / "no-such-model"),
            "--repeats",
            "1",
            "--out",
            str(tmp_path / "x.json"),
            "--md",
            str(tmp_path / "x.md"),
        ]
    )
    assert code == 2
    assert "model directory not found" in capsys.readouterr().err


def test_cli_list_probes(capsys):
    code = main(["list", "--track", "asr", "--probes", str(ROOT / "probes" / "asr.toml")])
    assert code == 0
    output = capsys.readouterr().out
    assert "asr_zh_short_01" in output
    assert "ASR probe" in output
