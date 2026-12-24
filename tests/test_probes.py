from pathlib import Path

import pytest

from delaybench.probes import ProbeError, load_asr_probes, load_tts_probes, select_probes

ROOT = Path(__file__).resolve().parent.parent


def test_load_shipped_probes():
    tts = load_tts_probes(ROOT / "probes" / "tts.toml")
    asr = load_asr_probes(ROOT / "probes" / "asr.toml")
    assert len(tts) >= 6
    assert len(asr) >= 8
    assert len({p.id for p in tts}) == len(tts)
    assert len({p.id for p in asr}) == len(asr)
    assert {p.category for p in asr} >= {"short", "daily", "pause", "long"}
    assert any(p.language == "en" for p in asr)


def test_load_and_select(tmp_path):
    path = tmp_path / "probes.toml"
    path.write_text(
        '[defaults]\nlanguage = "en"\n\n'
        '[[probe]]\nid = "a"\ncategory = "short"\ntext = "hello"\n\n'
        '[[probe]]\nid = "b"\ncategory = "long"\ntext = "hello world"\n',
        encoding="utf-8",
    )
    probes = load_tts_probes(path)
    assert [p.id for p in probes] == ["a", "b"]
    assert probes[0].language == "en"
    assert [p.id for p in select_probes(probes, ["b"], None)] == ["b"]
    assert [p.id for p in select_probes(probes, None, 1)] == ["a"]


def test_duplicate_id_rejected(tmp_path):
    path = tmp_path / "probes.toml"
    path.write_text(
        '[[probe]]\nid = "a"\ntext = "one"\n\n[[probe]]\nid = "a"\ntext = "two"\n',
        encoding="utf-8",
    )
    with pytest.raises(ProbeError, match="duplicate"):
        load_tts_probes(path)


def test_missing_field_rejected(tmp_path):
    path = tmp_path / "probes.toml"
    path.write_text('[[probe]]\nid = "a"\ncategory = "short"\n', encoding="utf-8")
    with pytest.raises(ProbeError, match="text"):
        load_tts_probes(path)


def test_unknown_probe_id_rejected():
    probes = load_tts_probes(ROOT / "probes" / "tts.toml")
    with pytest.raises(ProbeError, match="unknown probe"):
        select_probes(probes, ["does_not_exist"], None)
