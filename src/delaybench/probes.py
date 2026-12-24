"""Probe manifest loading and validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ProbeError(ValueError):
    """Invalid probe manifest."""


@dataclass(frozen=True)
class AsrProbe:
    id: str
    category: str
    expected: str
    audio: str
    language: str = "zh"
    notes: str = ""


@dataclass(frozen=True)
class TtsProbe:
    id: str
    category: str
    text: str
    language: str = "zh"
    notes: str = ""


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ProbeError(f"probe file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ProbeError(f"invalid TOML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProbeError(f"probe file must contain a TOML table: {path}")
    return data


def _table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProbeError(f"{where} must be a table")
    return value


def _string(row: dict[str, Any], key: str, where: str, default: str | None = None) -> str:
    value = row.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ProbeError(f"{where}: {key!r} must be a non-empty string")
    return value.strip()


def _unique_ids(probes: list[Any], path: Path) -> None:
    seen: set[str] = set()
    for probe in probes:
        if probe.id in seen:
            raise ProbeError(f"{path}: duplicate probe id {probe.id!r}")
        seen.add(probe.id)


def load_asr_probes(path: str | Path) -> list[AsrProbe]:
    path = Path(path)
    data = _read_toml(path)
    defaults = _table(data.get("defaults", {}), f"{path}: defaults")
    rows = data.get("probe")
    if not isinstance(rows, list) or not rows:
        raise ProbeError(f"{path}: expected at least one [[probe]] entry")
    probes: list[AsrProbe] = []
    for i, raw in enumerate(rows):
        row = _table(raw, f"{path}: probe[{i}]")
        where = f"{path}: probe[{i}]"
        language = _string(row, "language", where, str(defaults.get("language", "zh")))
        probes.append(
            AsrProbe(
                id=_string(row, "id", where),
                category=_string(row, "category", where, "default"),
                expected=_string(row, "expected", where),
                audio=_string(row, "audio", where),
                language=language,
                notes=str(row.get("notes", "")),
            )
        )
    _unique_ids(probes, path)
    return probes


def load_tts_probes(path: str | Path) -> list[TtsProbe]:
    path = Path(path)
    data = _read_toml(path)
    defaults = _table(data.get("defaults", {}), f"{path}: defaults")
    rows = data.get("probe")
    if not isinstance(rows, list) or not rows:
        raise ProbeError(f"{path}: expected at least one [[probe]] entry")
    probes: list[TtsProbe] = []
    for i, raw in enumerate(rows):
        row = _table(raw, f"{path}: probe[{i}]")
        where = f"{path}: probe[{i}]"
        language = _string(row, "language", where, str(defaults.get("language", "zh")))
        probes.append(
            TtsProbe(
                id=_string(row, "id", where),
                category=_string(row, "category", where, "default"),
                text=_string(row, "text", where),
                language=language,
                notes=str(row.get("notes", "")),
            )
        )
    _unique_ids(probes, path)
    return probes


def select_probes(probes: list, ids: list[str] | None, limit: int | None) -> list:
    selected = list(probes)
    if ids:
        wanted = set(ids)
        unknown = wanted - {p.id for p in selected}
        if unknown:
            raise ProbeError(f"unknown probe id(s): {', '.join(sorted(unknown))}")
        selected = [p for p in selected if p.id in wanted]
    if limit is not None:
        if limit < 1:
            raise ProbeError("--limit must be at least 1")
        selected = selected[:limit]
    if not selected:
        raise ProbeError("no probes selected")
    return selected
