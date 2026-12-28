"""Configuration file loading for DeepSeek credentials.

Credential resolution order:

1. Explicit config file: ``--config PATH`` or ``DELAYBENCH_CONFIG``
2. Environment variables: ``DEEPSEEK_API_KEY`` / ``DEEPSEEK_BASE_URL``
3. Default config files (first one that contains a key):
   ``delaybench.toml``, ``.delaybench.toml``, ``.env`` in the project root /
   current directory, then ``~/.config/delaybench/config.toml`` and
   ``%APPDATA%/delaybench/config.toml``.

TOML format::

    [deepseek]
    api_key = "..."
    base_url = "https://api.deepseek.com"   # optional

``.env`` format::

    DEEPSEEK_API_KEY=...
    DEEPSEEK_BASE_URL=https://api.deepseek.com   # optional
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_CONFIG_NAMES = ("delaybench.toml", ".delaybench.toml", ".env")


@dataclass(frozen=True)
class AppConfig:
    api_key: str = ""
    base_url: str | None = None
    source: str | None = None


def _looks_like_toml(text: str) -> bool:
    return any(line.strip().startswith("[") for line in text.splitlines())


def _parse_toml(text: str) -> tuple[str, str | None]:
    data = tomllib.loads(text)
    api_key = ""
    base_url: str | None = None
    deepseek = data.get("deepseek")
    if isinstance(deepseek, dict):
        api_key = str(
            deepseek.get("api_key") or deepseek.get("key") or ""
        ).strip()
        value = deepseek.get("base_url")
        if value:
            base_url = str(value).strip() or None
    if not api_key:
        api_key = str(data.get("deepseek_api_key") or data.get("api_key") or "").strip()
    if base_url is None:
        value = data.get("base_url") or data.get("deepseek_base_url")
        if value:
            base_url = str(value).strip() or None
    return api_key, base_url


def _parse_env(text: str) -> tuple[str, str | None]:
    api_key = ""
    base_url: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().upper()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key == "DEEPSEEK_API_KEY":
            api_key = value.strip()
        elif key in {"DEEPSEEK_BASE_URL", "BASE_URL"}:
            base_url = value.strip() or None
    return api_key, base_url


def parse_config_file(path: str | Path) -> tuple[str, str | None]:
    """Return ``(api_key, base_url)`` from a TOML or .env config file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"config file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".toml" or (suffix != ".env" and _looks_like_toml(text)):
        try:
            return _parse_toml(text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"invalid TOML in config file {path}: {exc}") from exc
    return _parse_env(text)


def default_config_paths(project_root: str | Path | None = None) -> list[Path]:
    roots: list[Path] = []
    if project_root is not None:
        roots.append(Path(project_root))
    cwd = Path.cwd()
    if cwd not in roots:
        roots.append(cwd)
    paths: list[Path] = []
    for root in roots:
        for name in DEFAULT_CONFIG_NAMES:
            paths.append(root / name)
    paths.append(Path.home() / ".config" / "delaybench" / "config.toml")
    appdata = os.environ.get("APPDATA")
    if appdata:
        paths.append(Path(appdata) / "delaybench" / "config.toml")

    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def load_config(
    explicit_path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    env = os.environ if env is None else env
    selected = explicit_path or env.get("DELAYBENCH_CONFIG") or None
    if selected:
        path = Path(selected).expanduser()
        if not path.is_file():
            raise ValueError(f"config file not found: {path}")
        api_key, base_url = parse_config_file(path)
        return AppConfig(api_key=api_key, base_url=base_url, source=str(path))

    env_key = (env.get("DEEPSEEK_API_KEY") or "").strip()
    if env_key:
        env_base = (env.get("DEEPSEEK_BASE_URL") or "").strip() or None
        return AppConfig(api_key=env_key, base_url=env_base, source="environment")

    for path in default_config_paths(project_root):
        if not path.is_file():
            continue
        api_key, base_url = parse_config_file(path)
        if api_key:
            return AppConfig(api_key=api_key, base_url=base_url, source=str(path))
    return AppConfig()
