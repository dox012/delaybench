from pathlib import Path

import pytest

from delaybench.config import AppConfig, load_config, parse_config_file


def test_parse_toml_section_and_flat_keys(tmp_path):
    toml = tmp_path / "delaybench.toml"
    toml.write_text(
        '[deepseek]\napi_key = "secret-a"\nbase_url = "https://example.test"\n',
        encoding="utf-8",
    )
    assert parse_config_file(toml) == ("secret-a", "https://example.test")

    toml.write_text(
        'deepseek_api_key = "secret-b"\nbase_url = "https://flat.test"\n',
        encoding="utf-8",
    )
    assert parse_config_file(toml) == ("secret-b", "https://flat.test")


def test_parse_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nexport DEEPSEEK_API_KEY="secret-env"\nDEEPSEEK_BASE_URL=https://env.test\n',
        encoding="utf-8",
    )
    assert parse_config_file(env_file) == ("secret-env", "https://env.test")


def test_load_config_precedence(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "delaybench.toml").write_text(
        '[deepseek]\napi_key = "from-project"\n', encoding="utf-8"
    )
    explicit = tmp_path / "explicit.toml"
    explicit.write_text('[deepseek]\napi_key = "from-explicit"\n', encoding="utf-8")

    # Explicit config wins over environment and default files.
    cfg = load_config(
        explicit,
        project_root=project,
        env={"DEEPSEEK_API_KEY": "from-env"},
    )
    assert cfg.api_key == "from-explicit"
    assert cfg.source == str(explicit)

    # Environment wins over default config files.
    cfg = load_config(
        None,
        project_root=project,
        env={"DEEPSEEK_API_KEY": "from-env", "DEEPSEEK_BASE_URL": "https://env.test"},
    )
    assert cfg.api_key == "from-env"
    assert cfg.base_url == "https://env.test"
    assert cfg.source == "environment"

    # Default project config is used when no env / explicit config is set.
    cfg = load_config(None, project_root=project, env={})
    assert cfg.api_key == "from-project"
    assert cfg.source == str(project / "delaybench.toml")


def test_explicit_missing_config_raises(tmp_path):
    with pytest.raises(ValueError, match="config file not found"):
        load_config(tmp_path / "missing.toml", env={})


def test_empty_config_returns_empty_key(tmp_path):
    empty = tmp_path / "empty.toml"
    empty.write_text("[deepseek]\napi_key = \"\"\n", encoding="utf-8")
    cfg = load_config(empty, env={})
    assert cfg == AppConfig(api_key="", base_url=None, source=str(empty))
