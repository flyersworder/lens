"""What people see when an optional extra is missing."""

import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from lens._install import install_hint
from lens.cli import app

ROOT = Path(__file__).parents[1]


def test_hint_never_suggests_a_uv_sync_that_removes_other_extras():
    """``uv sync --extra X`` uninstalls every extra it doesn't name."""
    hint = install_hint("deepxiv")
    assert 'pip install "lens-research[deepxiv]"' in hint
    assert "uv sync --all-extras" in hint
    assert "--extra " not in hint


@pytest.mark.parametrize("api_base", ["", "http://gateway:4000/v1"])
def test_extract_needs_litellm_only_without_a_gateway(tmp_path, monkeypatch, api_base):
    """A key without litellm used to pass the check, then fail on every paper."""
    config = tmp_path / "config.yaml"
    config.write_text(f"storage:\n  data_dir: {tmp_path}\nllm:\n  api_base: '{api_base}'\n")
    monkeypatch.setenv("LENS_CONFIG_PATH", str(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    with patch("lens.llm.client.HAS_LITELLM", False):
        CliRunner().invoke(app, ["init"])
        result = CliRunner().invoke(app, ["extract"])  # empty database: no LLM call

    if api_base:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 1
        # Rich drops an unescaped "[litellm]".
        assert "lens-research[litellm]" in result.output


def test_quick_start_installs_what_its_commands_need():
    quick_start = (ROOT / "README.md").read_text().split("## Quick Start")[1].split("###")[0]
    assert quick_start.count('"lens-research[local,litellm]"') == 2  # pip and uv
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert {"local", "litellm"} <= set(extras["optional-dependencies"])
