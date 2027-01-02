"""Smoke tests verifying the tokgraft project scaffold."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import tokgraft
from tokgraft.cli import app
from tokgraft.schemas import TokgraftBaseModel

runner = CliRunner()


def test_package_version() -> None:
    assert tokgraft.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "subpackage",
    [
        "tokgraft.profiler",
        "tokgraft.normalizer",
        "tokgraft.miner",
        "tokgraft.surgery",
        "tokgraft.init_embed",
    ],
)
def test_subpackages_importable(subpackage: str) -> None:
    module = importlib.import_module(subpackage)
    assert module is not None


def test_base_schema_forbids_extra_fields() -> None:
    class SampleConfig(TokgraftBaseModel):
        vocab_budget: int

    cfg = SampleConfig(vocab_budget=4000)
    assert cfg.vocab_budget == 4000

    with pytest.raises(ValidationError):
        SampleConfig(vocab_budget=4000, unexpected_field="boom")  # type: ignore[call-arg]


def test_benchmark_slice_files_exist(benchmarks_dir: Path) -> None:
    for slice_name in ("formal", "literary", "colloquial"):
        slice_file = benchmarks_dir / f"{slice_name}.txt"
        assert slice_file.is_file()
        lines = [line.strip() for line in slice_file.read_text(encoding="utf-8").splitlines()]
        non_empty = [line for line in lines if line]
        assert len(non_empty) >= 10


def test_prompts_directory_exists(prompts_dir: Path) -> None:
    assert prompts_dir.is_dir()
    assert (prompts_dir / "README.md").is_file()


def test_persistent_agent_rules_exist(project_root: Path) -> None:
    agents_md = project_root / "AGENTS.md"
    assert agents_md.is_file()
    content = agents_md.read_text(encoding="utf-8")
    assert "Prompt-as-Code" in content


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_cli_root_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("profile", "mine", "merge", "init-embed"):
        assert cmd in result.stdout


def test_cli_profile_help() -> None:
    result = runner.invoke(app, ["profile", "--help"])
    assert result.exit_code == 0
    assert "--models" in result.stdout
    assert "--benchmarks-dir" in result.stdout
    assert "--output" in result.stdout


@pytest.mark.parametrize(
    ("command", "expected_phase"),
    [
        ("mine", "Phase 2"),
        ("merge", "Phase 2"),
        ("init-embed", "Phase 3"),
    ],
)
def test_cli_subcommand_stubs(command: str, expected_phase: str) -> None:
    help_result = runner.invoke(app, [command, "--help"])
    assert help_result.exit_code == 0

    stub_result = runner.invoke(app, [command])
    assert stub_result.exit_code == 1
    assert expected_phase in stub_result.stdout
