"""Smoke tests verifying the bornomala-tok project scaffold."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import bornomala_tok
from bornomala_tok.cli import app
from bornomala_tok.schemas import BornomalaBaseModel

runner = CliRunner()


def test_package_version() -> None:
    assert bornomala_tok.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "subpackage",
    [
        "bornomala_tok.profiler",
        "bornomala_tok.normalizer",
        "bornomala_tok.miner",
        "bornomala_tok.surgery",
        "bornomala_tok.init_embed",
    ],
)
def test_subpackages_importable(subpackage: str) -> None:
    module = importlib.import_module(subpackage)
    assert module is not None


def test_base_schema_forbids_extra_fields() -> None:
    class SampleConfig(BornomalaBaseModel):
        vocab_budget: int

    cfg = SampleConfig(vocab_budget=4000)
    assert cfg.vocab_budget == 4000

    with pytest.raises(ValidationError):
        SampleConfig(vocab_budget=4000, unexpected_field="boom")  # type: ignore[call-arg]


def test_benchmark_slice_directories_exist(benchmarks_dir: Path) -> None:
    for slice_name in ("formal", "literary", "colloquial"):
        assert (benchmarks_dir / slice_name).is_dir()


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_cli_root_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("profile", "mine", "merge", "init-embed"):
        assert cmd in result.stdout


@pytest.mark.parametrize(
    ("command", "expected_phase"),
    [
        ("profile", "Phase 1"),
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
