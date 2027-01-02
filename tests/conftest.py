"""Shared pytest fixtures for tokgraft."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def benchmarks_dir(project_root: Path) -> Path:
    """Return the path to the standardized Bengali benchmark slices directory."""
    return project_root / "benchmarks"


@pytest.fixture(scope="session")
def prompts_dir(project_root: Path) -> Path:
    """Return the path to the prompt-as-code Markdown specifications directory."""
    return project_root / "prompts"


# ---------------------------------------------------------------------------
# Phase 2: tiny offline tokenizers (see tests/phase2_fixtures.py)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def byte_level_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.phase2_fixtures import build_byte_level_dir

    return build_byte_level_dir(tmp_path_factory.mktemp("byte_level_tok"))


@pytest.fixture(scope="session")
def sentencepiece_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.phase2_fixtures import build_sentencepiece_dir

    return build_sentencepiece_dir(
        tmp_path_factory.mktemp("sp_tok"), tmp_path_factory.mktemp("sp_work")
    )


@pytest.fixture(scope="session")
def wordpiece_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.phase2_fixtures import build_wordpiece_dir

    return build_wordpiece_dir(tmp_path_factory.mktemp("wp_tok"))


@pytest.fixture(scope="session")
def corpus_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.phase2_fixtures import write_corpus

    return write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.txt")
