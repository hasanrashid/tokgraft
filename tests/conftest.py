"""Shared pytest fixtures for bornomala-tok."""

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
