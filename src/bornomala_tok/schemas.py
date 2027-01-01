"""Shared Pydantic schemas for bornomala-tok audit metrics and surgery configurations.

Concrete domain models will be added incrementally across roadmap phases:
- Phase 1: Cross-model fertility, BPT, byte-fallback, and CIR audit schemas.
- Phase 2: Normalization rules, subword mining configs, and BPE/SentencePiece surgery manifests.
- Phase 3: Norm-preserving embedding initialization and tied-weight sync reports.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class BornomalaBaseModel(BaseModel):
    """Strict base Pydantic model preventing silent configuration drift."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


__all__ = ["BornomalaBaseModel"]
