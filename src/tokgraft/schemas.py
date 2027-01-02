"""Shared Pydantic schemas for tokgraft audit metrics and surgery configurations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TokenizerFamily = Literal["byte_level_bpe", "sentencepiece", "wordpiece", "unknown"]


class TokgraftBaseModel(BaseModel):
    """Strict base Pydantic model preventing silent configuration drift."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class SliceMetrics(TokgraftBaseModel):
    """Tokenization fertility, BPT, byte-fallback, and CIR metrics for one benchmark slice."""

    slice_name: str = Field(min_length=1)
    total_words: int = Field(ge=1)
    total_tokens: int = Field(ge=1)
    total_utf8_bytes: int = Field(ge=1)
    fallback_tokens: int = Field(ge=0)
    fertility: float = Field(gt=0.0)
    bytes_per_token: float = Field(gt=0.0)
    byte_fallback_rate: float = Field(ge=0.0, le=100.0)
    conjunct_count: int = Field(ge=0)
    intact_conjuncts: int = Field(ge=0)
    conjunct_integrity_rate: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_counts_and_rates(self) -> SliceMetrics:
        if self.fallback_tokens > self.total_tokens:
            msg = "fallback_tokens cannot exceed total_tokens"
            raise ValueError(msg)
        if self.intact_conjuncts > self.conjunct_count:
            msg = "intact_conjuncts cannot exceed conjunct_count"
            raise ValueError(msg)
        if self.conjunct_count == 0 and self.conjunct_integrity_rate != 100.0:
            msg = "conjunct_integrity_rate must be 100.0 when conjunct_count == 0"
            raise ValueError(msg)
        return self


class ModelAuditReport(TokgraftBaseModel):
    """Per-slice and pooled overall Bengali tokenization scorecard for a single model."""

    model_id: str = Field(min_length=1)
    tokenizer_family: TokenizerFamily
    vocab_size: int = Field(ge=1)
    slices: list[SliceMetrics] = Field(min_length=1)
    overall_fertility: float = Field(gt=0.0)
    overall_bpt: float = Field(gt=0.0)
    overall_byte_fallback_rate: float = Field(ge=0.0, le=100.0)
    overall_cir: float = Field(ge=0.0, le=100.0)
    notes: list[str] = Field(default_factory=list)


class AuditSummary(TokgraftBaseModel):
    """Top-level Phase 1 cross-model audit output including skipped gated models."""

    reports: list[ModelAuditReport] = Field(default_factory=list)
    skipped_models: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "AuditSummary",
    "ModelAuditReport",
    "SliceMetrics",
    "TokgraftBaseModel",
    "TokenizerFamily",
]
