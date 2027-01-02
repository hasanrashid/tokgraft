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
    # Bengali-only counts and scores. "Bengali" means code points U+0980..U+09FF.
    bengali_bytes: int = Field(ge=0)
    bengali_tokens: int = Field(ge=0)
    bengali_chars: int = Field(ge=0)
    bengali_fallback_chars: int = Field(ge=0)
    bengali_bytes_per_token: float = Field(ge=0.0)
    bengali_byte_fallback_rate: float = Field(ge=0.0, le=100.0)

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
        if self.bengali_fallback_chars > self.bengali_chars:
            msg = "bengali_fallback_chars cannot exceed bengali_chars"
            raise ValueError(msg)
        if self.bengali_tokens > self.total_tokens:
            msg = "bengali_tokens cannot exceed total_tokens"
            raise ValueError(msg)
        if self.bengali_bytes > self.total_utf8_bytes:
            msg = "bengali_bytes cannot exceed total_utf8_bytes"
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
    overall_bengali_bpt: float = Field(ge=0.0)
    overall_bengali_byte_fallback_rate: float = Field(ge=0.0, le=100.0)
    revision: str | None = Field(
        description="Hugging Face commit the tokenizer files came from; None if unknown or local."
    )
    notes: list[str] = Field(default_factory=list)


class RunEnvironment(TokgraftBaseModel):
    """Library versions and time of an audit run, so a scorecard can be reproduced."""

    generated_at: str = Field(min_length=1, description="UTC time, ISO 8601")
    python: str = Field(min_length=1)
    packages: dict[str, str] = Field(description="Installed version of each key package")


class AuditSummary(TokgraftBaseModel):
    """Top-level Phase 1 cross-model audit output including skipped gated models."""

    environment: RunEnvironment
    benchmark_files: dict[str, str] = Field(
        description="Benchmark file name -> SHA-256 of its bytes"
    )
    reports: list[ModelAuditReport] = Field(default_factory=list)
    skipped_models: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 2: mining and vocabulary surgery
# ---------------------------------------------------------------------------

MiningStrategy = Literal["continued_bpe", "direct_add"]


class MinedToken(TokgraftBaseModel):
    """One mined Bengali piece, stored in normalized (NFC) form.

    `score` is the estimated number of tokens the piece saves on the corpus for
    `direct_add`, and the merge rank (lower means learned earlier) for `continued_bpe`.
    """

    text: str = Field(min_length=1)
    score: float


class MinedVocabulary(TokgraftBaseModel):
    """Output of `tokgraft mine`: new Bengali pieces (and merges) for one base tokenizer."""

    base_model_id: str = Field(min_length=1)
    tokenizer_family: TokenizerFamily
    strategy: MiningStrategy
    requested_tokens: int = Field(ge=1)
    actual_tokens: int = Field(ge=0)
    tokens: list[MinedToken] = Field(default_factory=list)
    merges: list[tuple[str, str]] = Field(default_factory=list)
    skipped_existing_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts(self) -> MinedVocabulary:
        if self.actual_tokens != len(self.tokens):
            msg = "actual_tokens must equal len(tokens)"
            raise ValueError(msg)
        if self.actual_tokens > self.requested_tokens:
            msg = "actual_tokens cannot exceed requested_tokens"
            raise ValueError(msg)
        texts = [t.text for t in self.tokens]
        if len(set(texts)) != len(texts):
            msg = "tokens must not contain duplicates"
            raise ValueError(msg)
        if self.strategy == "direct_add" and self.merges:
            msg = "direct_add vocabularies must not carry merges"
            raise ValueError(msg)
        return self


class SafetyCheckResult(TokgraftBaseModel):
    """Post-surgery invariants checked on the reloaded merged tokenizer."""

    special_tokens_preserved: bool
    chat_template_preserved: bool
    round_trip_passed: bool
    unreachable_tokens: list[str] = Field(default_factory=list)
    bengali_byte_fallback_rate: float = Field(ge=0.0, le=100.0)
    passed: bool
    details: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_passed(self) -> SafetyCheckResult:
        expected = (
            self.special_tokens_preserved
            and self.chat_template_preserved
            and self.round_trip_passed
            and not self.unreachable_tokens
        )
        if self.passed != expected:
            msg = "passed must be True exactly when every safety check passed"
            raise ValueError(msg)
        return self


class MergeReport(TokgraftBaseModel):
    """Output of `tokgraft merge`: what was added and whether the result is safe."""

    base_model_id: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    tokenizer_family: TokenizerFamily
    strategy: MiningStrategy
    base_vocab_size: int = Field(ge=1)
    new_vocab_size: int = Field(ge=1)
    added_token_count: int = Field(ge=0)
    safety: SafetyCheckResult
    before_audit: ModelAuditReport | None = None
    after_audit: ModelAuditReport | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_sizes(self) -> MergeReport:
        if self.new_vocab_size != self.base_vocab_size + self.added_token_count:
            msg = "new_vocab_size must equal base_vocab_size + added_token_count"
            raise ValueError(msg)
        return self


__all__ = [
    "AuditSummary",
    "MergeReport",
    "MinedToken",
    "MinedVocabulary",
    "MiningStrategy",
    "ModelAuditReport",
    "RunEnvironment",
    "SafetyCheckResult",
    "SliceMetrics",
    "TokgraftBaseModel",
    "TokenizerFamily",
]
