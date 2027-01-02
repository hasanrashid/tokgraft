"""Stage 3: Architecture-aware Byte-Level BPE and SentencePiece ModelProto surgery (Phase 2)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from tokgraft.miner.engine import check_supported_family
from tokgraft.normalizer import normalize_bengali
from tokgraft.profiler.engine import (
    default_revision_resolver,
    default_tokenizer_loader,
    detect_tokenizer_family,
    load_benchmark_slices,
    profile_model,
)
from tokgraft.schemas import MergeReport, MinedVocabulary
from tokgraft.surgery.byte_level import SurgeryResult, merge_byte_level
from tokgraft.surgery.sentencepiece import (
    SP_MODEL_FILE,
    locate_sentencepiece_model,
    merge_sentencepiece,
)
from tokgraft.surgery.validator import (
    DEFAULT_TEST_SENTENCES,
    ValidationInputs,
    check_sentencepiece_agreement,
    run_safety_checks,
)

# Qwen2.5 / Qwen3 embedding matrices have 151,936 rows (config.json vocab_size).
QWEN_EMBEDDING_ROWS = 151_936


def _default_merged_loader(path: str) -> Any:
    return AutoTokenizer.from_pretrained(path, use_fast=True)


def _test_sentences(benchmarks_dir: Path | None) -> list[str]:
    sentences = list(DEFAULT_TEST_SENTENCES)
    if benchmarks_dir is not None:
        for _, text in load_benchmark_slices(benchmarks_dir):
            sentences.extend(line.strip() for line in text.splitlines() if line.strip())
    return sentences


def merge_vocabulary(
    *,
    base_model_id: str,
    vocab: MinedVocabulary,
    output_dir: Path,
    benchmarks_dir: Path | None = None,
    tokenizer_loader: Callable[[str], Any] = default_tokenizer_loader,
    merged_loader: Callable[[str], Any] = _default_merged_loader,
    add_fallback_chars: bool = True,
) -> MergeReport:
    """Add `vocab` to the base tokenizer, save it to `output_dir`, and check it.

    Dispatches by tokenizer family: Byte-Level BPE (Qwen, Llama) or SentencePiece (Gemma).
    WordPiece (BanglaBERT) is rejected.
    """
    if Path(base_model_id).resolve() == output_dir.resolve():
        msg = "output_dir must differ from the base tokenizer folder."
        raise ValueError(msg)

    base = tokenizer_loader(base_model_id)
    family = detect_tokenizer_family(base)
    check_supported_family(family)
    if vocab.tokenizer_family != family:
        msg = (
            f"Mined vocabulary is for a {vocab.tokenizer_family} tokenizer, but "
            f"'{base_model_id}' is {family}. Mine again for this model."
        )
        raise ValueError(msg)

    # The mergers edit the tokenizer they get, so give them their own copy.
    work = tokenizer_loader(base_model_id)
    result: SurgeryResult
    if family == "byte_level_bpe":
        result = merge_byte_level(
            tokenizer=work, vocab=vocab, output_dir=output_dir,
            add_fallback_chars=add_fallback_chars,
        )
    else:
        result = merge_sentencepiece(
            tokenizer=work, base_model_id=base_model_id, vocab=vocab,
            output_dir=output_dir, add_fallback_chars=add_fallback_chars,
        )

    merged = merged_loader(str(output_dir))
    sentences = _test_sentences(benchmarks_dir)
    in_memory = result.in_memory
    extra_problems: list[str] = []
    if family == "sentencepiece":
        extra_problems = check_sentencepiece_agreement(
            base=base,
            base_model=locate_sentencepiece_model(base, base_model_id),
            merged=merged,
            new_model=output_dir / SP_MODEL_FILE,
            sentences=sentences,
        )
    safety = run_safety_checks(
        base,
        merged,
        ValidationInputs(
            new_tokens=result.new_tokens,
            test_sentences=sentences,
            in_memory_encode=(
                (lambda s: list(in_memory.encode(s, add_special_tokens=False)))
                if in_memory is not None
                else None
            ),
            extra_round_trip_problems=extra_problems,
        ),
    )

    before_audit = after_audit = None
    if benchmarks_dir is not None:
        slices = [(name, normalize_bengali(text))
                  for name, text in load_benchmark_slices(benchmarks_dir)]
        before_audit = profile_model(
            model_id=base_model_id, tokenizer=base, slices=slices,
            revision=default_revision_resolver(base_model_id),
        )
        after_audit = profile_model(
            model_id=str(output_dir), tokenizer=merged, slices=slices, revision=None,
        )

    base_size = len(base)
    new_size = len(merged)
    notes = list(result.notes)
    if result.fallback_chars_added:
        notes.append(
            f"added {len(result.fallback_chars_added)} single Bengali characters as tokens "
            f"(byte-fallback guard): {''.join(result.fallback_chars_added)}"
        )
    if result.new_tokens:
        ids = sorted(result.new_tokens.values())
        notes.append(f"new IDs {ids[0]}..{ids[-1]}")
        if ids[-1] >= QWEN_EMBEDDING_ROWS and base_model_id.lower().startswith("qwen/"):
            spare = max(0, QWEN_EMBEDDING_ROWS - ids[0])
            notes.append(
                f"only the first {spare} new IDs fit in Qwen's {QWEN_EMBEDDING_ROWS} embedding "
                "rows; Phase 3 must resize the embeddings"
            )
    if new_size - base_size != len(result.new_tokens):
        notes.append(
            f"vocab grew by {new_size - base_size} but {len(result.new_tokens)} tokens were "
            "recorded as new"
        )

    return MergeReport(
        base_model_id=base_model_id,
        output_dir=str(output_dir),
        tokenizer_family=family,
        strategy=vocab.strategy,
        base_vocab_size=base_size,
        new_vocab_size=new_size,
        added_token_count=new_size - base_size,
        safety=safety,
        before_audit=before_audit,
        after_audit=after_audit,
        notes=notes,
    )


def save_merge_report(report: MergeReport, path: Path) -> None:
    """Write a MergeReport as indented UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


__all__ = ["merge_vocabulary", "save_merge_report"]
