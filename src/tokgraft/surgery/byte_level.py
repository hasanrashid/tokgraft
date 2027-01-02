"""Byte-Level BPE (Qwen, Llama-3) vocabulary merger.

What it writes to `output_dir`:
- `tokenizer.json` with
  - the Bengali normalizer in front of the existing one (wrapped in a `Sequence`),
  - for `continued_bpe`: new byte-level vocab entries and merges appended after every
    existing ID,
  - for `direct_add` (plan B3): the mined pieces as non-special added tokens, matched on
    normalized text before the pre-tokenizer cuts the text, so `ক্ষ` stays whole,
  - single Bengali characters that the base splits into several byte tokens (plan M1),
    also as added tokens, so no Bengali letter falls back to raw bytes.
- `tokenizer_config.json` with `"tokenizer_class": "PreTrainedTokenizerFast"` (plan B4),
  so `AutoTokenizer` keeps the edited normalizer instead of rebuilding Qwen's from code.

Existing token IDs, special tokens and the chat template are never changed.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Tokenizer, normalizers
from transformers import PreTrainedTokenizerFast

from tokgraft.miner.engine import append_bytelevel_merges, backend_of, bytelevel_to_text
from tokgraft.normalizer import build_hf_normalizer, normalize_bengali
from tokgraft.schemas import MinedVocabulary

FAST_TOKENIZER_CLASS = "PreTrainedTokenizerFast"


@dataclass
class SurgeryResult:
    """What a merger added, for the validator and the report."""

    output_dir: Path
    new_tokens: dict[str, int] = field(default_factory=dict)  # text -> new ID
    fallback_chars_added: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    in_memory: Any = None  # the edited tokenizer before it is reloaded from disk


def assigned_bengali_chars() -> list[str]:
    """Every assigned Bengali code point (U+0980..U+09FF) that survives normalization.

    `ড়` `ঢ়` `য়` (U+09DC, U+09DD, U+09DF) are left out: the normalizer always splits them
    into letter + nukta, so a token for the one-character form could never be produced.
    """
    chars = [chr(cp) for cp in range(0x0980, 0x0A00) if unicodedata.name(chr(cp), "")]
    return [c for c in chars if normalize_bengali(c) == c]


def wrap_normalizer(existing: normalizers.Normalizer | None) -> normalizers.Normalizer:
    """Put the Bengali normalizer in front of the tokenizer's existing normalizer."""
    bengali = build_hf_normalizer()
    if existing is None:
        return bengali
    return normalizers.Sequence([bengali, existing])


def set_fast_tokenizer_class(output_dir: Path) -> None:
    """Point `tokenizer_config.json` at the generic fast class (keeps tokenizer.json edits)."""
    config_path = output_dir / "tokenizer_config.json"
    config: dict[str, Any] = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tokenizer_class"] = FAST_TOKENIZER_CLASS
    text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    config_path.write_text(text, encoding="utf-8")


def _append_bpe_merges(
    tokenizer_path: Path, vocab: MinedVocabulary, result: SurgeryResult
) -> None:
    """continued_bpe: append new byte-level vocab entries and merges after every existing ID."""
    data: dict[str, Any] = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    added = append_bytelevel_merges(data, vocab.merges)
    skipped = len(vocab.merges) - len(added)
    if skipped:
        result.notes.append(f"{skipped} merges skipped (already present or missing a part)")
    for piece, token_id in added.items():
        text = bytelevel_to_text(piece)
        result.new_tokens[text if text is not None else piece] = token_id
    tokenizer_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _is_single_token(backend: Tokenizer, text: str) -> bool:
    return len(backend.encode(text, add_special_tokens=False).ids) == 1


def merge_byte_level(
    *,
    tokenizer: Any,
    vocab: MinedVocabulary,
    output_dir: Path,
    add_fallback_chars: bool = True,
) -> SurgeryResult:
    """Write an upgraded copy of a Byte-Level BPE tokenizer into `output_dir`."""
    result = SurgeryResult(output_dir=output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normalizer in front of the existing one; save a copy with every original file.
    backend = backend_of(tokenizer)
    backend.normalizer = wrap_normalizer(backend.normalizer)
    tokenizer.save_pretrained(str(output_dir))

    # 2. continued_bpe: new vocab entries + merges in tokenizer.json.
    if vocab.strategy == "continued_bpe":
        _append_bpe_merges(output_dir / "tokenizer.json", vocab, result)

    # 3. Reload exactly what is on disk (the generic class keeps the file as written).
    merged: Any = PreTrainedTokenizerFast.from_pretrained(str(output_dir))
    merged_backend = backend_of(merged)

    # 4. Added tokens: mined pieces (direct_add) and single Bengali characters that the
    #    tokenizer still splits into several byte tokens.
    to_add: list[str] = []
    if vocab.strategy == "direct_add":
        for token in vocab.tokens:
            if _is_single_token(merged_backend, token.text):
                result.notes.append(f"already a single token, not added: {token.text!r}")
                continue
            to_add.append(token.text)
    if add_fallback_chars:
        guard_chars = assigned_bengali_chars()
        if vocab.strategy == "direct_add":
            # The normalizer keeps ZWJ in `র‍্য` and ZWNJ away from a hasanta; Qwen splits
            # each into two partial-byte tokens (measured: the only fallback tokens left on
            # the benchmarks after direct_add came from the ZWJ in `র‍্য`).
            guard_chars += ["\u200d", "\u200c"]
        for char in guard_chars:
            if char in to_add:
                continue
            # direct_add: every Bengali character becomes an added token, so no Bengali text
            # is left for byte-level BPE to cut into partial bytes. Measured on the
            # benchmarks (Qwen2.5, 257 mined pieces): fertility 4.58 -> 4.46 and Bengali
            # byte fallback 16.16% -> 0.00%. continued_bpe: only characters that are still
            # several tokens, because single-character added tokens would split the
            # multi-character chunks its merges are built for (`ের` = `ে` + `র`).
            # continued_bpe: also skip a character that a new merged token contains
            # (` ঝ`, `্ঘ`, `াঁ`): as an added token it would cut that token apart.
            if vocab.strategy == "continued_bpe" and any(
                char in text for text in result.new_tokens
            ):
                continue
            if vocab.strategy == "direct_add" or not _is_single_token(merged_backend, char):
                to_add.append(char)
                result.fallback_chars_added.append(char)
    if to_add:
        merged.add_tokens(
            [
                AddedToken(text, single_word=False, lstrip=False, rstrip=False, normalized=True,
                           special=False)
                for text in to_add
            ]
        )
        for text in to_add:
            result.new_tokens[text] = int(merged.convert_tokens_to_ids(text))

    merged.save_pretrained(str(output_dir))
    set_fast_tokenizer_class(output_dir)
    result.in_memory = merged
    return result


__all__ = [
    "FAST_TOKENIZER_CLASS",
    "SurgeryResult",
    "assigned_bengali_chars",
    "merge_byte_level",
    "set_fast_tokenizer_class",
    "wrap_normalizer",
]
