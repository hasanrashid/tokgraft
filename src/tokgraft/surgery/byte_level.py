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

from tokgraft.miner.engine import backend_of, bytelevel_to_text
from tokgraft.normalizer import build_hf_normalizer
from tokgraft.schemas import MinedVocabulary

FAST_TOKENIZER_CLASS = "PreTrainedTokenizerFast"


@dataclass
class SurgeryResult:
    """What a merger added, for the validator and the report."""

    output_dir: Path
    new_tokens: dict[str, int] = field(default_factory=dict)  # text -> new ID
    fallback_chars_added: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def assigned_bengali_chars() -> list[str]:
    """Every assigned code point in the Bengali block U+0980..U+09FF."""
    return [chr(cp) for cp in range(0x0980, 0x0A00) if unicodedata.name(chr(cp), "")]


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
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _max_id(tokenizer_json: dict[str, Any]) -> int:
    vocab_ids = list(tokenizer_json["model"]["vocab"].values())
    added_ids = [entry["id"] for entry in tokenizer_json.get("added_tokens", [])]
    return max(vocab_ids + added_ids)


def _append_bpe_merges(
    tokenizer_path: Path, vocab: MinedVocabulary, result: SurgeryResult
) -> None:
    """continued_bpe: append new byte-level vocab entries and merges after every existing ID."""
    data: dict[str, Any] = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    model = data["model"]
    model_vocab: dict[str, int] = model["vocab"]
    merges: list[Any] = model["merges"]
    merges_as_lists = bool(merges) and isinstance(merges[0], list)
    next_id = _max_id(data) + 1
    for left, right in vocab.merges:
        merged = left + right
        if merged in model_vocab:
            continue
        if left not in model_vocab or right not in model_vocab:
            result.notes.append(f"skipped merge with missing part: {left!r} + {right!r}")
            continue
        model_vocab[merged] = next_id
        text = bytelevel_to_text(merged)
        result.new_tokens[text if text is not None else merged] = next_id
        next_id += 1
        merges.append([left, right] if merges_as_lists else f"{left} {right}")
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
        for char in assigned_bengali_chars():
            if char not in to_add and not _is_single_token(merged_backend, char):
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
    return result


__all__ = [
    "FAST_TOKENIZER_CLASS",
    "SurgeryResult",
    "assigned_bengali_chars",
    "merge_byte_level",
    "set_fast_tokenizer_class",
    "wrap_normalizer",
]
