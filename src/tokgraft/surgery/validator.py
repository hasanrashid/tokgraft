"""Post-surgery safety checks and the before-vs-after scorecard.

All checks run on the tokenizer as reloaded from `output_dir` through `AutoTokenizer`
(the way a user will load it), compared with the original base tokenizer.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tokgraft.normalizer import normalize_bengali
from tokgraft.profiler.engine import (
    BENGALI_CHAR_RE,
    detect_tokenizer_family,
    is_byte_fallback_token,
)
from tokgraft.schemas import SafetyCheckResult

CHAT_TEST_CONVERSATION: list[dict[str, str]] = [
    {"role": "user", "content": "বাংলা পরীক্ষা"},
    {"role": "assistant", "content": "ঠিক আছে।"},
]

# Used for round-trip and fallback checks when no benchmark folder is given.
DEFAULT_TEST_SENTENCES: tuple[str, ...] = (
    "আমার সোনার বাংলা, আমি তোমায় ভালোবাসি।",
    "রাষ্ট্রের লক্ষ্য হলো সূক্ষ্ম ও তীক্ষ্ণ বিশ্লেষণ।",
    "উৎসবের দিনে র‍্যাব সদস্যরা ক্ষমা চাইলেন।",
    "ঋতু, ঐতিহ্য, ঔষধ, ৎ, ঃ, ঁ — ০১২৩৪৫৬৭৮৯ টাকা ৳",
    "Mixed text: Qwen and বাংলা 2027.",
)

# SentencePiece marks a word start with this character.
SP_SPACE = "\u2581"

# Consonants put in front of a piece that starts with a vowel sign, to test reachability.
CARRIERS: tuple[str, ...] = ("ক", "ম", "স", "ল", "ঝ", "ঞ")


@dataclass
class ValidationInputs:
    """What the validator needs besides the two tokenizers."""

    new_tokens: Mapping[str, int]
    test_sentences: Sequence[str] = field(default_factory=lambda: list(DEFAULT_TEST_SENTENCES))
    in_memory_encode: Callable[[str], list[int]] | None = None
    extra_round_trip_problems: Sequence[str] = ()


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def check_special_tokens(base: Any, merged: Any) -> list[str]:
    """Every special/added token and every base vocab entry keeps its ID."""
    problems: list[str] = []
    base_added: Mapping[int, Any] = getattr(base, "added_tokens_decoder", {}) or {}
    merged_added: Mapping[int, Any] = getattr(merged, "added_tokens_decoder", {}) or {}
    for token_id, token in base_added.items():
        other = merged_added.get(token_id)
        if other is None or str(other) != str(token):
            problems.append(f"added token {token!s} (ID {token_id}) changed to {other!s}")
    for name in ("bos_token", "eos_token", "unk_token", "pad_token"):
        before = getattr(base, f"{name}_id", None)
        after = getattr(merged, f"{name}_id", None)
        if before != after:
            problems.append(f"{name}_id changed from {before} to {after}")
    base_vocab: dict[str, int] = base.get_vocab()
    merged_vocab: dict[str, int] = merged.get_vocab()
    changed = [tok for tok, idx in base_vocab.items() if merged_vocab.get(tok) != idx]
    if changed:
        problems.append(f"{len(changed)} existing vocab IDs changed, e.g. {changed[:3]!r}")
    return problems


def check_chat_template(base: Any, merged: Any) -> list[str]:
    """Template text unchanged, and it renders the test chat with the same control tokens."""
    base_template = getattr(base, "chat_template", None)
    if not base_template:
        return []
    problems: list[str] = []
    if getattr(merged, "chat_template", None) != base_template:
        problems.append("chat_template text changed")
        return problems
    try:
        rendered_base = base.apply_chat_template(CHAT_TEST_CONVERSATION, tokenize=False)
        rendered_merged = merged.apply_chat_template(CHAT_TEST_CONVERSATION, tokenize=False)
    except Exception as exc:  # noqa: BLE001 - report any rendering failure as a check failure
        return [f"chat template failed to render: {type(exc).__name__}: {exc}"]
    if rendered_base != rendered_merged:
        problems.append("rendered chat differs")
        return problems
    special_ids = set(getattr(base, "all_special_ids", []) or [])
    special_ids |= {int(i) for i in (getattr(base, "added_tokens_decoder", {}) or {})}
    before = [i for i in _encode(base, str(rendered_base)) if i in special_ids]
    after = [i for i in _encode(merged, str(rendered_merged)) if i in special_ids]
    if before != after:
        problems.append(f"control tokens in the rendered chat differ: {before} vs {after}")
    return problems


def _decode(tokenizer: Any, ids: list[int]) -> str:
    out = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return out if isinstance(out, str) else "".join(out)


def check_round_trip(
    merged: Any, sentences: Sequence[str], family: str,
    in_memory_encode: Callable[[str], list[int]] | None,
) -> list[str]:
    """decode(encode(s)) == s on normalized text; reload keeps IDs and the Bengali normalizer."""
    problems: list[str] = []
    for raw in sentences:
        sentence = normalize_bengali(raw)
        ids = _encode(merged, sentence)
        decoded = _decode(merged, ids)
        if family == "sentencepiece":
            decoded = decoded.lstrip(" ")
        if decoded != sentence:
            problems.append(f"round trip changed {sentence!r} into {decoded!r}")
        if in_memory_encode is not None and in_memory_encode(sentence) != ids:
            problems.append(f"reloaded IDs differ from in-memory IDs for {sentence!r}")
    backend = getattr(merged, "backend_tokenizer", None)
    normalizer = getattr(backend, "normalizer", None)
    probe = "ক\u200c্ষ"  # ক + ZWNJ + ্ + ষ -> ক্ষ
    if normalizer is None or normalizer.normalize_str(probe) != "ক্ষ":
        problems.append("reloaded tokenizer does not apply the Bengali normalizer")
    return problems


def _reachable_after_carrier(merged: Any, text: str, token_id: int) -> bool:
    """A piece that starts with a vowel sign (`িক`, from continued_bpe) never starts a word.

    Alone, the normalizer may reorder it (`িক` -> `কি`). So test it after a consonant:
    `ম` + `িক` must end with the piece's own ID. Several consonants are tried, because a
    mined syllable can swallow the pair (`ক` + `ে` is the added token `কে`).
    """
    for carrier in CARRIERS:
        ids = _encode(merged, carrier + text)
        if ids and ids[-1] == token_id and _decode(merged, ids[:-1]) == carrier:
            return True
    return False


def _reachable_after_anchor(merged: Any, source: str, token_id: int) -> bool:
    """A `▁করে` piece only follows other text: some tokenizers drop a leading space.

    So `.` + ` করে` must end with the piece's own ID.
    """
    ids = _encode(merged, "." + source)
    return bool(ids) and ids[-1] == token_id and _decode(merged, ids[:-1]).strip() == "."


def find_unreachable(merged: Any, new_tokens: Mapping[str, int], family: str) -> list[str]:
    """A new token is reachable only if encoding its text alone gives exactly [its ID].

    SentencePiece may put one word-start piece (`▁`) in front. Space-prefixed pieces
    (` করে` for Byte-Level BPE, `▁করে` for SentencePiece) are encoded with their space.
    """
    unreachable: list[str] = []
    space_id: int | None = None
    if family == "sentencepiece":
        converted = merged.convert_tokens_to_ids(SP_SPACE)
        space_id = converted if isinstance(converted, int) else None
    for text, token_id in new_tokens.items():
        # `▁করে` (SentencePiece) is what ` করে` becomes; encode it the way text reaches it.
        source = " " + text[1:] if family == "sentencepiece" and text.startswith(SP_SPACE) else text
        ids = _encode(merged, source)
        if ids == [token_id]:
            continue
        if space_id is not None and ids == [space_id, token_id]:
            continue
        if source != text and _reachable_after_anchor(merged, source, token_id):
            continue
        if text and unicodedata.category(text[0]) in ("Mn", "Mc") and _reachable_after_carrier(
            merged, text, token_id
        ):
            continue
        unreachable.append(text)
    return unreachable


def bengali_fallback_rate(tokenizer: Any, sentences: Sequence[str]) -> float:
    """Percent of Bengali characters that end up in a byte-fallback token (Phase 1 rule)."""
    family = detect_tokenizer_family(tokenizer)
    unk = getattr(tokenizer, "unk_token_id", None)
    bengali_chars = 0
    fallback_chars = 0
    for raw in sentences:
        text = normalize_bengali(raw)
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        for token_id, (start, end) in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
            span = text[start:end]
            n_bn = len(BENGALI_CHAR_RE.findall(span))
            if n_bn == 0:
                continue
            token_str = tokenizer.convert_ids_to_tokens([token_id])[0]
            if is_byte_fallback_token(
                token_id=token_id, token_str=token_str, family=family,
                tokenizer=tokenizer, unk_token_id=unk,
            ):
                fallback_chars += n_bn
        bengali_chars += len(BENGALI_CHAR_RE.findall(text))
    return 0.0 if bengali_chars == 0 else fallback_chars / bengali_chars * 100.0


def check_sentencepiece_agreement(
    *, base: Any, base_model: Path, merged: Any, new_model: Path, sentences: Sequence[str]
) -> list[str]:
    """`tokenizer.model` and `tokenizer.json` give the same IDs after surgery.

    Only sentences on which the two base files already agreed are compared: the Hugging
    Face conversion of a SentencePiece model can differ from it on some text (measured on
    a small test model: `hello world` gave 2 pieces in SentencePiece and 3 in the fast
    tokenizer), and that is not caused by the surgery.
    """
    import sentencepiece as spm  # local import: only needed for Gemma

    base_sp = spm.SentencePieceProcessor(model_file=str(base_model))
    new_sp = spm.SentencePieceProcessor(model_file=str(new_model))
    problems: list[str] = []
    compared = 0
    for raw in sentences:
        text = normalize_bengali(raw)
        if list(base_sp.encode(text)) != _encode(base, text):
            continue
        compared += 1
        if list(new_sp.encode(text)) != _encode(merged, text):
            problems.append(f"tokenizer.model and tokenizer.json disagree on {text!r}")
    if compared == 0:
        problems.append("no test sentence on which the base .model and .json agree")
    return problems


def run_safety_checks(base: Any, merged: Any, inputs: ValidationInputs) -> SafetyCheckResult:
    """Run every check and collect a SafetyCheckResult with a reason for each failure."""
    family = detect_tokenizer_family(merged)
    special = check_special_tokens(base, merged)
    template = check_chat_template(base, merged)
    round_trip = check_round_trip(
        merged, inputs.test_sentences, family, inputs.in_memory_encode
    ) + list(inputs.extra_round_trip_problems)
    unreachable = find_unreachable(merged, inputs.new_tokens, family)
    fallback = bengali_fallback_rate(merged, inputs.test_sentences)
    details = special + template + round_trip
    if unreachable:
        details.append(f"{len(unreachable)} unreachable new tokens, e.g. {unreachable[:5]!r}")
    return SafetyCheckResult(
        special_tokens_preserved=not special,
        chat_template_preserved=not template,
        round_trip_passed=not round_trip,
        unreachable_tokens=unreachable,
        bengali_byte_fallback_rate=fallback,
        passed=not (special or template or round_trip or unreachable),
        details=details,
    )


__all__ = [
    "CHAT_TEST_CONVERSATION",
    "DEFAULT_TEST_SENTENCES",
    "ValidationInputs",
    "bengali_fallback_rate",
    "check_chat_template",
    "check_round_trip",
    "check_sentencepiece_agreement",
    "check_special_tokens",
    "find_unreachable",
    "run_safety_checks",
]
