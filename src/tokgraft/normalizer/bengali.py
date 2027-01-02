"""Deterministic Bengali text normalizer and its Hugging Face `tokenizers` twin.

`normalize_bengali()` is the source of truth. `build_hf_normalizer()` returns a
`tokenizers.normalizers.Sequence` that gives the same output, so a tokenizer saved with it
cleans live user input the same way the mining corpus was cleaned.

One known gap (approved, plan B5): the `tokenizers` `Replace` step cannot move captured
groups, so the visual-order fix is exported as literal rules for single consonants only.
A vowel sign typed before a consonant cluster (`েক্ষত`) is fixed by `normalize_bengali()`
but not by the exported normalizer.

Canonical form notes:
- NFC stores the nukta letters য় ড় ঢ় as two characters (`য` + `়`). They are Unicode
  composition exclusions, so this two-character form is canonical (plan B1).
- NFC joins the two-part vowel signs: `ে` + `া` -> `ো`, `ে` + `ৗ` -> `ৌ`.
"""

from __future__ import annotations

import re
import unicodedata

from tokenizers import Regex, normalizers

HASANTA = "\u09cd"
ZWJ = "\u200d"
ZWNJ = "\u200c"
NUKTA = "\u09bc"
RA = "\u09b0"
YA = "\u09af"
TA = "\u09a4"
KHANDA_TA = "\u09ce"

# Pre-base vowel signs: drawn to the left of their consonant but stored after it.
PRE_BASE_VOWEL_SIGNS: tuple[str, ...] = ("\u09bf", "\u09c7", "\u09c8")  # ি ে ৈ

# Assigned Bengali consonant letters ক..হ (skipping unassigned code points) plus the
# Assamese letters ৰ ৱ. After NFC, য় ড় ঢ় appear as base letter + nukta.
BENGALI_CONSONANTS: tuple[str, ...] = tuple(
    chr(cp) for cp in range(0x0995, 0x09BA) if unicodedata.name(chr(cp), "")
) + ("\u09f0", "\u09f1")

_CONSONANT_CLASS = "[" + "".join(BENGALI_CONSONANTS) + "]"
_CONSONANT = _CONSONANT_CLASS + NUKTA + "?"
_CLUSTER = _CONSONANT + "(?:" + HASANTA + _CONSONANT + ")*"
_PRE_BASE_CLASS = "[" + "".join(PRE_BASE_VOWEL_SIGNS) + "]"

# A vowel sign at a word start: not preceded by a Bengali character or a joiner.
_WORD_START = "(?<![\u0980-\u09ff" + ZWJ + ZWNJ + "])"

# ---------------------------------------------------------------------------
# Rules shared by the Python normalizer and the exported HF normalizer.
# Patterns use literal characters (not \\u escapes) so both regex engines read them
# identically.
# ---------------------------------------------------------------------------

# ত + ্ + ZWJ is the old way to type khanda-ta (ৎ).
_KHANDA_TA_PATTERN = TA + HASANTA + ZWJ
# A ZWJ before a hasanta, except the one in র‍্য (র + ZWJ + ্ + য).
_ZWJ_BEFORE_HASANTA_PATTERN = "(?<!" + RA + ")" + ZWJ + "(?=" + HASANTA + ")|" + ZWJ + (
    "(?=" + HASANTA + "(?!" + YA + "))"
)
# A ZWNJ before a hasanta, or any joiner right after a hasanta.
_JOINER_NEAR_HASANTA_PATTERN = ZWNJ + "(?=" + HASANTA + ")|(?<=" + HASANTA + ")[" + ZWJ + ZWNJ + "]"
_DUPLICATE_HASANTA_PATTERN = HASANTA + "{2,}"

_CANONICAL_RULES: tuple[tuple[str, str], ...] = (
    (_KHANDA_TA_PATTERN, KHANDA_TA),
    (_ZWJ_BEFORE_HASANTA_PATTERN, ""),
    (_JOINER_NEAR_HASANTA_PATTERN, ""),
    (_DUPLICATE_HASANTA_PATTERN, HASANTA),
)
_COMPILED_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement) for pattern, replacement in _CANONICAL_RULES
)

# The cluster must end cleanly: `েক্` (cluster cut off by a dangling hasanta) is left alone,
# matching the exported single-consonant rules.
_VISUAL_ORDER_RE = re.compile(
    _WORD_START + "(" + _PRE_BASE_CLASS + ")(" + _CLUSTER + ")(?![" + NUKTA + HASANTA + "])"
)


def _fix_visual_order(text: str) -> str:
    """Move a word-initial pre-base vowel sign after the consonant cluster that follows it."""
    return _VISUAL_ORDER_RE.sub(lambda m: m.group(2) + m.group(1), text)


def normalize_bengali(text: str, *, fix_visual_order: bool = True) -> str:
    """Return the canonical form of `text`. Pure, deterministic and idempotent.

    Steps, in order:
    1. NFC.
    2. ত + ্ + ZWJ -> ৎ.
    3. Remove ZWJ/ZWNJ next to a hasanta, keeping the ZWJ in র‍্য.
    4. Collapse repeated hasantas.
    5. Move a word-initial ি/ে/ৈ after the consonant or cluster it belongs to
       (`েক` -> `কে`, `েক্ষত` -> `ক্ষেত`), when `fix_visual_order` is True.
    6. NFC again, so a moved `ে` joins a following `া` or `ৗ` (`েকা` -> `কো`).

    Non-Bengali text passes through unchanged except for NFC.
    """
    result = unicodedata.normalize("NFC", text)
    for pattern, replacement in _COMPILED_RULES:
        result = pattern.sub(replacement, result)
    if fix_visual_order:
        result = _fix_visual_order(result)
    return unicodedata.normalize("NFC", result)


def _single_consonant_visual_order_rules() -> list[tuple[str, str]]:
    """Literal (pattern, replacement) rules: `িক` -> `কি` for every single consonant."""
    rules: list[tuple[str, str]] = []
    for sign in PRE_BASE_VOWEL_SIGNS:
        for consonant in BENGALI_CONSONANTS:
            # Consonant + nukta first, so `েড়` moves as a unit.
            rules.append(
                (_WORD_START + sign + consonant + NUKTA + "(?!" + HASANTA + ")",
                 consonant + NUKTA + sign)
            )
            rules.append(
                (_WORD_START + sign + consonant + "(?![" + NUKTA + HASANTA + "])",
                 consonant + sign)
            )
    return rules


def build_hf_normalizer(*, fix_visual_order: bool = True) -> normalizers.Sequence:
    """Return a `tokenizers` normalizer equivalent to `normalize_bengali()`.

    Equivalent for every input except a pre-base vowel sign typed before a consonant
    *cluster*, which only `normalize_bengali()` fixes (see module docstring).
    """
    steps: list[normalizers.Normalizer] = [normalizers.NFC()]
    steps.extend(
        normalizers.Replace(Regex(pattern), replacement)
        for pattern, replacement in _CANONICAL_RULES
    )
    if fix_visual_order:
        steps.extend(
            normalizers.Replace(Regex(pattern), replacement)
            for pattern, replacement in _single_consonant_visual_order_rules()
        )
    steps.append(normalizers.NFC())
    return normalizers.Sequence(steps)


__all__ = [
    "BENGALI_CONSONANTS",
    "PRE_BASE_VOWEL_SIGNS",
    "build_hf_normalizer",
    "normalize_bengali",
]
