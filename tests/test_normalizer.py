"""Tests for the deterministic Bengali normalizer and its exported HF twin."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, normalizers

from tokgraft.normalizer import build_hf_normalizer, normalize_bengali
from tokgraft.normalizer.bengali import BENGALI_CONSONANTS

ZWJ = "\u200d"
ZWNJ = "\u200c"

# (input, expected) pairs. Both normalizers must agree on all of these.
PARITY_CASES: list[tuple[str, str]] = [
    # Nukta letters: both typings end in the two-character NFC form (plan B1).
    ("\u09df", "\u09af\u09bc"),  # য় precomposed -> য + ়
    ("\u09af\u09bc", "\u09af\u09bc"),  # য + ় unchanged
    ("\u09dc", "\u09a1\u09bc"),  # ড়
    ("\u09dd", "\u09a2\u09bc"),  # ঢ়
    ("বড়", "বড়"),
    # Two-part vowel signs join.
    ("ক\u09c7\u09be", "কো"),  # ে + া -> ো
    ("ক\u09c7\u09d7", "কৌ"),  # ে + ৗ -> ৌ
    # Khanda-ta typed as ত + ্ + ZWJ.
    ("উ\u09a4\u09cd" + ZWJ, "উৎ"),
    # র‍্য keeps its ZWJ.
    ("র" + ZWJ + "্য", "র" + ZWJ + "্য"),
    ("র‍্যাব", "র‍্যাব"),
    # Stray joiners next to a hasanta are removed.
    ("ক" + ZWNJ + "্ষ", "ক্ষ"),
    ("ক্" + ZWNJ + "ষ", "ক্ষ"),
    ("ক" + ZWJ + "্ষ", "ক্ষ"),
    ("ক্" + ZWJ + "ষ", "ক্ষ"),
    ("র" + ZWJ + "্ক", "র্ক"),  # ZWJ kept only before ্য
    # Duplicate hasantas collapse.
    ("ক্্ষ", "ক্ষ"),
    ("ক্্্ষ", "ক্ষ"),
    # Visual-order fix, single consonants.
    ("\u09bfক", "কি"),  # িক -> কি
    ("\u09c7ক", "কে"),  # েক -> কে
    ("\u09c8ক", "কৈ"),  # ৈক -> কৈ
    ("\u09c7কা", "কো"),  # েকা -> কো (moved ে joins া)
    ("আমি \u09c7স", "আমি সে"),
    ("(\u09bfক)", "(কি)"),
    ("\u09c7\u09a1\u09bc", "\u09a1\u09bc\u09c7"),  # েড় -> ড়ে
    # Already correct text is untouched.
    ("কি", "কি"),
    ("আমার সোনার বাংলা", "আমার সোনার বাংলা"),
    ("ক্ষমা", "ক্ষমা"),
    ("hello world 123", "hello world 123"),
    ("", ""),
]


@pytest.mark.parametrize(("text", "expected"), PARITY_CASES)
def test_normalize_bengali_expected_output(text: str, expected: str) -> None:
    assert normalize_bengali(text) == expected


@pytest.mark.parametrize(("text", "expected"), PARITY_CASES)
def test_hf_normalizer_matches_python(text: str, expected: str) -> None:
    assert build_hf_normalizer().normalize_str(text) == normalize_bengali(text) == expected


@pytest.mark.parametrize(("text", "_expected"), PARITY_CASES)
def test_normalize_bengali_is_idempotent(text: str, _expected: str) -> None:
    once = normalize_bengali(text)
    assert normalize_bengali(once) == once


def test_output_is_nfc() -> None:
    for text, _ in PARITY_CASES:
        out = normalize_bengali(text)
        assert unicodedata.normalize("NFC", out) == out


def test_both_nukta_typings_are_identical() -> None:
    assert normalize_bengali("বড়ো") == normalize_bengali("ব\u09a1\u09bcো")
    assert normalize_bengali("য়") == normalize_bengali("য\u09bc")


def test_cluster_visual_order_is_python_only() -> None:
    """Known drift (plan B5): only the Python normalizer fixes a sign before a cluster."""
    text = "\u09c7ক্ষত"  # েক্ষত
    assert normalize_bengali(text) == "ক্ষেত"
    assert build_hf_normalizer().normalize_str(text) == text


def test_dangling_hasanta_is_not_reordered() -> None:
    text = "\u09c7ক্"
    assert normalize_bengali(text) == text
    assert build_hf_normalizer().normalize_str(text) == text


def test_sign_inside_a_word_is_not_moved() -> None:
    # A vowel sign after a Bengali letter is already in logical order.
    assert normalize_bengali("কিক") == "কিক"
    assert normalize_bengali("আ\u09bfক") == "আ\u09bfক"


def test_fix_visual_order_can_be_disabled() -> None:
    assert normalize_bengali("\u09bfক", fix_visual_order=False) == "\u09bfক"
    hf = build_hf_normalizer(fix_visual_order=False)
    assert hf.normalize_str("\u09bfক") == "\u09bfক"


def test_every_single_consonant_reorders_in_both() -> None:
    hf = build_hf_normalizer()
    for consonant in BENGALI_CONSONANTS:
        for sign in ("\u09bf", "\u09c7", "\u09c8"):
            text = sign + consonant
            assert normalize_bengali(text) == consonant + sign
            assert hf.normalize_str(text) == consonant + sign


def test_hf_normalizer_survives_tokenizer_json_round_trip(tmp_path: Path) -> None:
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.normalizer = build_hf_normalizer()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    reloaded = Tokenizer.from_file(str(path))
    assert reloaded.normalizer is not None
    for text, expected in PARITY_CASES:
        assert reloaded.normalizer.normalize_str(text) == expected
    assert json.loads(path.read_text(encoding="utf-8"))["normalizer"]["type"] == "Sequence"


def test_benchmarks_are_stable(benchmarks_dir: Path) -> None:
    """The benchmark text is already clean, so normalizing it changes nothing."""
    for path in sorted(benchmarks_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        assert normalize_bengali(text) == text, path.name
        assert build_hf_normalizer().normalize_str(text) == text, path.name


def test_hf_normalizer_type() -> None:
    assert isinstance(build_hf_normalizer(), normalizers.Sequence)
