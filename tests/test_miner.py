"""Offline tests for the Bengali subword miner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from transformers import AutoTokenizer

from tokgraft.miner.engine import (
    WORDPIECE_REJECTION,
    bytelevel_to_text,
    count_bengali_words,
    count_conjuncts_and_syllables,
    count_word_contexts,
    is_bengali_piece,
    is_boundary_aligned,
    is_space_prefixed_piece,
    load_corpus_lines,
    load_mined_vocabulary,
    mine_bengali_vocab,
    save_mined_vocabulary,
    text_to_bytelevel,
)
from tokgraft.schemas import MinedToken, MinedVocabulary


def _loader(path: str) -> Any:
    return AutoTokenizer.from_pretrained(path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("piece", "expected"),
    [
        ("ক্ষমা", True),
        ("ক্ষ", True),
        ("ড\u09bc", True),  # ড + nukta
        ("্ষম", False),  # starts with a hasanta
        ("ামা", False),  # starts with a vowel sign
        ("ক্", False),  # ends with a hasanta
        ("র\u200d", False),  # ends with a joiner
        ("", False),
    ],
)
def test_is_boundary_aligned(piece: str, expected: bool) -> None:
    assert is_boundary_aligned(piece) is expected


def test_is_bengali_piece() -> None:
    assert is_bengali_piece("বাংলা")
    assert not is_bengali_piece("abc")
    assert not is_bengali_piece("বাংলা ")
    assert not is_bengali_piece("বাংলা1")


def test_bytelevel_round_trip() -> None:
    for text in ("ক", "ক্ষমা", " বাংলা", "abc"):
        assert bytelevel_to_text(text_to_bytelevel(text)) == text
    # First two bytes of ক alone are not valid UTF-8.
    assert bytelevel_to_text(text_to_bytelevel("ক")[:2]) is None


def test_count_conjuncts_and_syllables() -> None:
    counts = count_conjuncts_and_syllables(Counter({"শিক্ষা": 3, "লক্ষ্য": 2, "বাংলা": 1}))
    assert counts["ক্ষ"] == 3
    assert counts["ক্ষা"] == 3
    assert counts["ক্ষ্য"] == 2
    assert counts["বাং"] == 1  # syllable with anusvara
    assert "্ষ" not in counts


# ---------------------------------------------------------------------------
# Corpus validation
# ---------------------------------------------------------------------------


def test_corpus_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        load_corpus_lines(tmp_path / "missing.txt")


def test_corpus_folder_without_txt(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("বাংলা", encoding="utf-8")
    with pytest.raises(ValueError, match="No .txt corpus files"):
        load_corpus_lines(tmp_path)


def test_corpus_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_corpus_lines(path)


def test_corpus_without_bengali(tmp_path: Path) -> None:
    path = tmp_path / "english.txt"
    path.write_text("hello world\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no Bengali"):
        load_corpus_lines(path)


def test_corpus_lines_are_normalized(tmp_path: Path) -> None:
    path = tmp_path / "raw.txt"
    path.write_text("ক\u200c্ষ\n\u09dfা\n", encoding="utf-8")  # ZWNJ, precomposed য়
    assert load_corpus_lines(path) == ["ক্ষ", "য\u09bcা"]


def test_count_bengali_words() -> None:
    words = count_bengali_words(["আমি বাংলা, আমি! abc"])
    assert words == Counter({"আমি": 2, "বাংলা": 1})


# ---------------------------------------------------------------------------
# Mining
# ---------------------------------------------------------------------------


def _check_vocab(vocab: MinedVocabulary) -> None:
    assert vocab.actual_tokens == len(vocab.tokens) > 0
    assert vocab.actual_tokens <= vocab.requested_tokens
    round_trip = MinedVocabulary.model_validate_json(vocab.model_dump_json())
    assert round_trip == vocab


def test_direct_add_byte_level(byte_level_dir: Path, corpus_file: Path) -> None:
    vocab = mine_bengali_vocab(
        base_model_id=str(byte_level_dir), corpus=corpus_file, num_tokens=40,
        tokenizer_loader=_loader,
    )
    _check_vocab(vocab)
    assert vocab.strategy == "direct_add"  # family default
    assert vocab.tokenizer_family == "byte_level_bpe"
    assert vocab.merges == []
    base = _loader(str(byte_level_dir))
    for token in vocab.tokens:
        assert is_space_prefixed_piece(token.text) or (
            is_bengali_piece(token.text) and is_boundary_aligned(token.text)
        )
        assert len(base.encode(token.text, add_special_tokens=False)) > 1  # not existing
    texts = {t.text for t in vocab.tokens}
    assert "ক্ষ" in texts or any("ক্ষ" in t for t in texts)
    # Words mostly follow a space, so space-prefixed pieces (` করে`) must be mined too.
    assert any(t.startswith(" ") for t in texts)


def test_count_word_contexts() -> None:
    spaced, bare = count_word_contexts(["আমি করে, (করে", "করে দেখি"])
    assert spaced == {"করে": 1, "দেখি": 1}
    assert bare == {"আমি": 1, "করে": 2}


@pytest.mark.parametrize(
    ("piece", "expected"),
    [(" করে", True), (" ক্ষমা", True), ("করে", False), (" ্ষ", False), (" ক্", False),
     ("  করে", False), (" ab", False)],
)
def test_is_space_prefixed_piece(piece: str, expected: bool) -> None:
    assert is_space_prefixed_piece(piece) is expected


def test_continued_bpe_merge_order(byte_level_dir: Path, corpus_file: Path) -> None:
    vocab = mine_bengali_vocab(
        base_model_id=str(byte_level_dir), corpus=corpus_file, num_tokens=40,
        strategy="continued_bpe", tokenizer_loader=_loader,
    )
    _check_vocab(vocab)
    assert len(vocab.merges) == vocab.actual_tokens
    base_vocab = set(_loader(str(byte_level_dir)).get_vocab())
    available = set(base_vocab)
    for left, right in vocab.merges:
        assert left in available and right in available, (left, right)
        assert left + right not in base_vocab
        available.add(left + right)
    ranks = [t.score for t in vocab.tokens]
    assert ranks == sorted(ranks)


def test_direct_add_sentencepiece(sentencepiece_dir: Path, corpus_file: Path) -> None:
    vocab = mine_bengali_vocab(
        base_model_id=str(sentencepiece_dir), corpus=corpus_file, num_tokens=30,
        tokenizer_loader=_loader,
    )
    _check_vocab(vocab)
    assert vocab.tokenizer_family == "sentencepiece"
    assert vocab.merges == []


def test_continued_bpe_sentencepiece(sentencepiece_dir: Path, corpus_file: Path) -> None:
    vocab = mine_bengali_vocab(
        base_model_id=str(sentencepiece_dir), corpus=corpus_file, num_tokens=30,
        strategy="continued_bpe", tokenizer_loader=_loader,
    )
    _check_vocab(vocab)
    assert vocab.merges == []  # SentencePiece keeps pieces only


def test_wordpiece_rejected(wordpiece_dir: Path, corpus_file: Path) -> None:
    with pytest.raises(ValueError, match="WordPiece models like BanglaBERT"):
        mine_bengali_vocab(
            base_model_id=str(wordpiece_dir), corpus=corpus_file, num_tokens=10,
            tokenizer_loader=_loader,
        )
    assert "baseline-only" in WORDPIECE_REJECTION


@pytest.mark.parametrize("num_tokens", [0, -5, 50_001])
def test_num_tokens_bounds(byte_level_dir: Path, corpus_file: Path, num_tokens: int) -> None:
    with pytest.raises(ValueError, match="num_tokens"):
        mine_bengali_vocab(
            base_model_id=str(byte_level_dir), corpus=corpus_file, num_tokens=num_tokens,
            tokenizer_loader=_loader,
        )


def test_save_and_load(tmp_path: Path) -> None:
    vocab = MinedVocabulary(
        base_model_id="x", tokenizer_family="byte_level_bpe", strategy="direct_add",
        requested_tokens=2, actual_tokens=1, tokens=[MinedToken(text="ক্ষ", score=3.0)],
        skipped_existing_count=0,
    )
    path = tmp_path / "out" / "mined.json"
    save_mined_vocabulary(vocab, path)
    assert "ক্ষ" in path.read_text(encoding="utf-8")  # readable UTF-8, not \u escapes
    assert load_mined_vocabulary(path) == vocab
    with pytest.raises(ValueError, match="does not exist"):
        load_mined_vocabulary(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# Schema rules
# ---------------------------------------------------------------------------


def _vocab(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "base_model_id": "x",
        "tokenizer_family": "byte_level_bpe",
        "strategy": "direct_add",
        "requested_tokens": 5,
        "actual_tokens": 1,
        "tokens": [{"text": "ক্ষ", "score": 1.0}],
        "merges": [],
        "skipped_existing_count": 0,
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "overrides",
    [
        {"actual_tokens": 2},
        {"requested_tokens": 0},
        {"tokens": [{"text": "ক্ষ", "score": 1.0}, {"text": "ক্ষ", "score": 2.0}],
         "actual_tokens": 2},
        {"merges": [["a", "b"]]},
        {"extra_field": 1},
        {"tokens": [{"text": "", "score": 1.0}]},
    ],
)
def test_mined_vocabulary_rejects_bad_data(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MinedVocabulary.model_validate(_vocab(**overrides))
