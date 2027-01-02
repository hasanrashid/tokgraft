"""Offline tests for the vocabulary mergers, the safety checks and the mine/merge CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import sentencepiece as spm
from pydantic import ValidationError
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import AutoTokenizer
from typer.testing import CliRunner

from tokgraft.cli import app
from tokgraft.miner.engine import mine_bengali_vocab
from tokgraft.schemas import MergeReport, MinedToken, MinedVocabulary, SafetyCheckResult
from tokgraft.surgery import merge_vocabulary
from tokgraft.surgery.byte_level import FAST_TOKENIZER_CLASS, assigned_bengali_chars
from tokgraft.surgery.validator import find_unreachable

runner = CliRunner()


def _loader(path: str) -> Any:
    return AutoTokenizer.from_pretrained(path)


def _mine(base: Path, corpus: Path, strategy: str, n: int = 40) -> MinedVocabulary:
    return mine_bengali_vocab(
        base_model_id=str(base), corpus=corpus, num_tokens=n,
        strategy="continued_bpe" if strategy == "continued_bpe" else "direct_add",
        tokenizer_loader=_loader,
    )


def _merge(base: Path, vocab: MinedVocabulary, out: Path, bench: Path | None) -> MergeReport:
    return merge_vocabulary(
        base_model_id=str(base), vocab=vocab, output_dir=out, benchmarks_dir=bench,
        tokenizer_loader=_loader,
    )


# ---------------------------------------------------------------------------
# Byte-Level BPE (Qwen, Llama-3)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["direct_add", "continued_bpe"])
def byte_level_merge(
    request: pytest.FixtureRequest,
    byte_level_dir: Path,
    corpus_file: Path,
    benchmarks_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MinedVocabulary, MergeReport, Path]:
    vocab = _mine(byte_level_dir, corpus_file, str(request.param))
    out = tmp_path_factory.mktemp(f"merged_{request.param}")
    return vocab, _merge(byte_level_dir, vocab, out, benchmarks_dir), out


def test_byte_level_safety_passes(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    _, report, _ = byte_level_merge
    safety = report.safety
    assert safety.details == []
    assert safety.special_tokens_preserved
    assert safety.chat_template_preserved
    assert safety.round_trip_passed
    assert safety.unreachable_tokens == []
    assert safety.passed


def test_byte_level_keeps_ids_and_template(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path], byte_level_dir: Path,
) -> None:
    _, report, out = byte_level_merge
    base = _loader(str(byte_level_dir))
    merged = _loader(str(out))
    # Regression: growing the model vocab used to renumber the special tokens.
    for token in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
        assert merged.convert_tokens_to_ids(token) == base.convert_tokens_to_ids(token)
    base_vocab = base.get_vocab()
    merged_vocab = merged.get_vocab()
    assert all(merged_vocab[t] == i for t, i in base_vocab.items())
    assert merged.chat_template == base.chat_template
    assert report.new_vocab_size > report.base_vocab_size
    new_ids = [i for t, i in merged_vocab.items() if t not in base_vocab]
    assert min(new_ids) >= len(base)


def test_byte_level_reload_keeps_normalizer(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    _, _, out = byte_level_merge
    config = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert config["tokenizer_class"] == FAST_TOKENIZER_CLASS
    merged = _loader(str(out))
    normalizer = merged.backend_tokenizer.normalizer
    assert normalizer.normalize_str("ক\u200c্ষ") == "ক্ষ"
    assert normalizer.normalize_str("\u09df") == "য\u09bc"
    # The ZWNJ-typed and clean spellings now give the same tokens.
    assert merged.encode("ক\u200c্ষমা", add_special_tokens=False) == merged.encode(
        "ক্ষমা", add_special_tokens=False
    )


def test_byte_level_before_after(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    vocab, report, _ = byte_level_merge
    assert report.before_audit is not None and report.after_audit is not None
    assert report.after_audit.overall_fertility < report.before_audit.overall_fertility
    if vocab.strategy == "direct_add":
        # Every Bengali character is its own token: no byte fallback for Bengali.
        assert report.after_audit.overall_bengali_byte_fallback_rate == 0.0
        assert report.safety.bengali_byte_fallback_rate == 0.0


def test_direct_add_keeps_conjuncts_whole(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    vocab, report, _ = byte_level_merge
    if vocab.strategy != "direct_add":
        pytest.skip("continued_bpe merges cannot cross the hasanta cut")
    assert report.before_audit is not None and report.after_audit is not None
    assert report.after_audit.overall_cir > report.before_audit.overall_cir


def test_direct_add_space_joins_the_word(
    byte_level_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    """` করে` is one token, so the space before a word is not a token of its own."""
    vocab, _, out = byte_level_merge
    if vocab.strategy != "direct_add":
        pytest.skip("space-prefixed pieces are mined for direct_add")
    merged = _loader(str(out))
    spaced = [t.text for t in vocab.tokens if t.text.startswith(" ")]
    assert spaced
    for text in spaced:
        assert merged.encode(text, add_special_tokens=False) == [
            merged.convert_tokens_to_ids(text)
        ]
    # In running text the mined space-prefixed piece is used, not a lone space.
    sentence = "আমি" + spaced[0]
    tokens = [merged.decode([i]) for i in merged.encode(sentence, add_special_tokens=False)]
    assert spaced[0] in tokens and " " not in tokens


# ---------------------------------------------------------------------------
# SentencePiece (Gemma)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["direct_add", "continued_bpe"])
def sp_merge(
    request: pytest.FixtureRequest,
    sentencepiece_dir: Path,
    corpus_file: Path,
    benchmarks_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MinedVocabulary, MergeReport, Path]:
    vocab = _mine(sentencepiece_dir, corpus_file, str(request.param), n=30)
    out = tmp_path_factory.mktemp(f"sp_merged_{request.param}")
    return vocab, _merge(sentencepiece_dir, vocab, out, benchmarks_dir), out


def _proto(path: Path) -> Any:
    proto: Any = sp_pb2.ModelProto()  # type: ignore[attr-defined]
    proto.ParseFromString(path.read_bytes())
    return proto


def test_sentencepiece_safety_passes(sp_merge: tuple[MinedVocabulary, MergeReport, Path]) -> None:
    _, report, _ = sp_merge
    assert report.safety.details == []
    assert report.safety.passed


def test_sentencepiece_appends_pieces(
    sp_merge: tuple[MinedVocabulary, MergeReport, Path], sentencepiece_dir: Path,
) -> None:
    _, _, out = sp_merge
    before = _proto(sentencepiece_dir / "tokenizer.model")
    after = _proto(out / "tokenizer.model")
    assert len(after.pieces) > len(before.pieces)
    for i, piece in enumerate(before.pieces):
        assert after.pieces[i].piece == piece.piece
        assert after.pieces[i].type == piece.type
        assert after.pieces[i].score == piece.score
    lowest = min(p.score for p in before.pieces if p.type == 1)
    assert all(p.score < lowest for p in after.pieces[len(before.pieces):] if p.type == 1)
    # The new .model still loads, and agrees with the new tokenizer.json.
    processor = spm.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))
    merged = _loader(str(out))
    for text in ("শিক্ষা জাতির মেরুদণ্ড", "আমার সোনার বাংলা"):
        assert list(processor.encode(text)) == merged.encode(text, add_special_tokens=False)


def test_sentencepiece_stores_space_pieces_with_marker(
    sp_merge: tuple[MinedVocabulary, MergeReport, Path],
) -> None:
    """A mined ` করে` becomes the piece `▁করে`, reachable from text with a space."""
    vocab, report, out = sp_merge
    if vocab.strategy != "direct_add":
        pytest.skip("space-prefixed pieces are mined for direct_add")
    spaced = [t.text for t in vocab.tokens if t.text.startswith(" ")]
    assert spaced
    pieces = {p.piece for p in _proto(out / "tokenizer.model").pieces}
    merged = _loader(str(out))
    for text in spaced:
        assert "\u2581" + text[1:] in pieces
        assert " " + text[1:] not in pieces
    assert report.safety.unreachable_tokens == []
    ids = merged.encode("আমি" + spaced[0], add_special_tokens=False)
    assert ids[-1] == merged.convert_tokens_to_ids("\u2581" + spaced[0][1:])


def test_sentencepiece_keeps_control_and_byte_ids(
    sp_merge: tuple[MinedVocabulary, MergeReport, Path], sentencepiece_dir: Path,
) -> None:
    _, _, out = sp_merge
    base = _loader(str(sentencepiece_dir))
    merged = _loader(str(out))
    for token in ("<pad>", "</s>", "<s>", "<unk>", "<start_of_turn>", "<0xE0>"):
        assert merged.convert_tokens_to_ids(token) == base.convert_tokens_to_ids(token)


# ---------------------------------------------------------------------------
# Rejections and checks
# ---------------------------------------------------------------------------


def test_wordpiece_rejected_by_merge(wordpiece_dir: Path, tmp_path: Path) -> None:
    vocab = MinedVocabulary(
        base_model_id="x", tokenizer_family="byte_level_bpe", strategy="direct_add",
        requested_tokens=1, actual_tokens=1, tokens=[MinedToken(text="ক্ষ", score=1.0)],
        skipped_existing_count=0,
    )
    with pytest.raises(ValueError, match="WordPiece"):
        _merge(wordpiece_dir, vocab, tmp_path / "out", None)


def test_family_mismatch_rejected(sentencepiece_dir: Path, tmp_path: Path) -> None:
    vocab = MinedVocabulary(
        base_model_id="x", tokenizer_family="byte_level_bpe", strategy="direct_add",
        requested_tokens=1, actual_tokens=1, tokens=[MinedToken(text="ক্ষ", score=1.0)],
        skipped_existing_count=0,
    )
    with pytest.raises(ValueError, match="Mine again"):
        _merge(sentencepiece_dir, vocab, tmp_path / "out", None)


def test_output_dir_must_differ(byte_level_dir: Path) -> None:
    vocab = MinedVocabulary(
        base_model_id="x", tokenizer_family="byte_level_bpe", strategy="direct_add",
        requested_tokens=1, actual_tokens=0, tokens=[], skipped_existing_count=0,
    )
    with pytest.raises(ValueError, match="must differ"):
        _merge(byte_level_dir, vocab, byte_level_dir, None)


def test_unreachable_check_is_strict(byte_level_dir: Path) -> None:
    tok = _loader(str(byte_level_dir))
    # A real token is reachable; a made-up ID for the same text is not.
    text = "the"
    real_id = tok.encode(text, add_special_tokens=False)
    assert len(real_id) == 1
    assert find_unreachable(tok, {text: real_id[0]}, "byte_level_bpe") == []
    assert find_unreachable(tok, {text: real_id[0] + 1}, "byte_level_bpe") == [text]
    # "Its ID appears somewhere" is not enough: " the" -> [" ", "the"] would have passed.


def test_fallback_chars_are_normalized() -> None:
    chars = assigned_bengali_chars()
    assert "\u09df" not in chars and "\u09dc" not in chars  # split by NFC
    assert "ক" in chars and "ৎ" in chars


def test_safety_result_passed_must_match() -> None:
    with pytest.raises(ValidationError):
        SafetyCheckResult(
            special_tokens_preserved=True, chat_template_preserved=True,
            round_trip_passed=False, bengali_byte_fallback_rate=0.0, passed=True,
        )


def test_merge_report_sizes_must_add_up() -> None:
    safety = SafetyCheckResult(
        special_tokens_preserved=True, chat_template_preserved=True,
        round_trip_passed=True, bengali_byte_fallback_rate=0.0, passed=True,
    )
    with pytest.raises(ValidationError):
        MergeReport(
            base_model_id="x", output_dir="o", tokenizer_family="byte_level_bpe",
            strategy="direct_add", base_vocab_size=10, new_vocab_size=15,
            added_token_count=4, safety=safety,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_mine_and_merge(
    byte_level_dir: Path, corpus_file: Path, benchmarks_dir: Path, tmp_path: Path,
) -> None:
    mined = tmp_path / "mined_bn.json"
    result = runner.invoke(
        app,
        ["mine", "-m", str(byte_level_dir), "-c", str(corpus_file), "-n", "30", "-o", str(mined)],
    )
    assert result.exit_code == 0, result.stdout
    assert mined.is_file()

    out = tmp_path / "merged"
    result = runner.invoke(
        app,
        ["merge", "-m", str(byte_level_dir), "-i", str(mined), "-o", str(out),
         "-b", str(benchmarks_dir)],
    )
    assert result.exit_code == 0, result.stdout
    report = MergeReport.model_validate_json(
        (out / "merge_report.json").read_text(encoding="utf-8")
    )
    assert report.safety.passed
    assert "Before vs After" in result.stdout
    assert "PASS" in result.stdout


def test_cli_mine_rejects_bad_strategy(byte_level_dir: Path, corpus_file: Path) -> None:
    result = runner.invoke(
        app, ["mine", "-m", str(byte_level_dir), "-c", str(corpus_file), "-s", "magic"]
    )
    assert result.exit_code == 1
    assert "unknown strategy" in result.stdout


def test_cli_mine_rejects_missing_corpus(byte_level_dir: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["mine", "-m", str(byte_level_dir), "-c", str(tmp_path / "nope.txt")]
    )
    assert result.exit_code == 1
    assert "does not exist" in result.stdout


def test_cli_merge_rejects_missing_mined_file(byte_level_dir: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["merge", "-m", str(byte_level_dir), "-i", str(tmp_path / "nope.json"),
         "-o", str(tmp_path / "o")],
    )
    assert result.exit_code == 1
    assert "does not exist" in result.stdout
