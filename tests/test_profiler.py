"""Offline unit tests for the Phase 1 cross-model Bengali profiler."""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from huggingface_hub.errors import (
    DisabledRepoError,
    GatedRepoError,
    HfHubHTTPError,
    LocalTokenNotFoundError,
    RepositoryNotFoundError,
)
from pydantic import ValidationError
from typer.testing import CliRunner

import tokgraft.cli as cli_module
from tokgraft.cli import app
from tokgraft.profiler.engine import (
    GATED_AUTH_REASON,
    MODEL_NOT_FOUND_REASON,
    REPORTED_PACKAGES,
    ModelLoadError,
    TokenizerLike,
    count_intact_conjuncts,
    default_revision_resolver,
    detect_tokenizer_family,
    find_bengali_conjunct_spans,
    is_byte_fallback_token,
    load_benchmark_slices,
    profile_model,
    profile_slice,
    run_audit,
    validate_bengali_text,
)
from tokgraft.schemas import (
    AuditSummary,
    ModelAuditReport,
    RunEnvironment,
    SliceMetrics,
    TokenizerFamily,
)

runner = CliRunner()


def hub_error(cls: type[HfHubHTTPError], status: int, message: str) -> HfHubHTTPError:
    """Build a real huggingface_hub error without any network access."""
    response: Any = SimpleNamespace(status_code=status, headers={}, request=None)
    return cls(message, response=response)


def wrap_in_oserror(message: str, original: BaseException) -> OSError:
    """Wrap an error in OSError the way transformers does (`raise OSError(...) from e`)."""
    wrapper = OSError(message)
    wrapper.__cause__ = original
    return wrapper


class FakeBackendTokenizer:
    """Lightweight stub mimicking Hugging Face fast backend_tokenizer.to_str()."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._json = json.dumps(payload)

    def to_str(self) -> str:
        return self._json


class FakeTokenizer:
    """Deterministic offline fake tokenizer supporting custom tokens, offsets, and families."""

    def __init__(
        self,
        *,
        tokens: list[str],
        offsets: list[tuple[int, int]],
        decoded_by_id: dict[int, str] | None = None,
        unk_token_id: int | None = None,
        vocab_size: int = 32000,
        backend_payload: dict[str, Any] | None = None,
        vocab_file: str | None = None,
        tokenizer_family: TokenizerFamily | None = None,
    ) -> None:
        self._tokens = tokens
        self._offsets = offsets
        self._decoded_by_id = decoded_by_id or {i: tok for i, tok in enumerate(tokens)}
        self.unk_token_id = unk_token_id
        self._vocab_size = vocab_size
        self.vocab_file = vocab_file
        if tokenizer_family is not None:
            self.tokenizer_family = tokenizer_family
        if backend_payload is not None:
            self.backend_tokenizer = FakeBackendTokenizer(backend_payload)
        self.decode_calls: list[int] = []

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> Mapping[str, Any]:
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return {
            "input_ids": list(range(len(self._tokens))),
            "offset_mapping": list(self._offsets),
        }

    def __len__(self) -> int:
        return self._vocab_size

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._tokens[i] for i in ids]

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        assert len(token_ids) == 1
        tid = token_ids[0]
        self.decode_calls.append(tid)
        return self._decoded_by_id[tid]


# ---------------------------------------------------------------------------
# 1. Schema Validation Tests
# ---------------------------------------------------------------------------


def test_slice_metrics_schema_validation() -> None:
    valid = SliceMetrics(
        slice_name="formal",
        total_words=10,
        total_tokens=25,
        total_utf8_bytes=200,
        fallback_tokens=5,
        fertility=2.5,
        bytes_per_token=8.0,
        byte_fallback_rate=20.0,
        conjunct_count=4,
        intact_conjuncts=3,
        conjunct_integrity_rate=75.0,
        bengali_bytes=180,
        bengali_tokens=20,
        bengali_chars=60,
        bengali_fallback_chars=6,
        bengali_bytes_per_token=9.0,
        bengali_byte_fallback_rate=10.0,
    )
    assert valid.fertility == 2.5

    # Reject extra unknown fields
    with pytest.raises(ValidationError):
        SliceMetrics.model_validate({**valid.model_dump(), "extra_key": 1})

    # Reject fallback_tokens > total_tokens
    with pytest.raises(ValidationError):
        SliceMetrics(**{**valid.model_dump(), "fallback_tokens": 30})

    # Reject intact_conjuncts > conjunct_count
    with pytest.raises(ValidationError):
        SliceMetrics(**{**valid.model_dump(), "intact_conjuncts": 5})

    # Reject Bengali counts that exceed their totals
    with pytest.raises(ValidationError):
        SliceMetrics(**{**valid.model_dump(), "bengali_fallback_chars": 61})
    with pytest.raises(ValidationError):
        SliceMetrics(**{**valid.model_dump(), "bengali_tokens": 26})
    with pytest.raises(ValidationError):
        SliceMetrics(**{**valid.model_dump(), "bengali_bytes": 201})

    # Require 100.0 CIR when conjunct_count == 0
    with pytest.raises(ValidationError):
        SliceMetrics(
            **{
                **valid.model_dump(),
                "conjunct_count": 0,
                "intact_conjuncts": 0,
                "conjunct_integrity_rate": 0.0,
            }
        )


def test_model_audit_report_and_summary_schemas() -> None:
    slice_m = SliceMetrics(
        slice_name="colloquial",
        total_words=5,
        total_tokens=8,
        total_utf8_bytes=90,
        fallback_tokens=0,
        fertility=1.6,
        bytes_per_token=11.25,
        byte_fallback_rate=0.0,
        conjunct_count=0,
        intact_conjuncts=0,
        conjunct_integrity_rate=100.0,
        bengali_bytes=84,
        bengali_tokens=8,
        bengali_chars=28,
        bengali_fallback_chars=0,
        bengali_bytes_per_token=10.5,
        bengali_byte_fallback_rate=0.0,
    )
    report = ModelAuditReport(
        model_id="csebuetnlp/banglabert",
        tokenizer_family="wordpiece",
        vocab_size=32000,
        slices=[slice_m],
        overall_fertility=1.6,
        overall_bpt=11.25,
        overall_byte_fallback_rate=0.0,
        overall_cir=100.0,
        overall_bengali_bpt=10.5,
        overall_bengali_byte_fallback_rate=0.0,
        revision="0123abc",
    )
    summary = AuditSummary(
        environment=RunEnvironment(
            generated_at="2027-01-02T00:00:00+00:00",
            python="3.12.0",
            packages={"transformers": "5.27.1"},
        ),
        benchmark_files={"colloquial.txt": "0" * 64},
        reports=[report],
        skipped_models={"google/gemma-2-2b": GATED_AUTH_REASON},
    )
    round_trip = AuditSummary.model_validate_json(summary.model_dump_json())
    assert round_trip.reports[0].model_id == "csebuetnlp/banglabert"
    assert "google/gemma-2-2b" in round_trip.skipped_models
    assert round_trip.reports[0].revision == "0123abc"
    assert round_trip.environment.packages["transformers"] == "5.27.1"


# ---------------------------------------------------------------------------
# 2. Bengali Conjunct Span & CIR Edge-Case Tests
# ---------------------------------------------------------------------------


def test_find_bengali_conjunct_spans_handles_3_consonants_nukta_and_joiners() -> None:
    # 3-consonant clusters must match full 5-char span (ন+্+ত+্+র), not truncated 3-char ন্ত
    swatantra = "স্বতন্ত্র"
    spans = [swatantra[s:e] for s, e in find_bengali_conjunct_spans(swatantra)]
    assert spans == ["স্ব", "ন্ত্র"]

    stroke = "স্ট্রোক"
    assert [stroke[s:e] for s, e in find_bengali_conjunct_spans(stroke)] == ["স্ট্র"]

    # NFC decomposed nukta consonant ড় (ড + ়) before Hasanta in খড়্গ
    khadga_nfc = unicodedata.normalize("NFC", "খড়্গ")
    assert [khadga_nfc[s:e] for s, e in find_bengali_conjunct_spans(khadga_nfc)] == ["ড়্গ"]

    # ZWJ র‍্য in র‍্যাব must match as a joined cluster
    rab = "র\u200d্যাব"
    assert [rab[s:e] for s, e in find_bengali_conjunct_spans(rab)] == ["র\u200d্য"]

    # ZWNJ (ক্‌ষ) explicitly breaks ligature formation and trailing Hasanta (বাক্) is not a cluster
    assert find_bengali_conjunct_spans("ক্\u200cষ বাক্") == []


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("ভর্ৎসনা", ["র্ৎ"]),
        # A longer cluster may also end in ৎ
        ("ক্র্ৎ", ["ক্র্ৎ"]),
        # No hasanta, so no conjunct
        ("সৎ", []),
        ("উৎস", []),
    ],
)
def test_find_bengali_conjunct_spans_allows_khanda_ta_only_as_last_letter(
    word: str, expected: list[str]
) -> None:
    assert [word[s:e] for s, e in find_bengali_conjunct_spans(word)] == expected


def test_cir_detects_split_3_consonant_cluster_and_partial_utf8_byte_overlap() -> None:
    # Case A: "ন্ত্র" (0..5) split into ["ন্ত" (0..3), "্র" (3..5)] must score 0 intact!
    spans_3c = find_bengali_conjunct_spans("ন্ত্র")
    assert spans_3c == [(0, 5)]
    assert (
        count_intact_conjuncts(
            conjunct_spans=spans_3c,
            offsets=[(0, 3), (3, 5)],
            input_ids=[10, 11],
            fallback_flags=[False, False],
            unk_token_id=None,
        )
        == 0
    )

    # Case B: Single clean token covering (0..5) scores 1 intact
    assert (
        count_intact_conjuncts(
            conjunct_spans=spans_3c,
            offsets=[(0, 5)],
            input_ids=[42],
            fallback_flags=[False],
            unk_token_id=None,
        )
        == 1
    )

    # Case C: Partial UTF-8 byte split trap on "ক্ষ" (0..3):
    # Middle broken token [byte3 of ক + ্ + byte1 of ষ] reports offset (0, 3),
    # while neighbor tokens report (0, 1) and (2, 3). Must score 0 intact!
    ksha_spans = find_bengali_conjunct_spans("ক্ষ")
    assert ksha_spans == [(0, 3)]
    assert (
        count_intact_conjuncts(
            conjunct_spans=ksha_spans,
            offsets=[(0, 1), (0, 3), (2, 3)],
            input_ids=[1, 2, 3],
            fallback_flags=[True, True, True],
            unk_token_id=None,
        )
        == 0
    )

    # Even if fallback_flags were False, multi-token overlap [(0, 1), (0, 3), (2, 3)] rejects it
    assert (
        count_intact_conjuncts(
            conjunct_spans=ksha_spans,
            offsets=[(0, 1), (0, 3), (2, 3)],
            input_ids=[1, 2, 3],
            fallback_flags=[False, False, False],
            unk_token_id=None,
        )
        == 0
    )

    # Case D: WordPiece [UNK] covering entire unknown word "ক্ষৌরকর্ম" (0..9) must NOT count intact
    rare_word = "ক্ষৌরকর্ম"
    rare_spans = find_bengali_conjunct_spans(rare_word)
    assert len(rare_spans) >= 1
    assert (
        count_intact_conjuncts(
            conjunct_spans=rare_spans,
            offsets=[(0, len(rare_word))],
            input_ids=[999],
            fallback_flags=[True],
            unk_token_id=999,
        )
        == 0
    )


# ---------------------------------------------------------------------------
# 3. Tokenizer Family & Byte-Fallback Detection Tests
# ---------------------------------------------------------------------------


def test_detect_tokenizer_family_distinguishes_gemma_bpe_from_qwen_byte_level_bpe() -> None:
    # Gemma fast tokenizer uses model.type == "BPE" WITH ByteFallback / <0xE0> vocab tokens
    gemma_like = FakeTokenizer(
        tokens=["<0xE0>"],
        offsets=[(0, 1)],
        backend_payload={
            "model": {"type": "BPE", "vocab": {"<0xE0>": 229, "ক": 1000}},
            "pre_tokenizer": {"type": "Metaspace"},
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}]},
        },
        vocab_file="/tmp/tokenizer.model",
    )
    assert detect_tokenizer_family(gemma_like) == "sentencepiece"

    # Qwen / Llama-3 fast tokenizer uses model.type == "BPE" WITH ByteLevel
    qwen_like = FakeTokenizer(
        tokens=["à¦•"],
        offsets=[(0, 1)],
        backend_payload={
            "model": {"type": "BPE", "vocab": {"à¦•": 500}},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel"}]},
            "decoder": {"type": "ByteLevel"},
        },
    )
    assert detect_tokenizer_family(qwen_like) == "byte_level_bpe"

    # BanglaBERT uses model.type == "WordPiece"
    banglabert_like = FakeTokenizer(
        tokens=["ক"],
        offsets=[(0, 1)],
        backend_payload={"model": {"type": "WordPiece", "vocab": {"[UNK]": 1, "ক": 50}}},
    )
    assert detect_tokenizer_family(banglabert_like) == "wordpiece"


def test_byte_fallback_detection_and_decode_memoization() -> None:
    # 1. SentencePiece hex byte tokens (<0xE0>, <0xa6>)
    spm_tok = FakeTokenizer(
        tokens=["<0xE0>", "<0xa6>", "বাংলা"],
        offsets=[(0, 1), (0, 1), (1, 6)],
        tokenizer_family="sentencepiece",
    )
    assert (
        is_byte_fallback_token(
            token_id=0,
            token_str="<0xE0>",
            family="sentencepiece",
            tokenizer=spm_tok,
            unk_token_id=None,
        )
        is True
    )
    assert (
        is_byte_fallback_token(
            token_id=2,
            token_str="বাংলা",
            family="sentencepiece",
            tokenizer=spm_tok,
            unk_token_id=None,
        )
        is False
    )

    # 2. Byte-Level BPE (\ufffd) + verify repeated token IDs are decoded only ONCE via cache
    text = "ক্ষ ক্ষ"

    # Override __call__ to repeat token ID 0 twice and token ID 2 once
    class RepeatingBPETokenizer(FakeTokenizer):
        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = True,
        ) -> Mapping[str, Any]:
            return {
                "input_ids": [0, 0, 2],
                "offset_mapping": [(0, 1), (1, 3), (4, 7)],
            }

    rep_tok = RepeatingBPETokenizer(
        tokens=["b0", "b1", "clean"],
        offsets=[(0, 1), (1, 3), (4, 7)],
        decoded_by_id={0: "\ufffd", 1: "\ufffd", 2: "ক্ষ"},
        tokenizer_family="byte_level_bpe",
    )
    metrics = profile_slice(
        slice_name="sample",
        text=text,
        tokenizer=rep_tok,
        family="byte_level_bpe",
    )
    assert metrics.fallback_tokens == 2
    assert metrics.byte_fallback_rate == pytest.approx((2 / 3) * 100.0)
    # Token ID 0 appeared twice, so memoization should decode ID 0 once and ID 2 once (2 total)
    assert sorted(rep_tok.decode_calls) == [0, 2]

    # 3. WordPiece ([UNK] via unk_token_id)
    wp_tok = FakeTokenizer(
        tokens=["বাংলা", "[UNK]"],
        offsets=[(0, 5), (6, 9)],
        unk_token_id=1,
        tokenizer_family="wordpiece",
    )
    wp_metrics = profile_slice(
        slice_name="wp_sample",
        text="বাংলা ক্ষ",
        tokenizer=wp_tok,
        family="wordpiece",
    )
    assert wp_metrics.fallback_tokens == 1
    assert wp_metrics.byte_fallback_rate == pytest.approx(50.0)
    assert wp_metrics.intact_conjuncts == 0


# ---------------------------------------------------------------------------
# 4. Pooled Aggregation, Input Validation & Gated Error Handling Tests
# ---------------------------------------------------------------------------


def test_profile_model_pools_overall_metrics_across_slices() -> None:
    # literary slice has 2 intact conjuncts ("ক্ষ জ্ঞ"), colloquial slice has 1 broken ("ক্ষ")
    class SliceAwareTokenizer(FakeTokenizer):
        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = True,
        ) -> Mapping[str, Any]:
            if "জ্ঞ" in text:
                return {"input_ids": [0, 1], "offset_mapping": [(0, 3), (4, 7)]}
            return {"input_ids": [2, 3], "offset_mapping": [(0, 1), (1, 3)]}

    tok = SliceAwareTokenizer(
        tokens=["ক্ষ", "জ্ঞ", "ক", "্ষ"],
        offsets=[],
        decoded_by_id={0: "ক্ষ", 1: "জ্ঞ", 2: "ক", 3: "্ষ"},
        tokenizer_family="byte_level_bpe",
    )
    report = profile_model(
        model_id="test/pooled-model",
        tokenizer=tok,
        slices=[("literary", "ক্ষ জ্ঞ"), ("colloquial", "ক্ষ")],
    )
    # Pooled CIR must be 2 / 3 = 66.67% (NOT unweighted average (100% + 0%) / 2 = 50.0%)
    assert report.overall_cir == pytest.approx((2 / 3) * 100.0)


def test_input_validation_and_canonical_slice_order(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_bengali_text("   \n\t  ", source_name="empty.txt")

    with pytest.raises(ValueError, match="no Bengali script"):
        validate_bengali_text("Hello world! 12345 only Latin.", source_name="english.txt")

    with pytest.raises(ValueError, match="does not exist"):
        load_benchmark_slices(tmp_path / "missing_dir")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No .txt benchmark"):
        load_benchmark_slices(empty_dir)

    # Create slices out of alphabetical order and verify canonical slice ordering
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for name in ("colloquial", "extra", "literary", "formal"):
        (slices_dir / f"{name}.txt").write_text(f"বাংলা বাক্য ({name})।", encoding="utf-8")

    loaded = load_benchmark_slices(slices_dir)
    assert [name for name, _ in loaded] == ["formal", "literary", "colloquial", "extra"]


def test_gated_model_auth_errors_caught_into_skipped_models(tmp_path: Path) -> None:
    (tmp_path / "formal.txt").write_text("বাংলাদেশের অর্থনীতি ও শিক্ষা।", encoding="utf-8")

    good_tok = FakeTokenizer(
        tokens=["বাংলাদেশের", "অর্থনীতি", "ও", "শিক্ষা।"],
        offsets=[(0, 10), (11, 19), (20, 21), (22, 29)],
        tokenizer_family="wordpiece",
    )

    def fake_loader(model_id: str) -> TokenizerLike:
        if "llama" in model_id.lower() or "gemma" in model_id.lower():
            raise wrap_in_oserror(
                "You are trying to access a gated repo.\nMake sure to have access to it.",
                hub_error(GatedRepoError, 401, "Cannot access gated repo"),
            )
        return good_tok

    summary = run_audit(
        models=[
            "meta-llama/Meta-Llama-3-8B",
            "csebuetnlp/banglabert",
            "google/gemma-2-2b",
        ],
        benchmarks_dir=tmp_path,
        tokenizer_loader=fake_loader,
    )
    assert [r.model_id for r in summary.reports] == ["csebuetnlp/banglabert"]
    assert set(summary.skipped_models.keys()) == {
        "meta-llama/Meta-Llama-3-8B",
        "google/gemma-2-2b",
    }
    for reason in summary.skipped_models.values():
        assert "HF_TOKEN" in reason


def _audit_with_load_error(tmp_path: Path, error: Exception) -> AuditSummary:
    (tmp_path / "formal.txt").write_text("বাংলা শিক্ষা।", encoding="utf-8")

    def failing_loader(model_id: str) -> TokenizerLike:
        raise error

    return run_audit(
        models=["some/model"], benchmarks_dir=tmp_path, tokenizer_loader=failing_loader
    )


@pytest.mark.parametrize(
    ("original", "expected_reason"),
    [
        (hub_error(GatedRepoError, 401, "gated"), GATED_AUTH_REASON),
        (LocalTokenNotFoundError("no token"), GATED_AUTH_REASON),
        (hub_error(RepositoryNotFoundError, 401, "no repo"), MODEL_NOT_FOUND_REASON),
        (hub_error(RepositoryNotFoundError, 404, "no repo"), MODEL_NOT_FOUND_REASON),
        (hub_error(HfHubHTTPError, 401, "expired token"), GATED_AUTH_REASON),
        (hub_error(HfHubHTTPError, 403, "forbidden"), GATED_AUTH_REASON),
    ],
)
def test_load_errors_are_skipped_by_type_with_original_message(
    tmp_path: Path, original: Exception, expected_reason: str
) -> None:
    error = wrap_in_oserror("\nFirst line from transformers\nSecond line", original)
    summary = _audit_with_load_error(tmp_path, error)
    assert summary.reports == []
    assert summary.skipped_models == {
        "some/model": f"{expected_reason} (First line from transformers)"
    }


def test_skip_reason_keeps_detail_after_introductory_line(tmp_path: Path) -> None:
    error = wrap_in_oserror(
        "Connection error when loading some/model:\n401 Unauthorized",
        hub_error(HfHubHTTPError, 401, "401 Unauthorized"),
    )
    reason = _audit_with_load_error(tmp_path, error).skipped_models["some/model"]
    assert reason.endswith("(Connection error when loading some/model: 401 Unauthorized)")


def test_gated_error_wins_over_not_found_anywhere_in_chain(tmp_path: Path) -> None:
    not_found = hub_error(RepositoryNotFoundError, 404, "no repo")
    not_found.__context__ = hub_error(GatedRepoError, 403, "gated")
    summary = _audit_with_load_error(tmp_path, wrap_in_oserror("outer", not_found))
    assert summary.skipped_models["some/model"].startswith(GATED_AUTH_REASON)


@pytest.mark.parametrize(
    "error",
    [
        # Text that looks like a login problem must not be mistaken for one.
        PermissionError("Permission denied: 'C:/cache/4031f'"),
        OSError("401 gated repo, set hf_token"),
        wrap_in_oserror("outer", hub_error(HfHubHTTPError, 500, "server error")),
        wrap_in_oserror("outer", hub_error(DisabledRepoError, 403, "disabled")),
        ValueError("bad tokenizer file"),
    ],
)
def test_other_load_errors_stop_the_audit(tmp_path: Path, error: Exception) -> None:
    with pytest.raises(ModelLoadError) as caught:
        _audit_with_load_error(tmp_path, error)
    assert "some/model" in str(caught.value)
    assert str(error) in str(caught.value)
    assert caught.value.__cause__ is error


def test_error_chain_with_a_cycle_terminates(tmp_path: Path) -> None:
    first, second = OSError("first"), OSError("second")
    first.__cause__, second.__cause__ = second, first
    with pytest.raises(ModelLoadError, match="first"):
        _audit_with_load_error(tmp_path, first)


def test_cli_prints_one_line_and_exits_1_on_load_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run_audit(*, models: list[str], benchmarks_dir: Path) -> AuditSummary:
        original = PermissionError("Permission denied: '[/bold]/a/rather/long/cache/path/4031f'")
        raise ModelLoadError(models[0], original) from original

    monkeypatch.setattr(cli_module, "run_audit", fake_run_audit)
    out_json = tmp_path / "audit.json"
    result = runner.invoke(
        app, ["profile", "-m", "some/model", "-o", str(out_json)], env={"COLUMNS": "60"}
    )
    assert result.exit_code == 1
    assert result.stdout.splitlines() == [
        "Error: Could not load 'some/model': PermissionError: "
        "Permission denied: '[/bold]/a/rather/long/cache/path/4031f'"
    ]
    assert not out_json.exists()


def test_banglabert_note_is_in_report_json_and_cli_but_not_for_qwen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = "BanglaBERT measured without its own text cleanup step"
    (tmp_path / "formal.txt").write_text("বাংলা", encoding="utf-8")
    fake_tok = FakeTokenizer(tokens=["বাংলা"], offsets=[(0, 5)], tokenizer_family="wordpiece")

    def fake_run_audit(*, models: list[str], benchmarks_dir: Path) -> AuditSummary:
        return run_audit(
            models=models, benchmarks_dir=benchmarks_dir, tokenizer_loader=lambda _: fake_tok
        )

    monkeypatch.setattr(cli_module, "run_audit", fake_run_audit)

    def profile(model_id: str) -> tuple[str, AuditSummary]:
        out_json = tmp_path / "audit.json"
        result = runner.invoke(
            app, ["profile", "-m", model_id, "-b", str(tmp_path), "-o", str(out_json)]
        )
        assert result.exit_code == 0, result.stdout
        return result.stdout, AuditSummary.model_validate_json(
            out_json.read_text(encoding="utf-8")
        )

    stdout, saved = profile("csebuetnlp/banglabert")
    assert f"Note: {note}" in stdout
    assert saved.reports[0].notes == [note]

    stdout, saved = profile("Qwen/Qwen2.5-1.5B")
    assert "Note:" not in stdout
    assert saved.reports[0].notes == []


def test_cli_profile_end_to_end_offline_and_no_torch_imported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slices_dir = tmp_path / "benchmarks"
    slices_dir.mkdir()
    (slices_dir / "formal.txt").write_text("স্বতন্ত্র শিক্ষা ব্যবস্থা।", encoding="utf-8")

    fake_tok = FakeTokenizer(
        tokens=["স্বতন্ত্র", "শিক্ষা", "ব্যবস্থা।"],
        offsets=[(0, 9), (10, 16), (17, 26)],
        tokenizer_family="wordpiece",
    )

    def fake_run_audit(*, models: list[str], benchmarks_dir: Path) -> AuditSummary:
        return run_audit(
            models=models,
            benchmarks_dir=benchmarks_dir,
            tokenizer_loader=lambda m: (
                (_ for _ in ()).throw(
                    wrap_in_oserror(
                        "You are trying to access a gated repo.",
                        hub_error(GatedRepoError, 403, "Cannot access gated repo"),
                    )
                )
                if "gemma" in m
                else fake_tok
            ),
        )

    monkeypatch.setattr(cli_module, "run_audit", fake_run_audit)
    out_json = tmp_path / "out" / "audit.json"

    result = runner.invoke(
        app,
        [
            "profile",
            "-m",
            "csebuetnlp/banglabert",
            "-m",
            "google/gemma-2-2b",
            "-b",
            str(slices_dir),
            "-o",
            str(out_json),
        ],
        env={"COLUMNS": "140"},
    )
    assert result.exit_code == 0, result.stdout
    assert "csebuetnlp/banglabert" in result.stdout
    assert "google/gemma-2-2b" in result.stdout
    assert out_json.is_file()

    parsed = AuditSummary.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert len(parsed.reports) == 1
    assert parsed.reports[0].overall_cir == 100.0
    assert "google/gemma-2-2b" in parsed.skipped_models
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 6. Bengali-only scores and reproducibility fields
# ---------------------------------------------------------------------------


def test_bengali_bpt_ignores_danda_while_total_bpt_counts_it() -> None:
    # "ক্ষ।" = ক ্ ষ + danda. The danda (U+0964) is outside U+0980..U+09FF.
    tok = FakeTokenizer(
        tokens=["ক", "্ষ", "।"],
        offsets=[(0, 1), (1, 3), (3, 4)],
        tokenizer_family="byte_level_bpe",
    )
    metrics = profile_slice(
        slice_name="danda", text="ক্ষ।", tokenizer=tok, family="byte_level_bpe"
    )
    assert metrics.total_utf8_bytes == 12
    assert metrics.bytes_per_token == pytest.approx(12 / 3)
    assert metrics.bengali_bytes == 9
    assert metrics.bengali_tokens == 2
    assert metrics.bengali_chars == 3
    assert metrics.bengali_bytes_per_token == pytest.approx(9 / 2)
    assert metrics.bengali_fallback_chars == 0
    assert metrics.bengali_byte_fallback_rate == 0.0


def test_bengali_fallback_counts_each_character_once() -> None:
    # ক split into 3 byte tokens, খ kept whole.
    tok = FakeTokenizer(
        tokens=["b1", "b2", "b3", "খ"],
        offsets=[(0, 1), (0, 1), (0, 1), (1, 2)],
        decoded_by_id={0: "\ufffd", 1: "\ufffd", 2: "\ufffd", 3: "খ"},
        tokenizer_family="byte_level_bpe",
    )
    metrics = profile_slice(slice_name="split", text="কখ", tokenizer=tok, family="byte_level_bpe")
    # Token-based rate counts 3 of 4 tokens; character-based rate counts 1 of 2 letters.
    assert metrics.byte_fallback_rate == pytest.approx(75.0)
    assert metrics.bengali_fallback_chars == 1
    assert metrics.bengali_byte_fallback_rate == pytest.approx(50.0)
    assert metrics.bengali_tokens == 4


def test_latin_words_and_ascii_digits_do_not_change_bengali_counts() -> None:
    text = "AI 2027 ক৩"  # ASCII digits are not Bengali; Bengali digit ৩ (U+09E9) is.
    tok = FakeTokenizer(
        tokens=["AI", "2027", "ক", "৩"],
        offsets=[(0, 2), (3, 7), (8, 9), (9, 10)],
        tokenizer_family="byte_level_bpe",
    )
    metrics = profile_slice(slice_name="mixed", text=text, tokenizer=tok, family="byte_level_bpe")
    assert metrics.bengali_chars == 2
    assert metrics.bengali_bytes == 6
    assert metrics.bengali_tokens == 2
    assert metrics.bengali_bytes_per_token == pytest.approx(3.0)


def test_bengali_scores_with_a_real_byte_level_tokenizer() -> None:
    """A real `tokenizers` byte-level BPE with no merges splits every Bengali letter into bytes."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    real_tok: Any = PreTrainedTokenizerFast(tokenizer_object=backend)  # type: ignore[no-untyped-call]

    family = detect_tokenizer_family(real_tok)
    assert family == "byte_level_bpe"
    metrics = profile_slice(slice_name="real", text="কA ক", tokenizer=real_tok, family=family)
    # 2 Bengali letters x 3 bytes, each byte its own fallback token; "A" and " " are not Bengali.
    assert metrics.total_tokens == 8
    assert metrics.bengali_tokens == 6
    assert metrics.bengali_bytes == 6
    assert metrics.bengali_bytes_per_token == pytest.approx(1.0)
    assert metrics.fallback_tokens == 6
    assert metrics.bengali_fallback_chars == 2
    assert metrics.bengali_byte_fallback_rate == pytest.approx(100.0)


def test_overall_bengali_scores_are_pooled_from_counts() -> None:
    class PerSliceTokenizer(FakeTokenizer):
        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = True,
        ) -> Mapping[str, Any]:
            if text == "ক":  # 1 letter, fully byte-split
                return {"input_ids": [0, 0, 0], "offset_mapping": [(0, 1)] * 3}
            # 3 letters, one token each, no fallback
            return {"input_ids": [1, 2, 3], "offset_mapping": [(0, 1), (1, 2), (2, 3)]}

    tok = PerSliceTokenizer(
        tokens=["b", "খ", "গ", "ঘ"],
        offsets=[],
        decoded_by_id={0: "\ufffd", 1: "খ", 2: "গ", 3: "ঘ"},
        tokenizer_family="byte_level_bpe",
    )
    report = profile_model(
        model_id="test/pooled", tokenizer=tok, slices=[("a", "ক"), ("b", "খগঘ")]
    )
    # Pooled: 1 fallback char / 4 chars = 25% (the average of 100% and 0% would be 50%).
    assert report.overall_bengali_byte_fallback_rate == pytest.approx(25.0)
    # Pooled: 12 bytes / 6 tokens = 2.0 (the average of 1.0 and 3.0 would also be 2.0,
    # so check the counts directly too).
    assert report.overall_bengali_bpt == pytest.approx(12 / 6)
    assert sum(s.bengali_tokens for s in report.slices) == 6


def test_report_records_environment_file_hashes_and_revision(tmp_path: Path) -> None:
    raw = "বাংলা ভাষা।\n".encode()
    (tmp_path / "formal.txt").write_bytes(raw)
    tok = FakeTokenizer(
        tokens=["বাংলা", "ভাষা", "।"],
        offsets=[(0, 5), (6, 10), (10, 11)],
        tokenizer_family="wordpiece",
    )
    summary = run_audit(
        models=["org/model"],
        benchmarks_dir=tmp_path,
        tokenizer_loader=lambda _: tok,
        revision_resolver=lambda model_id: f"rev-of-{model_id}",
    )
    assert summary.benchmark_files == {"formal.txt": hashlib.sha256(raw).hexdigest()}
    assert summary.reports[0].revision == "rev-of-org/model"
    assert set(summary.environment.packages) == set(REPORTED_PACKAGES)
    assert summary.environment.packages["tokenizers"] != "not installed"
    assert summary.environment.python.count(".") == 2


def test_default_revision_resolver_reads_snapshot_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tokgraft.profiler.engine as engine

    cached = tmp_path / "models--org--m" / "snapshots" / "deadbeef" / "tokenizer_config.json"
    monkeypatch.setattr(engine, "try_to_load_from_cache", lambda *_a, **_k: str(cached))
    assert default_revision_resolver("org/m") == "deadbeef"

    # Local folder: no Hub revision, and the cache is not consulted.
    assert default_revision_resolver(str(tmp_path)) is None

    # Nothing cached
    monkeypatch.setattr(engine, "try_to_load_from_cache", lambda *_a, **_k: None)
    assert default_revision_resolver("org/m") is None


def test_gitignore_keeps_the_baseline_audit(project_root: Path) -> None:
    lines = [ln.strip() for ln in (project_root / ".gitignore").read_text().splitlines()]
    assert "*_audit.json" in lines
    assert "!phase1_audit.json" in lines
    assert lines.index("!phase1_audit.json") > lines.index("*_audit.json")
