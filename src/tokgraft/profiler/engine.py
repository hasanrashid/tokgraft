"""Core scoring engine for Phase 1 cross-model Bengali tokenization profiling."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from huggingface_hub import errors as hf_errors
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalTokenNotFoundError,
    RepositoryNotFoundError,
)
from transformers import AutoTokenizer

from tokgraft.schemas import (
    AuditSummary,
    ModelAuditReport,
    RunEnvironment,
    SliceMetrics,
    TokenizerFamily,
)

# Full Bengali Unicode block (U+0980..U+09FF)
BENGALI_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
BENGALI_BLOCK_START = 0x0980
BENGALI_BLOCK_END = 0x09FF

# Packages whose versions are saved with every report
REPORTED_PACKAGES: tuple[str, ...] = (
    "tokgraft",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "sentencepiece",
)

# Bengali consonants (ক..হ, precomposed ড়/ঢ়/য়, Assamese ৰ/ৱ) + optional NFC Nukta (়, U+09BC)
BENGALI_CONSONANT_PATTERN = r"[\u0995-\u09B9\u09DC-\u09DF\u09F0\u09F1]\u09BC?"

# Full 2+ consonant clusters joined by Hasanta (্, U+09CD) with optional ZWJ (U+200D, e.g. র‍্য).
# Excludes ZWNJ (U+200C), which intentionally breaks conjunct ligatures.
# Khanda-Ta (ৎ, U+09CE) is allowed only as the last letter, e.g. র্ৎ in ভর্ৎসনা.
BENGALI_JOIN_PATTERN = r"\u200D?\u09CD\u200D?"
BENGALI_CONJUNCT_RE = re.compile(
    rf"{BENGALI_CONSONANT_PATTERN}"
    rf"(?:(?:{BENGALI_JOIN_PATTERN}{BENGALI_CONSONANT_PATTERN})+(?:{BENGALI_JOIN_PATTERN}\u09CE)?"
    rf"|{BENGALI_JOIN_PATTERN}\u09CE)"
)

# SentencePiece raw hex byte token format, e.g. "<0xE0>"
SENTENCEPIECE_HEX_BYTE_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

# Canonical benchmark slice evaluation order
CANONICAL_SLICE_ORDER: tuple[str, ...] = ("formal", "literary", "colloquial")

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B",
    "csebuetnlp/banglabert",
)

GATED_AUTH_REASON = "Requires Hugging Face login / HF_TOKEN"
MODEL_NOT_FOUND_REASON = "Model not found, or private. Check the ID"

# Caveats saved with a model's scores and printed under the CLI table
MODEL_NOTES: dict[str, tuple[str, ...]] = {
    "csebuetnlp/banglabert": ("BanglaBERT measured without its own text cleanup step",),
}

# Hub errors that can carry a 401/403 status but that logging in would not fix.
# Looked up by name because older huggingface_hub releases lack some of them.
_NOT_LOGIN_ERRORS: tuple[type[BaseException], ...] = tuple(
    getattr(hf_errors, name)
    for name in ("DisabledRepoError", "EgressLimitError")
    if hasattr(hf_errors, name)
)


class ModelLoadError(RuntimeError):
    """A tokenizer failed to load for a reason that is not a login or model ID problem."""

    def __init__(self, model_id: str, original: BaseException) -> None:
        self.model_id = model_id
        super().__init__(
            f"Could not load '{model_id}': {type(original).__name__}: {_error_headline(original)}"
        )


class TokenizerLike(Protocol):
    """Minimal structural protocol required by the Phase 1 read-only profiler."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> Mapping[str, Any]: ...

    def __len__(self) -> int: ...

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]: ...

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str: ...


TokenizerLoader = Callable[[str], TokenizerLike]
RevisionResolver = Callable[[str], "str | None"]


def default_tokenizer_loader(model_id: str) -> TokenizerLike:
    """Load only lightweight Hugging Face fast tokenizer files (never model weights)."""
    tokenizer: Any = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    return tokenizer  # type: ignore[no-any-return]


def default_revision_resolver(model_id: str) -> str | None:
    """Return the Hugging Face commit the cached tokenizer files came from, without network.

    Downloaded files live in `.../snapshots/<commit>/`, so the commit is the folder name.
    Returns None for a local folder or when nothing is cached.
    """
    if Path(model_id).is_dir():
        return None
    for filename in ("tokenizer_config.json", "tokenizer.json"):
        cached = try_to_load_from_cache(model_id, filename)
        if isinstance(cached, str):
            snapshot = Path(cached).parent
            if snapshot.parent.name == "snapshots":
                return snapshot.name
    return None


def is_bengali_char(char: str) -> bool:
    """Return True if a single character is in the Bengali block (U+0980..U+09FF)."""
    return BENGALI_BLOCK_START <= ord(char) <= BENGALI_BLOCK_END


def collect_run_environment() -> RunEnvironment:
    """Record the time, Python version and key package versions for this run."""
    packages: dict[str, str] = {}
    for name in REPORTED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return RunEnvironment(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        python=platform.python_version(),
        packages=packages,
    )


def validate_bengali_text(text: str, *, source_name: str = "<input>") -> None:
    """Raise ValueError if text is empty/whitespace or lacks Bengali script characters."""
    if not text or not text.strip():
        msg = f"Benchmark slice '{source_name}' is empty."
        raise ValueError(msg)
    if BENGALI_CHAR_RE.search(text) is None:
        msg = (
            f"Benchmark slice '{source_name}' contains no Bengali script characters "
            "(U+0980..U+09FF)."
        )
        raise ValueError(msg)


def load_benchmark_slices(benchmarks_dir: Path) -> list[tuple[str, str]]:
    """Load and validate UTF-8 .txt benchmark slices in deterministic canonical order."""
    slices, _ = load_benchmark_files(benchmarks_dir)
    return slices


def load_benchmark_files(
    benchmarks_dir: Path,
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Load benchmark slices and the SHA-256 of each file's exact bytes.

    Both come from one read of each file, so the fingerprints match the text scored.
    """
    if not benchmarks_dir.exists() or not benchmarks_dir.is_dir():
        msg = f"Benchmarks directory does not exist: {benchmarks_dir}"
        raise ValueError(msg)

    txt_files = list(benchmarks_dir.glob("*.txt"))
    if not txt_files:
        msg = f"No .txt benchmark slice files found in: {benchmarks_dir}"
        raise ValueError(msg)

    priority = {name: idx for idx, name in enumerate(CANONICAL_SLICE_ORDER)}
    ordered_files = sorted(
        txt_files,
        key=lambda p: (priority.get(p.stem, len(CANONICAL_SLICE_ORDER)), p.stem),
    )

    slices: list[tuple[str, str]] = []
    hashes: dict[str, str] = {}
    for file_path in ordered_files:
        raw = file_path.read_bytes()
        content = raw.decode("utf-8")
        validate_bengali_text(content, source_name=file_path.name)
        slices.append((file_path.stem, content))
        hashes[file_path.name] = hashlib.sha256(raw).hexdigest()
    return slices, hashes


def detect_tokenizer_family(tokenizer: Any) -> TokenizerFamily:
    """Classify a tokenizer into byte_level_bpe, sentencepiece, wordpiece, or unknown."""
    explicit_family = getattr(tokenizer, "tokenizer_family", None)
    if explicit_family == "byte_level_bpe":
        return "byte_level_bpe"
    if explicit_family == "sentencepiece":
        return "sentencepiece"
    if explicit_family == "wordpiece":
        return "wordpiece"
    if explicit_family == "unknown":
        return "unknown"

    vocab_file = getattr(tokenizer, "vocab_file", None)
    has_spm_file = isinstance(vocab_file, str) and vocab_file.lower().endswith(".model")

    backend = getattr(tokenizer, "backend_tokenizer", None)
    to_str = getattr(backend, "to_str", None)
    if callable(to_str):
        raw_json = to_str()
        if isinstance(raw_json, str):
            cfg = json.loads(raw_json)
            model_cfg = cfg.get("model") or {}
            model_type = model_cfg.get("type")
            pre_tok_json = json.dumps(cfg.get("pre_tokenizer"))
            decoder_json = json.dumps(cfg.get("decoder"))
            vocab_obj = model_cfg.get("vocab")

            if model_type == "WordPiece":
                return "wordpiece"

            has_hex_byte_vocab = isinstance(vocab_obj, dict) and (
                "<0xE0>" in vocab_obj or "<0xe0>" in vocab_obj
            )
            if (
                model_type == "Unigram"
                or "ByteFallback" in decoder_json
                or "Metaspace" in pre_tok_json
                or "Metaspace" in decoder_json
                or has_hex_byte_vocab
                or has_spm_file
            ):
                return "sentencepiece"

            if model_type == "BPE" and (
                "ByteLevel" in pre_tok_json or "ByteLevel" in decoder_json
            ):
                return "byte_level_bpe"

    if has_spm_file or hasattr(tokenizer, "sp_model"):
        return "sentencepiece"

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab_map = get_vocab()
        if isinstance(vocab_map, dict) and ("<0xE0>" in vocab_map or "<0xe0>" in vocab_map):
            return "sentencepiece"

    cls_name = type(tokenizer).__name__.lower()
    if any(k in cls_name for k in ("bert", "electra", "wordpiece")):
        return "wordpiece"
    if any(k in cls_name for k in ("gemma", "sentencepiece", "t5", "xlmr")):
        return "sentencepiece"
    if any(k in cls_name for k in ("qwen", "gpt2", "roberta", "bytelevel")):
        return "byte_level_bpe"

    return "unknown"


def is_byte_fallback_token(
    *,
    token_id: int,
    token_str: str | None,
    family: TokenizerFamily,
    tokenizer: TokenizerLike,
    unk_token_id: int | None,
) -> bool:
    """Return True if a single token represents a byte-fallback or unknown-word fallback."""
    if family == "sentencepiece":
        return bool(token_str is not None and SENTENCEPIECE_HEX_BYTE_RE.match(token_str))

    if family == "byte_level_bpe":
        decoded = tokenizer.decode(
            [token_id],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return "\ufffd" in decoded

    if family == "wordpiece":
        return unk_token_id is not None and token_id == unk_token_id

    # Fallback check for "unknown" tokenizer families
    if unk_token_id is not None and token_id == unk_token_id:
        return True
    if token_str is not None and SENTENCEPIECE_HEX_BYTE_RE.match(token_str):
        return True
    decoded = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return "\ufffd" in decoded


def find_bengali_conjunct_spans(text: str) -> list[tuple[int, int]]:
    """Return character (start, end) spans for all 2+ consonant Bengali conjuncts."""
    return [match.span() for match in BENGALI_CONJUNCT_RE.finditer(text)]


def count_intact_conjuncts(
    *,
    conjunct_spans: Sequence[tuple[int, int]],
    offsets: Sequence[tuple[int, int]],
    input_ids: Sequence[int],
    fallback_flags: Sequence[bool],
    unk_token_id: int | None,
) -> int:
    """Count how many Bengali conjunct spans remain completely intact inside a single token.

    A conjunct (c_start, c_end) is intact iff:
    1. Strictly ONE non-empty token offset (t_start, t_end) overlaps (c_start, c_end)
       (preventing false passes when outer UTF-8 characters are split across neighbor tokens),
    2. That single token covers t_start <= c_start and t_end >= c_end, and
    3. That token is neither an UNK token nor a broken byte-fallback token.
    """
    if not conjunct_spans:
        return 0

    non_empty_tokens: list[tuple[int, int, int, bool]] = [
        (int(t_start), int(t_end), int(input_ids[idx]), fallback_flags[idx])
        for idx, (t_start, t_end) in enumerate(offsets)
        if int(t_end) > int(t_start)
    ]

    is_monotonic = all(
        non_empty_tokens[i][0] <= non_empty_tokens[i + 1][0]
        for i in range(len(non_empty_tokens) - 1)
    )

    intact = 0
    cursor = 0
    total_non_empty = len(non_empty_tokens)

    for c_start, c_end in conjunct_spans:
        overlapping: list[tuple[int, int, int, bool]] = []

        if is_monotonic:
            while cursor < total_non_empty and non_empty_tokens[cursor][1] <= c_start:
                cursor += 1
            probe = cursor
            while probe < total_non_empty and non_empty_tokens[probe][0] < c_end:
                tok_entry = non_empty_tokens[probe]
                if tok_entry[1] > c_start:
                    overlapping.append(tok_entry)
                probe += 1
        else:
            overlapping = [
                tok_entry
                for tok_entry in non_empty_tokens
                if tok_entry[1] > c_start and tok_entry[0] < c_end
            ]

        if len(overlapping) != 1:
            continue

        t_start, t_end, tid, is_fb = overlapping[0]
        if is_fb:
            continue
        if unk_token_id is not None and tid == unk_token_id:
            continue
        if t_start <= c_start and t_end >= c_end:
            intact += 1

    return intact


class BengaliCounts(NamedTuple):
    """Counts behind the Bengali-only scores for one text."""

    bytes: int
    tokens: int
    chars: int
    fallback_chars: int


def _safe_ratio(numerator: int, denominator: int) -> float:
    """Divide, returning 0.0 when there is nothing to divide by."""
    return numerator / denominator if denominator else 0.0


def count_bengali_metrics(
    *,
    text: str,
    offsets: Sequence[tuple[int, int]],
    fallback_flags: Sequence[bool],
) -> BengaliCounts:
    """Count Bengali bytes, tokens touching Bengali, Bengali chars and fallback Bengali chars.

    - A token counts as Bengali if its character span contains at least one Bengali char.
    - A Bengali char counts as fallback if any fallback token's span covers it. Each char is
      counted once, so a letter split into 3 byte tokens adds 1, not 3.
    """
    bengali_positions = [i for i, ch in enumerate(text) if is_bengali_char(ch)]
    is_bengali = [False] * len(text)
    for i in bengali_positions:
        is_bengali[i] = True

    # prefix[i] = number of Bengali chars in text[:i]
    prefix = [0] * (len(text) + 1)
    for i, flag in enumerate(is_bengali):
        prefix[i + 1] = prefix[i] + (1 if flag else 0)

    bengali_tokens = 0
    fallback_positions: set[int] = set()
    for (start, end), is_fb in zip(offsets, fallback_flags, strict=True):
        start = max(0, min(start, len(text)))
        end = max(start, min(end, len(text)))
        if prefix[end] - prefix[start] == 0:
            continue
        bengali_tokens += 1
        if is_fb:
            fallback_positions.update(i for i in range(start, end) if is_bengali[i])

    return BengaliCounts(
        bytes=sum(len(text[i].encode("utf-8")) for i in bengali_positions),
        tokens=bengali_tokens,
        chars=len(bengali_positions),
        fallback_chars=len(fallback_positions),
    )


def profile_slice(
    *,
    slice_name: str,
    text: str,
    tokenizer: TokenizerLike,
    family: TokenizerFamily,
    fallback_cache: dict[int, bool] | None = None,
) -> SliceMetrics:
    """Compute SliceMetrics for a single Bengali benchmark text slice."""
    validate_bengali_text(text, source_name=slice_name)

    words = text.split()
    total_words = len(words)
    total_utf8_bytes = len(text.encode("utf-8"))

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    raw_ids = encoded["input_ids"]
    raw_offsets = encoded.get("offset_mapping")
    if raw_offsets is None:
        msg = "Tokenizer did not return offset_mapping; a fast tokenizer is required."
        raise ValueError(msg)

    input_ids: list[int] = [int(tid) for tid in raw_ids]
    offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in raw_offsets]
    total_tokens = len(input_ids)
    if total_tokens == 0:
        msg = f"Tokenizer produced 0 tokens for non-empty slice '{slice_name}'."
        raise ValueError(msg)

    token_strings = tokenizer.convert_ids_to_tokens(input_ids)
    raw_unk = getattr(tokenizer, "unk_token_id", None)
    unk_token_id = int(raw_unk) if isinstance(raw_unk, int) else None

    cache = fallback_cache if fallback_cache is not None else {}
    fallback_flags: list[bool] = []
    for tid, tok_str in zip(input_ids, token_strings, strict=True):
        cached = cache.get(tid)
        if cached is None:
            cached = is_byte_fallback_token(
                token_id=tid,
                token_str=tok_str,
                family=family,
                tokenizer=tokenizer,
                unk_token_id=unk_token_id,
            )
            cache[tid] = cached
        fallback_flags.append(cached)

    fallback_tokens = sum(1 for flag in fallback_flags if flag)
    fertility = total_tokens / total_words
    bytes_per_token = total_utf8_bytes / total_tokens
    byte_fallback_rate = (fallback_tokens / total_tokens) * 100.0

    bengali = count_bengali_metrics(text=text, offsets=offsets, fallback_flags=fallback_flags)

    conjunct_spans = find_bengali_conjunct_spans(text)
    conjunct_count = len(conjunct_spans)
    intact_conjuncts = count_intact_conjuncts(
        conjunct_spans=conjunct_spans,
        offsets=offsets,
        input_ids=input_ids,
        fallback_flags=fallback_flags,
        unk_token_id=unk_token_id,
    )
    conjunct_integrity_rate = (
        100.0 if conjunct_count == 0 else (intact_conjuncts / conjunct_count) * 100.0
    )

    return SliceMetrics(
        slice_name=slice_name,
        total_words=total_words,
        total_tokens=total_tokens,
        total_utf8_bytes=total_utf8_bytes,
        fallback_tokens=fallback_tokens,
        fertility=fertility,
        bytes_per_token=bytes_per_token,
        byte_fallback_rate=byte_fallback_rate,
        conjunct_count=conjunct_count,
        intact_conjuncts=intact_conjuncts,
        conjunct_integrity_rate=conjunct_integrity_rate,
        bengali_bytes=bengali.bytes,
        bengali_tokens=bengali.tokens,
        bengali_chars=bengali.chars,
        bengali_fallback_chars=bengali.fallback_chars,
        bengali_bytes_per_token=_safe_ratio(bengali.bytes, bengali.tokens),
        bengali_byte_fallback_rate=_safe_ratio(bengali.fallback_chars, bengali.chars) * 100.0,
    )


def _resolve_vocab_size(tokenizer: TokenizerLike) -> int:
    try:
        length = len(tokenizer)
        if length > 0:
            return length
    except TypeError:
        pass
    raw_vocab_size = getattr(tokenizer, "vocab_size", 0)
    if isinstance(raw_vocab_size, int) and raw_vocab_size > 0:
        return raw_vocab_size
    msg = "Unable to determine positive vocab_size from tokenizer."
    raise ValueError(msg)


def profile_model(
    *,
    model_id: str,
    tokenizer: TokenizerLike,
    slices: Sequence[tuple[str, str]],
    revision: str | None = None,
) -> ModelAuditReport:
    """Profile a loaded tokenizer across all benchmark slices and pool overall scores."""
    if not slices:
        msg = "At least one benchmark slice is required to profile a model."
        raise ValueError(msg)

    family = detect_tokenizer_family(tokenizer)
    vocab_size = _resolve_vocab_size(tokenizer)
    fallback_cache: dict[int, bool] = {}

    slice_reports: list[SliceMetrics] = [
        profile_slice(
            slice_name=slice_name,
            text=text,
            tokenizer=tokenizer,
            family=family,
            fallback_cache=fallback_cache,
        )
        for slice_name, text in slices
    ]

    pooled_words = sum(s.total_words for s in slice_reports)
    pooled_tokens = sum(s.total_tokens for s in slice_reports)
    pooled_bytes = sum(s.total_utf8_bytes for s in slice_reports)
    pooled_fallbacks = sum(s.fallback_tokens for s in slice_reports)
    pooled_conjuncts = sum(s.conjunct_count for s in slice_reports)
    pooled_intact = sum(s.intact_conjuncts for s in slice_reports)

    overall_fertility = pooled_tokens / pooled_words
    overall_bpt = pooled_bytes / pooled_tokens
    overall_byte_fallback_rate = (pooled_fallbacks / pooled_tokens) * 100.0
    overall_cir = (
        100.0 if pooled_conjuncts == 0 else (pooled_intact / pooled_conjuncts) * 100.0
    )
    overall_bengali_bpt = _safe_ratio(
        sum(s.bengali_bytes for s in slice_reports),
        sum(s.bengali_tokens for s in slice_reports),
    )
    overall_bengali_fallback_rate = (
        _safe_ratio(
            sum(s.bengali_fallback_chars for s in slice_reports),
            sum(s.bengali_chars for s in slice_reports),
        )
        * 100.0
    )

    return ModelAuditReport(
        model_id=model_id,
        tokenizer_family=family,
        vocab_size=vocab_size,
        slices=slice_reports,
        overall_fertility=overall_fertility,
        overall_bpt=overall_bpt,
        overall_byte_fallback_rate=overall_byte_fallback_rate,
        overall_cir=overall_cir,
        overall_bengali_bpt=overall_bengali_bpt,
        overall_bengali_byte_fallback_rate=overall_bengali_fallback_rate,
        revision=revision,
        notes=list(MODEL_NOTES.get(model_id, ())),
    )


def _error_headline(exc: BaseException) -> str:
    """Return the first non-empty line of an error, or its type name if it has no text.

    A line ending in ":" only introduces the next one (transformers does this), so both are kept.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    if lines[0].endswith(":") and len(lines) > 1:
        return f"{lines[0]} {lines[1]}"
    return lines[0]


def _iter_error_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an error and every error wrapped inside it, each once, even if they form a cycle."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend((current.__context__, current.__cause__))


def _skip_reason(exc: BaseException) -> str | None:
    """Return why a model should be skipped, or None if the error must stop the audit.

    Uses error types only, never message text. GatedRepoError is a subtype of
    RepositoryNotFoundError, so it is looked for first.
    """
    chain = list(_iter_error_chain(exc))

    if any(isinstance(err, (GatedRepoError, LocalTokenNotFoundError)) for err in chain):
        return GATED_AUTH_REASON
    if any(isinstance(err, RepositoryNotFoundError) for err in chain):
        return MODEL_NOT_FOUND_REASON
    for err in chain:
        if isinstance(err, HfHubHTTPError) and not isinstance(err, _NOT_LOGIN_ERRORS):
            if getattr(err.response, "status_code", None) in (401, 403):
                return GATED_AUTH_REASON
    return None


def run_audit(
    *,
    models: Sequence[str],
    benchmarks_dir: Path,
    tokenizer_loader: TokenizerLoader = default_tokenizer_loader,
    revision_resolver: RevisionResolver = default_revision_resolver,
) -> AuditSummary:
    """Run the Phase 1 Bengali tokenization audit across multiple models and slices."""
    if not models:
        msg = "At least one model ID must be provided."
        raise ValueError(msg)

    environment = collect_run_environment()
    slices, benchmark_files = load_benchmark_files(benchmarks_dir)
    reports: list[ModelAuditReport] = []
    skipped_models: dict[str, str] = {}

    for model_id in models:
        try:
            tokenizer = tokenizer_loader(model_id)
        except Exception as exc:
            reason = _skip_reason(exc)
            if reason is None:
                raise ModelLoadError(model_id, exc) from exc
            skipped_models[model_id] = f"{reason} ({_error_headline(exc)})"
            continue

        report = profile_model(
            model_id=model_id,
            tokenizer=tokenizer,
            slices=slices,
            revision=revision_resolver(model_id),
        )
        reports.append(report)

    return AuditSummary(
        environment=environment,
        benchmark_files=benchmark_files,
        reports=reports,
        skipped_models=skipped_models,
    )


__all__ = [
    "BENGALI_CHAR_RE",
    "BengaliCounts",
    "BENGALI_CONJUNCT_RE",
    "CANONICAL_SLICE_ORDER",
    "DEFAULT_MODELS",
    "GATED_AUTH_REASON",
    "MODEL_NOTES",
    "MODEL_NOT_FOUND_REASON",
    "ModelLoadError",
    "REPORTED_PACKAGES",
    "RevisionResolver",
    "SENTENCEPIECE_HEX_BYTE_RE",
    "TokenizerLike",
    "TokenizerLoader",
    "collect_run_environment",
    "count_bengali_metrics",
    "count_intact_conjuncts",
    "default_revision_resolver",
    "default_tokenizer_loader",
    "detect_tokenizer_family",
    "find_bengali_conjunct_spans",
    "is_bengali_char",
    "is_byte_fallback_token",
    "load_benchmark_files",
    "load_benchmark_slices",
    "profile_model",
    "profile_slice",
    "run_audit",
    "validate_bengali_text",
]
