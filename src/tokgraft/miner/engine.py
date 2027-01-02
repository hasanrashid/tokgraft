"""Bengali subword miner: finds new Bengali pieces worth adding to a base tokenizer.

Two strategies (see `prompts/phase_2_prompt_as_code_instructions.md`, section 4C):

- `direct_add` (default for Byte-Level BPE, plan B2): train a character-level BPE on the
  normalized corpus, keep Bengali pieces that start and end on a letter boundary, rank them
  by estimated tokens saved, then, for Byte-Level BPE, check them with the real base
  tokenizer plus the candidates as added tokens and drop pieces that save nothing or that
  cut a conjunct.
- `continued_bpe`: train a Byte-Level BPE with the base tokenizer's own pre-tokenizer and
  keep the new merges whose parts already exist, in merge order. In Qwen and Llama-3 these
  merges cannot cross a hasanta, so they cannot produce a conjunct such as `ক্ষ` (plan B2);
  this strategy is kept for comparison.

No model weights and no `torch`: only tokenizer files are loaded.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

from tokgraft.normalizer import normalize_bengali
from tokgraft.profiler.engine import (
    BENGALI_CHAR_RE,
    BENGALI_CONJUNCT_RE,
    BENGALI_CONSONANT_PATTERN,
    BENGALI_JOIN_PATTERN,
    default_tokenizer_loader,
    detect_tokenizer_family,
)
from tokgraft.schemas import MinedToken, MinedVocabulary, MiningStrategy, TokenizerFamily

WORDPIECE_REJECTION = (
    "WordPiece models like BanglaBERT are baseline-only and do not support "
    "BPE/SentencePiece surgery"
)

MIN_TOKENS = 1
MAX_TOKENS = 50_000

HASANTA = "\u09cd"
NUKTA = "\u09bc"
ZWJ = "\u200d"
ZWNJ = "\u200c"

# A Bengali "word": a run of Bengali-block characters and joiners.
BENGALI_WORD_RE = re.compile(r"[\u0980-\u09ff\u200c\u200d]+")

# An orthographic syllable: consonant cluster (with optional final ৎ), then an optional
# vowel sign and an optional chandrabindu/anusvara/visarga. Examples: `ক্ষে`, `স্বা`, `বাং`.
SYLLABLE_RE = re.compile(
    rf"{BENGALI_CONSONANT_PATTERN}(?:{BENGALI_JOIN_PATTERN}{BENGALI_CONSONANT_PATTERN})*"
    rf"(?:{BENGALI_JOIN_PATTERN}\u09ce)?[\u09be-\u09cc\u09d7]?[\u0981-\u0983]?"
)

# Characters that attach to the character before them. A piece must not start with one,
# and a match must not end right before one.
_ATTACHING = frozenset([HASANTA, NUKTA, ZWJ, ZWNJ])


def _is_attaching(char: str) -> bool:
    return char in _ATTACHING or unicodedata.category(char) in ("Mn", "Mc")


def is_boundary_aligned(piece: str) -> bool:
    """True if `piece` starts on a letter and does not end in the middle of a cluster.

    Examples: `ক্ষমা` -> True; `্ষম` (starts with a hasanta) -> False;
    `ক্` (ends with a hasanta) -> False; `ড` + `়` -> True.
    """
    if not piece or _is_attaching(piece[0]):
        return False
    return piece[-1] not in (HASANTA, ZWJ, ZWNJ)


def is_bengali_piece(piece: str) -> bool:
    """True if every character is in the Bengali block or a joiner, and at least one letter."""
    return bool(BENGALI_WORD_RE.fullmatch(piece)) and BENGALI_CHAR_RE.search(piece) is not None


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def _corpus_files(corpus: Path) -> list[Path]:
    if not corpus.exists():
        msg = f"Corpus path does not exist: {corpus}"
        raise ValueError(msg)
    if corpus.is_file():
        if corpus.suffix.lower() != ".txt":
            msg = f"Corpus file must be a .txt file: {corpus}"
            raise ValueError(msg)
        return [corpus]
    files = sorted(corpus.glob("*.txt"))
    if not files:
        msg = f"No .txt corpus files found in: {corpus}"
        raise ValueError(msg)
    return files


def load_corpus_lines(corpus: Path) -> list[str]:
    """Read a .txt file or a folder of .txt files, normalize each line, drop empty lines.

    Raises ValueError for a missing path, no .txt files, or no Bengali text at all.
    """
    lines: list[str] = []
    for path in _corpus_files(corpus):
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                line = normalize_bengali(raw.strip())
                if line:
                    lines.append(line)
    if not lines:
        msg = f"Corpus is empty: {corpus}"
        raise ValueError(msg)
    if not any(BENGALI_CHAR_RE.search(line) for line in lines):
        msg = f"Corpus contains no Bengali script characters (U+0980..U+09FF): {corpus}"
        raise ValueError(msg)
    return lines


def count_bengali_words(lines: Iterable[str]) -> Counter[str]:
    """Count Bengali words (runs of Bengali characters) across normalized lines."""
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update(BENGALI_WORD_RE.findall(line))
    return counts


def count_word_contexts(lines: Iterable[str]) -> tuple[Counter[str], Counter[str]]:
    """Count each Bengali word twice over: after a space, and anywhere else.

    Example: in `আমি করে, (করে` the word `করে` is counted once after a space and once
    bare (after `(`). Most words in running text follow a space, and Byte-Level BPE glues
    that space to the next piece, so space-prefixed pieces (` করে`) are worth mining.
    """
    spaced: Counter[str] = Counter()
    bare: Counter[str] = Counter()
    for line in lines:
        for match in BENGALI_WORD_RE.finditer(line):
            start = match.start()
            if start > 0 and line[start - 1] == " ":
                spaced[match.group()] += 1
            else:
                bare[match.group()] += 1
    return spaced, bare


def is_space_prefixed_piece(piece: str) -> bool:
    """True for a mined piece that starts a word after a space, such as ` করে`."""
    rest = piece[1:]
    return piece.startswith(" ") and is_bengali_piece(rest) and is_boundary_aligned(rest)


def _spaced_prefix_frequencies(
    pieces: Iterable[str], spaced_words: Counter[str]
) -> Counter[str]:
    """How often each piece starts a word that follows a space.

    Example: `করে` starts ` করে`, ` করেন` and ` করেছিলেন`, so its count is the sum of theirs.
    """
    wanted = set(pieces)
    longest = max((len(p) for p in wanted), default=0)
    counts: Counter[str] = Counter()
    for word, freq in spaced_words.items():
        for end in range(1, min(len(word), longest) + 1):
            prefix = word[:end]
            if prefix in wanted:
                counts[prefix] += freq
    return counts


# ---------------------------------------------------------------------------
# Base tokenizer helpers
# ---------------------------------------------------------------------------


def backend_of(tokenizer: Any) -> Tokenizer:
    """Return the `tokenizers.Tokenizer` behind a Hugging Face fast tokenizer."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if isinstance(backend, Tokenizer):
        return backend
    if isinstance(tokenizer, Tokenizer):
        return tokenizer
    msg = "Base tokenizer must be a Hugging Face fast tokenizer (tokenizer.json)."
    raise ValueError(msg)


def check_supported_family(family: TokenizerFamily) -> None:
    """Reject WordPiece and unknown tokenizer families with a clear ValueError."""
    if family == "wordpiece":
        raise ValueError(WORDPIECE_REJECTION)
    if family == "unknown":
        msg = "Unsupported tokenizer family 'unknown': expected Byte-Level BPE or SentencePiece."
        raise ValueError(msg)


def _token_counts(backend: Tokenizer, texts: Sequence[str]) -> list[int]:
    if not texts:
        return []
    encodings = backend.encode_batch(list(texts), add_special_tokens=False)
    return [len(enc.ids) for enc in encodings]


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table used by the ByteLevel pre-tokenizer."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = list(printable)
    code_points = list(printable)
    extra = 0
    for b in range(256):
        if b not in byte_values:
            byte_values.append(b)
            code_points.append(256 + extra)
            extra += 1
    return {chr(cp): b for b, cp in zip(byte_values, code_points, strict=True)}


_BYTE_DECODER = _byte_decoder()
_BYTE_ENCODER = {b: ch for ch, b in _BYTE_DECODER.items()}


def bytelevel_to_text(piece: str) -> str | None:
    """Decode a ByteLevel vocab string (e.g. `à¦ķ`) to text, or None if not valid UTF-8."""
    try:
        raw = bytes(_BYTE_DECODER[ch] for ch in piece)
        return raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def text_to_bytelevel(text: str) -> str:
    """Encode text to its ByteLevel vocab string (`ক` -> `à¦ķ`)."""
    return "".join(_BYTE_ENCODER[b] for b in text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Strategy: direct_add
# ---------------------------------------------------------------------------


@dataclass
class _Candidate:
    text: str
    frequency: int
    base_tokens: int
    score: float = field(init=False)

    def __post_init__(self) -> None:
        self.score = float(self.frequency * (self.base_tokens - 1))


def _train_char_bpe(words: Counter[str], vocab_size: int) -> Tokenizer:
    """Train a character-level BPE on Bengali words (marks stay with their letters)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, show_progress=False)

    def _iter() -> Iterator[str]:
        for word, freq in words.items():
            # Repeat each word (capped) so frequent words weigh more without huge iterators.
            yield " ".join([word] * min(freq, 50))

    tok.train_from_iterator(_iter(), trainer=trainer, length=len(words))
    return tok


def count_conjuncts_and_syllables(words: Counter[str]) -> Counter[str]:
    """Count conjunct clusters (`ক্ষ`, `ক্ষ্য`) and syllables (`ক্ষে`, `বাং`) in the words.

    The character BPE alone tends to learn whole words and misses bare conjuncts, so these
    seed the candidate pool (prompt section 7, B3).
    """
    counts: Counter[str] = Counter()
    for word, freq in words.items():
        spans = {m.span() for m in BENGALI_CONJUNCT_RE.finditer(word)}
        spans |= {m.span() for m in SYLLABLE_RE.finditer(word) if m.end() - m.start() >= 2}
        for start, end in spans:
            counts[word[start:end]] += freq
    return counts


def _piece_frequencies(bpe: Tokenizer, words: Counter[str]) -> Counter[str]:
    items = list(words.items())
    encodings = bpe.encode_batch([w for w, _ in items], add_special_tokens=False)
    freqs: Counter[str] = Counter()
    for (_, freq), enc in zip(items, encodings, strict=True):
        for token in enc.tokens:
            freqs[token] += freq
    return freqs


@dataclass
class _Simulation:
    contribution: dict[str, float]
    misaligned: dict[str, float]
    occurrences: dict[str, float]


def _simulate_added_tokens(
    base: Tokenizer,
    candidates: Sequence[str],
    texts_with_freq: Sequence[tuple[str, int]],
    base_counts: Sequence[int],
) -> _Simulation:
    """Encode word texts with the base tokenizer plus `candidates` as added tokens.

    Each text is a word as it appears in running text: after a space (` করে`) or bare
    (`করে`, at a line start or after punctuation), with its own frequency.

    For each candidate: tokens saved (shared among the new tokens in a word), and how often
    a match starts or ends inside a letter cluster (for example `লক` matching the start of
    `লক্ষ্য` and cutting the conjunct `ক্ষ`). A match that ends before a vowel sign
    (`ক্ষ` in `শিক্ষা`) keeps the cluster whole and is fine.
    """
    augmented = Tokenizer.from_str(base.to_str())
    start_id = augmented.get_vocab_size(with_added_tokens=True)
    augmented.add_tokens([AddedToken(c, normalized=True) for c in candidates])
    id_to_text = {augmented.token_to_id(c): c for c in candidates}

    contribution: dict[str, float] = dict.fromkeys(candidates, 0.0)
    misaligned: dict[str, float] = dict.fromkeys(candidates, 0.0)
    occurrences: dict[str, float] = dict.fromkeys(candidates, 0.0)

    texts = [t for t, _ in texts_with_freq]
    encodings = augmented.encode_batch(texts, add_special_tokens=False)
    for (text, freq), base_n, enc in zip(texts_with_freq, base_counts, encodings, strict=True):
        new_positions = [
            (i, tid) for i, tid in enumerate(enc.ids) if tid >= start_id and tid in id_to_text
        ]
        if not new_positions:
            continue
        saved = (base_n - len(enc.ids)) * freq
        share = saved / len(new_positions)
        for i, tid in new_positions:
            piece = id_to_text[tid]
            contribution[piece] += share
            occurrences[piece] += freq
            start, end = enc.offsets[i]
            starts_inside = start > 0 and text[start - 1] in (HASANTA, ZWJ)
            ends_inside = end < len(text) and text[end] in _ATTACHING
            if starts_inside or ends_inside:
                misaligned[piece] += freq
    return _Simulation(contribution, misaligned, occurrences)


def _mine_direct_add(
    *,
    base: Tokenizer,
    family: TokenizerFamily,
    words: Counter[str],
    spaced_words: Counter[str],
    bare_words: Counter[str],
    num_tokens: int,
    max_misaligned_rate: float,
    refine_rounds: int,
    simulation_words: int,
) -> tuple[list[MinedToken], int]:
    bpe = _train_char_bpe(words, vocab_size=max(num_tokens * 4, 1000))
    piece_freqs = _piece_frequencies(bpe, words)
    for piece, freq in count_conjuncts_and_syllables(words).items():
        piece_freqs[piece] = max(piece_freqs[piece], freq)
    bare_pool = [
        p for p, f in piece_freqs.items()
        if f >= 2 and len(p) >= 2 and is_bengali_piece(p) and is_boundary_aligned(p)
    ]
    # Space-prefixed variants (` করে`): the base tokenizer glues the space before a word to
    # its first piece, so a bare `করে` token would leave the space as a token of its own
    # (` করেছিলেন` -> ` ` + `করে` + `ছিলেন`). Single letters count too (` ক`).
    single_letters = {w[0] for w in spaced_words if is_boundary_aligned(w[0])}
    spaced_freqs = _spaced_prefix_frequencies([*bare_pool, *single_letters], spaced_words)
    for piece, freq in spaced_freqs.items():
        if freq >= 2:
            piece_freqs[" " + piece] = freq
    pool_texts = bare_pool + [" " + p for p, f in spaced_freqs.items() if f >= 2]
    base_counts = _token_counts(base, pool_texts)
    skipped_existing = sum(1 for n in base_counts if n <= 1)
    pool = sorted(
        (
            _Candidate(text=p, frequency=piece_freqs[p], base_tokens=n)
            for p, n in zip(pool_texts, base_counts, strict=True)
            if n > 1
        ),
        key=lambda c: (-c.score, c.text),
    )

    if family != "byte_level_bpe" or refine_rounds <= 0:
        return [MinedToken(text=c.text, score=c.score) for c in pool[:num_tokens]], skipped_existing

    # Refine with the real base tokenizer (Byte-Level BPE: candidates become added tokens).
    texts_with_freq: list[tuple[str, int]] = []
    for word, _ in words.most_common(simulation_words):
        if spaced_words[word]:
            texts_with_freq.append((" " + word, spaced_words[word]))
        if bare_words[word]:
            texts_with_freq.append((word, bare_words[word]))
    word_base_counts = _token_counts(base, [t for t, _ in texts_with_freq])
    rejected: set[str] = set()
    selected: list[_Candidate] = []
    sim: _Simulation | None = None
    for _ in range(refine_rounds):
        selected = [c for c in pool if c.text not in rejected][:num_tokens]
        sim = _simulate_added_tokens(
            base, [c.text for c in selected], texts_with_freq, word_base_counts
        )
        newly_rejected = {
            c.text
            for c in selected
            if sim.contribution[c.text] <= 0.0
            or (
                sim.occurrences[c.text] > 0
                and sim.misaligned[c.text] / sim.occurrences[c.text] > max_misaligned_rate
            )
        }
        if not newly_rejected:
            break
        rejected |= newly_rejected
    selected = [c for c in pool if c.text not in rejected][:num_tokens]
    if sim is not None:
        scores = sim.contribution
        selected.sort(key=lambda c: (-scores.get(c.text, c.score), c.text))
    return (
        [
            MinedToken(text=c.text, score=round(sim.contribution.get(c.text, c.score), 3))
            if sim is not None
            else MinedToken(text=c.text, score=c.score)
            for c in selected
        ],
        skipped_existing,
    )


# ---------------------------------------------------------------------------
# Strategy: continued_bpe
# ---------------------------------------------------------------------------


def _train_bytelevel_bpe(base: Tokenizer, lines: Sequence[str], vocab_size: int) -> list[str]:
    """Train a Byte-Level BPE with the base pre-tokenizer; return merges in order."""
    tok = Tokenizer(models.BPE())
    tok.normalizer = base.normalizer
    tok.pre_tokenizer = base.pre_tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(lines, trainer=trainer, length=len(lines))
    raw_merges = json.loads(tok.to_str())["model"]["merges"]
    merges: list[str] = []
    for merge in raw_merges:
        merges.append(" ".join(merge) if isinstance(merge, list) else str(merge))
    return merges


def _base_vocab_strings(base: Tokenizer) -> set[str]:
    return set(base.get_vocab(with_added_tokens=True))


def append_bytelevel_merges(
    data: dict[str, Any], merges: Sequence[tuple[str, str]]
) -> dict[str, int]:
    """Append byte-level merges (and their merged tokens) to a parsed tokenizer.json.

    Returns {merged byte-level string: new ID}. Existing added tokens are first listed in
    the model vocab under their current IDs: otherwise `tokenizers` renumbers them to sit
    right after the grown model vocab (measured: Qwen2.5's `<|endoftext|>` moved from
    151643 to 151871).
    """
    model = data["model"]
    model_vocab: dict[str, int] = model["vocab"]
    model_merges: list[Any] = model["merges"]
    as_lists = bool(model_merges) and isinstance(model_merges[0], list)
    for entry in data.get("added_tokens", []):
        model_vocab.setdefault(entry["content"], entry["id"])
    if sorted(model_vocab.values()) != list(range(len(model_vocab))):
        msg = "tokenizer.json IDs are not contiguous; refusing to append merges."
        raise ValueError(msg)
    next_id = len(model_vocab)
    added: dict[str, int] = {}
    for left, right in merges:
        merged = left + right
        if merged in model_vocab or left not in model_vocab or right not in model_vocab:
            continue
        model_vocab[merged] = next_id
        added[merged] = next_id
        next_id += 1
        model_merges.append([left, right] if as_lists else f"{left} {right}")
    return added


def _prune_unreachable(
    base: Tokenizer, merges: list[tuple[str, str]], max_rounds: int = 5
) -> tuple[list[tuple[str, str]], int]:
    """Drop merges whose token the base tokenizer can never produce, and their dependents.

    Appended merges have the lowest priority, so the base's own merges may cut the text
    differently and never form the pair. Example (Qwen2.5, benchmarks): `ের` and `িক`
    were learned but encoding `ের` alone did not give the new token.
    Returns the kept merges and how many were dropped.
    """
    kept = list(merges)
    dropped = 0
    for _ in range(max_rounds):
        data = json.loads(base.to_str())
        added = append_bytelevel_merges(data, kept)
        trial = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        bad: set[str] = set()
        for piece, token_id in added.items():
            text = bytelevel_to_text(piece)
            if text is None or trial.encode(text, add_special_tokens=False).ids != [token_id]:
                bad.add(piece)
        if not bad:
            break
        # Remove bad merges and, transitively, merges that build on them.
        changed = True
        while changed:
            changed = False
            for left, right in list(kept):
                if left + right in bad or left in bad or right in bad:
                    kept.remove((left, right))
                    bad.add(left + right)
                    dropped += 1
                    changed = True
    return kept, dropped


def _mine_continued_bpe_bytelevel(
    *, base: Tokenizer, lines: Sequence[str], num_tokens: int
) -> tuple[list[MinedToken], list[tuple[str, str]], int]:
    base_vocab = _base_vocab_strings(base)
    merges = _train_bytelevel_bpe(base, lines, vocab_size=256 + num_tokens * 4)
    available = set(base_vocab)
    tokens: list[MinedToken] = []
    kept_merges: list[tuple[str, str]] = []
    skipped_existing = 0
    for rank, merge in enumerate(merges):
        left, _, right = merge.partition(" ")
        merged = left + right
        if merged in base_vocab:
            skipped_existing += 1
            continue
        if left not in available or right not in available:
            continue
        text = bytelevel_to_text(merged)
        if text is None or BENGALI_CHAR_RE.search(text) is None:
            continue
        if not is_bengali_piece(text.lstrip(" ")):
            continue
        available.add(merged)
        kept_merges.append((left, right))
        tokens.append(MinedToken(text=text, score=float(rank)))
        if len(tokens) >= num_tokens:
            break
    kept_merges, _ = _prune_unreachable(base, kept_merges)
    kept_texts = {bytelevel_to_text(left + right) for left, right in kept_merges}
    tokens = [t for t in tokens if t.text in kept_texts]
    return tokens, kept_merges, skipped_existing


def _mine_continued_bpe_sentencepiece(
    *, base: Tokenizer, words: Counter[str], num_tokens: int
) -> tuple[list[MinedToken], int]:
    """Pieces from a character BPE in merge order; parts must already exist (chain order)."""
    bpe = _train_char_bpe(words, vocab_size=max(num_tokens * 4, 1000))
    raw_merges = json.loads(bpe.to_str())["model"]["merges"]
    base_vocab = _base_vocab_strings(base)
    available = {p.lstrip("\u2581") for p in base_vocab}
    tokens: list[MinedToken] = []
    skipped_existing = 0
    for rank, merge in enumerate(raw_merges):
        left, right = (merge if isinstance(merge, list) else str(merge).split(" ", 1))
        merged = left + right
        if merged in available:
            skipped_existing += 1
            continue
        if left not in available or right not in available:
            continue
        if not (is_bengali_piece(merged) and is_boundary_aligned(merged)):
            continue
        available.add(merged)
        tokens.append(MinedToken(text=merged, score=float(rank)))
        if len(tokens) >= num_tokens:
            break
    return tokens, skipped_existing


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def default_strategy_for(family: TokenizerFamily) -> MiningStrategy:
    """`direct_add` for every supported family (plan B2)."""
    check_supported_family(family)
    return "direct_add"


def mine_bengali_vocab(
    *,
    base_model_id: str,
    corpus: Path,
    num_tokens: int = 2000,
    strategy: MiningStrategy | None = None,
    tokenizer_loader: Callable[[str], Any] = default_tokenizer_loader,
    max_misaligned_rate: float = 0.05,
    refine_rounds: int = 3,
    simulation_words: int = 200_000,
) -> MinedVocabulary:
    """Mine up to `num_tokens` new Bengali pieces for `base_model_id` from `corpus`.

    `strategy=None` picks the family default (`direct_add`).
    """
    if not MIN_TOKENS <= num_tokens <= MAX_TOKENS:
        msg = f"num_tokens must be between {MIN_TOKENS} and {MAX_TOKENS}, got {num_tokens}"
        raise ValueError(msg)

    tokenizer = tokenizer_loader(base_model_id)
    family = detect_tokenizer_family(tokenizer)
    check_supported_family(family)
    chosen: MiningStrategy = strategy or default_strategy_for(family)
    base = backend_of(tokenizer)

    lines = load_corpus_lines(corpus)
    words = count_bengali_words(lines)
    spaced_words, bare_words = count_word_contexts(lines)
    if not words:
        msg = f"Corpus contains no Bengali words: {corpus}"
        raise ValueError(msg)

    merges: list[tuple[str, str]] = []
    if chosen == "direct_add":
        tokens, skipped = _mine_direct_add(
            base=base,
            family=family,
            words=words,
            spaced_words=spaced_words,
            bare_words=bare_words,
            num_tokens=num_tokens,
            max_misaligned_rate=max_misaligned_rate,
            refine_rounds=refine_rounds,
            simulation_words=simulation_words,
        )
    elif family == "byte_level_bpe":
        tokens, merges, skipped = _mine_continued_bpe_bytelevel(
            base=base, lines=lines, num_tokens=num_tokens
        )
    else:
        tokens, skipped = _mine_continued_bpe_sentencepiece(
            base=base, words=words, num_tokens=num_tokens
        )

    return MinedVocabulary(
        base_model_id=base_model_id,
        tokenizer_family=family,
        strategy=chosen,
        requested_tokens=num_tokens,
        actual_tokens=len(tokens),
        tokens=tokens,
        merges=merges,
        skipped_existing_count=skipped,
    )


def save_mined_vocabulary(vocab: MinedVocabulary, output: Path) -> None:
    """Write a MinedVocabulary as indented UTF-8 JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(vocab.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_mined_vocabulary(path: Path) -> MinedVocabulary:
    """Read a MinedVocabulary JSON file written by `save_mined_vocabulary`."""
    if not path.is_file():
        msg = f"Mined vocabulary file does not exist: {path}"
        raise ValueError(msg)
    return MinedVocabulary.model_validate_json(path.read_text(encoding="utf-8"))


__all__ = [
    "WORDPIECE_REJECTION",
    "backend_of",
    "bytelevel_to_text",
    "check_supported_family",
    "count_bengali_words",
    "count_word_contexts",
    "default_strategy_for",
    "is_bengali_piece",
    "is_boundary_aligned",
    "is_space_prefixed_piece",
    "load_corpus_lines",
    "load_mined_vocabulary",
    "mine_bengali_vocab",
    "save_mined_vocabulary",
    "text_to_bytelevel",
]
