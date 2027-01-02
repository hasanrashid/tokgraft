"""Tiny offline tokenizers and corpora for the Phase 2 tests.

- `build_byte_level_dir`: a small Qwen-like Byte-Level BPE tokenizer (same split pattern,
  NFC normalizer, ByteLevel bytes, `<|im_start|>`-style special tokens and a chat template).
- `build_sentencepiece_dir`: a small Gemma-like SentencePiece BPE `tokenizer.model`
  (byte fallback, no dummy prefix) that `AutoTokenizer` converts to a fast tokenizer.
- `build_wordpiece_dir`: a small BanglaBERT-like WordPiece tokenizer.
Nothing is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import sentencepiece as spm
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

QWEN_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
)

BENGALI_SENTENCES: tuple[str, ...] = (
    "আমার সোনার বাংলা আমি তোমায় ভালোবাসি",
    "শিক্ষা জাতির মেরুদণ্ড এবং শিক্ষক সমাজের পথপ্রদর্শক",
    "রাষ্ট্রের লক্ষ্য হলো সকলের জন্য শিক্ষা ও স্বাস্থ্য",
    "ক্ষমা মহত্ত্বের লক্ষণ এবং ক্ষমাশীল মানুষ সম্মানিত",
    "বিজ্ঞান ও প্রযুক্তি আমাদের জীবনকে সহজ করেছে",
    "বাংলাদেশের স্বাধীনতা সংগ্রাম একটি গৌরবময় অধ্যায়",
    "নদীর তীরে বসে সূর্যাস্ত দেখতে ভালো লাগে",
    "আজ আকাশে মেঘ করেছে বৃষ্টি হতে পারে",
)

ENGLISH_SENTENCES: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog",
    "hello world this is a small test corpus",
)


def write_corpus(path: Path, repeats: int = 6) -> Path:
    """Write a small Bengali corpus (not the benchmarks) and return its path."""
    lines = [s for _ in range(repeats) for s in BENGALI_SENTENCES]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_byte_level_dir(folder: Path) -> Path:
    """Train and save a tiny Qwen-like Byte-Level BPE tokenizer folder."""
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    # Mostly English, a little Bengali: Bengali stays fragmented, as in Qwen.
    corpus = list(ENGLISH_SENTENCES) * 30 + list(BENGALI_SENTENCES[:2])
    tok.train_from_iterator(corpus, trainer=trainer)
    fast = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tok,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    fast.chat_template = CHAT_TEMPLATE
    folder.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(folder))
    return folder


def build_sentencepiece_dir(folder: Path, work: Path) -> Path:
    """Train and save a tiny Gemma-like SentencePiece BPE tokenizer folder."""
    work.mkdir(parents=True, exist_ok=True)
    text_path = work / "spm_corpus.txt"
    lines = list(BENGALI_SENTENCES[:4]) * 5 + list(ENGLISH_SENTENCES) * 10
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = work / "spm"
    spm.SentencePieceTrainer.train(
        input=str(text_path),
        model_prefix=str(prefix),
        vocab_size=400,
        model_type="bpe",
        byte_fallback=True,
        character_coverage=1.0,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        user_defined_symbols=["<start_of_turn>", "<end_of_turn>"],
        add_dummy_prefix=False,
        minloglevel=2,
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tokenizer.model").write_bytes(prefix.with_suffix(".model").read_bytes())
    config = {
        "tokenizer_class": "GemmaTokenizer",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "chat_template": (
            "{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}"
            "<end_of_turn>\n{% endfor %}"
        ),
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


def build_wordpiece_dir(folder: Path) -> Path:
    """Save a tiny BanglaBERT-like WordPiece tokenizer folder."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "আমি": 4, "বাংলা": 5}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]",
    )
    folder.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(folder))
    return folder
