"""Phase 2 conjunct prototype (throwaway experiment, not part of the tokgraft package).

Plan: docs/antigravity/phase2-conjunct-prototype-plan.md
Tests the two High findings in reviews/phase1.md on real Hugging Face tokenizers:

  A. Add every benchmark conjunct (e.g. ক্ষ) as an added token, save, reload with
     AutoTokenizer, and compare the output token by token.
  B. Edit the saved tokenizer.json (pre-tokenizer pattern and normalizer), reload,
     and check whether the edits survive.

Downloads tokenizer files only. Never imports torch or loads model weights.

Usage:
    python notebooks/phase2_conjunct_prototype.py --benchmarks-dir benchmarks \
        --work-dir .prototype_work --output phase2_conjunct_prototype.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

import tokenizers
import transformers
from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase

DEFAULT_MODELS = ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-1.7B"]
SLICES = ["formal", "literary", "colloquial"]

# Same rule as src/tokgraft/profiler/engine.py, plus ৎ (U+09CE) allowed as a later
# member of a cluster (review finding 7).
CONSONANT = r"[\u0995-\u09B9\u09DC-\u09DF\u09F0\u09F1]\u09BC?"
LAST_MEMBER = r"(?:[\u0995-\u09B9\u09DC-\u09DF\u09F0\u09F1]\u09BC?|\u09CE)"
CONJUNCT_RE = re.compile(rf"{CONSONANT}(?:\u200D?\u09CD\u200D?{LAST_MEMBER})+")

# Short strings shown token by token in the report.
PROBES = ["ক্ষমা", " ক্ষমা", "লক্ষ্য", " লক্ষ্য", "সূক্ষ্ম", "রাষ্ট্র", "ক্ষ", "বাংলা ভাষা"]

ZWNJ = "\u200c"


# --------------------------------------------------------------------------- helpers


def load_lines(benchmarks_dir: Path) -> dict[str, list[str]]:
    lines: dict[str, list[str]] = {}
    for name in SLICES:
        path = benchmarks_dir / f"{name}.txt"
        text = path.read_text(encoding="utf-8")
        rows = [row for row in text.splitlines() if row.strip()]
        if not rows:
            raise ValueError(f"{path} has no text")
        lines[name] = rows
    return lines


def conjunct_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in CONJUNCT_RE.finditer(text)]


def intact_count(spans: list[tuple[int, int]], offsets: list[tuple[int, int]]) -> int:
    """A conjunct is intact when exactly one non-empty token overlaps it and covers it."""
    intact = 0
    toks = [(s, e) for s, e in offsets if e > s]
    for c_start, c_end in spans:
        hits = [(s, e) for s, e in toks if e > c_start and s < c_end]
        if len(hits) == 1 and hits[0][0] <= c_start and hits[0][1] >= c_end:
            intact += 1
    return intact


def piece_strings(tok: PreTrainedTokenizerBase, ids: list[int]) -> list[str]:
    """Each token decoded on its own, so byte-level pieces show as readable text."""
    return [str(tok.decode([i], clean_up_tokenization_spaces=False)) for i in ids]


def special_token_ids(tok: PreTrainedTokenizerBase) -> dict[str, int]:
    out: dict[str, int] = {}
    for tid, added in tok.added_tokens_decoder.items():
        if added.special:
            out[str(added.content)] = int(tid)
    return out


def measure(tok: PreTrainedTokenizerBase, lines: dict[str, list[str]]) -> dict[str, Any]:
    """Pooled counts over all slices, plus the raw IDs for token-by-token comparison."""
    tokens = words = conj = intact = space_only = 0
    roundtrip_failures: list[str] = []
    all_ids: list[list[int]] = []
    for rows in lines.values():
        for line in rows:
            enc = tok(line, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
            all_ids.append(ids)
            tokens += len(ids)
            words += len(line.split())
            spans = conjunct_spans(line)
            conj += len(spans)
            intact += intact_count(spans, offsets)
            space_only += sum(1 for p in piece_strings(tok, ids) if p != "" and p.strip() == "")
            if tok.decode(ids, clean_up_tokenization_spaces=False) != line:
                roundtrip_failures.append(line[:40])
    return {
        "tokens": tokens,
        "words": words,
        "fertility": round(tokens / words, 4),
        "conjuncts": conj,
        "intact_conjuncts": intact,
        "cir_percent": round(100.0 * intact / conj, 2) if conj else 100.0,
        "space_only_tokens": space_only,
        "roundtrip_failures": roundtrip_failures,
        "_ids": all_ids,
    }


def probe_table(tok: PreTrainedTokenizerBase) -> dict[str, list[str]]:
    return {
        p: piece_strings(tok, list(tok(p, add_special_tokens=False)["input_ids"])) for p in PROBES
    }


def raw_file_ids(path: Path, lines: dict[str, list[str]]) -> list[list[int]]:
    raw = Tokenizer.from_file(str(path))
    return [raw.encode(line, add_special_tokens=False).ids for rows in lines.values() for line in rows]


def strip_ids(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def first_diff(a: list[list[int]], b: list[list[int]]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# --------------------------------------------------------------------- experiment A


def experiment_a(
    model_id: str, lines: dict[str, list[str]], conjuncts: list[str], work: Path, normalized: bool
) -> dict[str, Any]:
    original = AutoTokenizer.from_pretrained(model_id)
    orig_len = len(original)
    orig_special = special_token_ids(original)
    orig_template = original.chat_template

    tok = AutoTokenizer.from_pretrained(model_id)
    new_pieces = [
        AddedToken(c, normalized=normalized, special=False, single_word=False, lstrip=False, rstrip=False)
        for c in conjuncts
    ]
    already_in_vocab = [c for c in conjuncts if c in tok.get_vocab()]
    n_added = tok.add_tokens(new_pieces)
    converted = tok.convert_tokens_to_ids(conjuncts)
    new_ids = sorted(converted if isinstance(converted, list) else [converted])

    in_memory = measure(tok, lines)
    save_dir = work / f"A_{model_id.replace('/', '__')}_norm{int(normalized)}"
    shutil.rmtree(save_dir, ignore_errors=True)
    tok.save_pretrained(save_dir)

    reloaded = AutoTokenizer.from_pretrained(save_dir)
    after_reload = measure(reloaded, lines)
    file_ids = raw_file_ids(save_dir / "tokenizer.json", lines)

    return {
        "normalized": normalized,
        "tokenizer_class_reloaded": type(reloaded).__name__,
        "conjuncts_requested": len(conjuncts),
        "conjuncts_already_in_vocab": already_in_vocab,
        "tokens_added": n_added,
        "len_before": orig_len,
        "len_after_reload": len(reloaded),
        "new_ids_min": new_ids[0] if new_ids else None,
        "new_ids_max": new_ids[-1] if new_ids else None,
        "new_ids_contiguous_after_old_vocab": new_ids == list(range(orig_len, orig_len + len(new_ids))),
        "special_ids_unchanged": special_token_ids(reloaded) == orig_special,
        "chat_template_unchanged": reloaded.chat_template == orig_template,
        "ids_in_memory_equal_reloaded": in_memory["_ids"] == after_reload["_ids"],
        "first_line_differing_after_reload": first_diff(in_memory["_ids"], after_reload["_ids"]),
        "ids_raw_tokenizer_json_equal_reloaded": file_ids == after_reload["_ids"],
        "in_memory": strip_ids(in_memory),
        "after_reload": strip_ids(after_reload),
        "probes_after_reload": probe_table(reloaded),
    }


# --------------------------------------------------------------------- experiment B


def widen_letters(pattern: str) -> str:
    r"""Treat combining marks (\p{M}, e.g. hasanta and vowel signs) as letters."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(pattern):
        if pattern.startswith(r"\p{L}", i):
            out.append(r"\p{L}\p{M}" if depth else r"[\p{L}\p{M}]")
            i += 5
            continue
        ch = pattern[i]
        if ch == "\\":
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
        out.append(ch)
        i += 1
    return "".join(out)


def edit_pre_tokenizer(node: Any) -> int:
    """Rewrite every Split regex in the pre-tokenizer tree. Returns how many were changed."""
    changed = 0
    if isinstance(node, dict):
        pattern = node.get("pattern")
        if node.get("type") == "Split" and isinstance(pattern, dict) and "Regex" in pattern:
            new = widen_letters(pattern["Regex"])
            if new != pattern["Regex"]:
                pattern["Regex"] = new
                changed += 1
        for value in node.values():
            changed += edit_pre_tokenizer(value)
    elif isinstance(node, list):
        for value in node:
            changed += edit_pre_tokenizer(value)
    return changed


def describe(tok: PreTrainedTokenizerBase) -> dict[str, Any]:
    backend = tok.backend_tokenizer
    serial = json.loads(backend.to_str())
    chunks = [c for c, _ in backend.pre_tokenizer.pre_tokenize_str("ক্ষমা")] if backend.pre_tokenizer else []
    normalized = backend.normalizer.normalize_str(f"ক{ZWNJ}ষ") if backend.normalizer else f"ক{ZWNJ}ষ"
    return {
        "class": type(tok).__name__,
        "normalizer": serial.get("normalizer"),
        "pre_tokenizer_chunks_for_ক্ষমা": chunks,
        "zwnj_removed": ZWNJ not in normalized,
        "pieces_for_ক্ষমা": piece_strings(tok, list(tok("ক্ষমা", add_special_tokens=False)["input_ids"])),
    }


def experiment_b(model_id: str, work: Path) -> dict[str, Any]:
    save_dir = work / f"B_{model_id.replace('/', '__')}"
    shutil.rmtree(save_dir, ignore_errors=True)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(save_dir)

    path = save_dir / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    original_normalizer = data.get("normalizer")
    n_split_edits = edit_pre_tokenizer(data.get("pre_tokenizer"))
    zwnj_step = {"type": "Replace", "pattern": {"String": ZWNJ}, "content": ""}
    steps = [original_normalizer] if original_normalizer else []
    data["normalizer"] = {"type": "Sequence", "normalizers": [*steps, zwnj_step]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    raw = Tokenizer.from_file(str(path))
    raw_chunks = [c for c, _ in raw.pre_tokenizer.pre_tokenize_str("ক্ষমা")] if raw.pre_tokenizer else []
    raw_norm = raw.normalizer.normalize_str(f"ক{ZWNJ}ষ") if raw.normalizer else ""

    loaders: dict[str, Any] = {}
    loaders["AutoTokenizer"] = describe(AutoTokenizer.from_pretrained(save_dir))
    try:
        from transformers import PreTrainedTokenizerFast

        loaders["PreTrainedTokenizerFast"] = describe(PreTrainedTokenizerFast.from_pretrained(save_dir))
    except Exception as exc:  # noqa: BLE001 - report, do not hide
        loaders["PreTrainedTokenizerFast"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        from transformers import PreTrainedTokenizerFast as Fast

        loaders["PreTrainedTokenizerFast(tokenizer_file=...)"] = describe(
            Fast(tokenizer_file=str(path), **_specials(save_dir))  # type: ignore[no-untyped-call]
        )
    except Exception as exc:  # noqa: BLE001
        loaders["PreTrainedTokenizerFast(tokenizer_file=...)"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Workaround candidate: point tokenizer_config.json at the generic fast class so
    # AutoTokenizer stops rebuilding the normalizer and pre-tokenizer.
    generic_dir = save_dir.with_name(save_dir.name + "_generic_class")
    shutil.rmtree(generic_dir, ignore_errors=True)
    shutil.copytree(save_dir, generic_dir)
    cfg_path = generic_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    original = AutoTokenizer.from_pretrained(model_id)
    generic = AutoTokenizer.from_pretrained(generic_dir)
    chat = [{"role": "user", "content": "নমস্কার, কেমন আছেন?"}]
    loaders["AutoTokenizer + tokenizer_class=PreTrainedTokenizerFast"] = {
        **describe(generic),
        "special_ids_unchanged": special_token_ids(generic) == special_token_ids(original),
        "chat_template_unchanged": generic.chat_template == original.chat_template,
        "chat_template_ids_unchanged": generic.apply_chat_template(chat, tokenize=True)
        == original.apply_chat_template(chat, tokenize=True),
    }

    return {
        "split_patterns_edited": n_split_edits,
        "raw_tokenizer_json": {
            "pre_tokenizer_chunks_for_ক্ষমা": raw_chunks,
            "zwnj_removed": ZWNJ not in raw_norm,
        },
        "loaders": loaders,
    }


def _specials(save_dir: Path) -> dict[str, Any]:
    cfg = json.loads((save_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    keys = ["bos_token", "eos_token", "pad_token", "unk_token"]
    return {k: cfg[k] for k in keys if isinstance(cfg.get(k), str)}


# ------------------------------------------------------------------------------ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmarks-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--work-dir", type=Path, default=Path(".prototype_work"))
    parser.add_argument("--output", type=Path, default=Path("phase2_conjunct_prototype.json"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()

    lines = load_lines(args.benchmarks_dir)
    all_text = "\n".join(line for rows in lines.values() for line in rows)
    conjuncts = sorted({all_text[s:e] for s, e in conjunct_spans(all_text)}, key=lambda c: (-len(c), c))
    args.work_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "versions": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
        "benchmarks_nfc": all(unicodedata.is_normalized("NFC", t) for t in all_text.splitlines()),
        "distinct_conjuncts": len(conjuncts),
        "conjunct_occurrences": len(conjunct_spans(all_text)),
        "conjunct_list": conjuncts,
        "skipped_models": {"meta-llama/Meta-Llama-3-8B": "Not run: no HF_TOKEN (Hasan chose Qwen only)."},
        "models": {},
    }
    for model_id in args.models:
        base = AutoTokenizer.from_pretrained(model_id)
        report["models"][model_id] = {
            "tokenizer_class": type(base).__name__,
            "baseline": strip_ids(measure(base, lines)),
            "baseline_probes": probe_table(base),
            "A_added_tokens_normalized_true": experiment_a(model_id, lines, conjuncts, args.work_dir, True),
            "A_added_tokens_normalized_false": experiment_a(model_id, lines, conjuncts, args.work_dir, False),
            "B_tokenizer_json_edits": experiment_b(model_id, args.work_dir),
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
