# Phase 2 conjunct prototype: findings

Claude, 2027-01-02. Plan: [`phase2-conjunct-prototype-plan.md`](phase2-conjunct-prototype-plan.md) (approved, Qwen only). Script: [`notebooks/phase2_conjunct_prototype.py`](../../notebooks/phase2_conjunct_prototype.py). Raw results: `phase2_conjunct_prototype_tf5.27.1.json` and `..._tf5.20.2.json` (in this folder).

## Short answer
- **Finding 1 (conjuncts cut):** adding conjuncts as *added tokens* (whole strings matched before the pre-tokenizer cuts the text) works, and it **survives save and reload token for token**. CIR went from 0% to 100% on the benchmarks. It only helps strings that are on the list, and vowel signs stay cut.
- **Finding 2 (edits discarded): confirmed.** `AutoTokenizer` loads Qwen as `Qwen2Tokenizer`, which silently replaces our edited normalizer and pre-tokenizer. A one-line change in `tokenizer_config.json` (`"tokenizer_class": "PreTrainedTokenizerFast"`) keeps the edits, with special tokens and chat template unchanged.

## What was run
- Models: `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen3-1.7B` (tokenizer files only, no weights, no `torch`). Llama-3 skipped: no `HF_TOKEN`.
- Libraries: `transformers` 5.27.1 (your `.venv`) and 5.20.2, both with `tokenizers` 0.23.3. Linux, Python 3.13, cloud workspace.
- Text: the three benchmark files (502 words, 265 conjuncts, 99 distinct). They are already NFC. Conjunct rule: the profiler's, plus ৎ as a last member.
- **Every number below was identical for both models and both library versions.**

## Experiment A: conjuncts as added tokens (measured)
Added all 99 conjuncts with `tokenizer.add_tokens(...)`, saved, reloaded with `AutoTokenizer`.

| | Before | After reload |
|---|---|---|
| Tokens (all 3 files) | 3,886 | 3,318 (-14.6%) |
| Tokens per word | 7.74 | 6.61 |
| Conjuncts kept whole (CIR) | 0 of 265 (0%) | 265 of 265 (100%) |
| Lines where `decode(encode(x)) != x` | 0 | 0 |

Safety checks, all passed:
- In-memory IDs equal reloaded IDs on every line. The saved `tokenizer.json` alone (loaded with `tokenizers.Tokenizer.from_file`) gives the same IDs too.
- New IDs sit right after the old ones: 151665 to 151763 (Qwen2.5), 151669 to 151767 (Qwen3).
- Special token IDs and `chat_template` are unchanged.
- `normalized=True` and `normalized=False` gave the same result. That is expected here because the text is already NFC; it is untested on un-normalized text.

Side effects, with examples (pieces shown decoded; `�` is half of a broken Bengali character):

| Input | Before | After |
|---|---|---|
| `ক্ষমা` | `ক` `্�` `�` `ম` `া` | `ক্ষ` `ম` `া` |
| ` ক্ষমা` (leading space) | ` �` `�` `্�` `�` `ম` `া` | ` ` `ক্ষ` `ম` `া` |
| `সূক্ষ্ম` | 8 pieces | `স` `�` `�` `ক্ষ্ম` |
| `লক্ষ্য` (ক্ষ্য not on the list) | 6 pieces | `ল` `ক্ষ` `্�` `�` |
| `রাষ্ট্র` (ষ্ট্র not on the list) | 7 pieces | `র` `া` `ষ্ট` `্�` `�` |

1. **Only listed strings benefit.** `লক্ষ্য` still breaks after `ক্ষ` because the 3-letter `ক্ষ্য` was not in the benchmarks. The list must come from a large corpus, never from the benchmarks.
2. **The longest listed match wins.** `সূক্ষ্ম` used `ক্ষ্ম`, not `ক্ষ`.
3. **Vowel signs are still cut.** `ম` `া` stay separate, so tokens per word only fell to 6.61. Added tokens are matched as plain strings, so the miner could also add whole syllables or words (for example `ক্ষমা`). That is my inference; not tested.
4. **A space can become its own token.** When a word starts with an added token, the space before it is split off (47 times in the benchmarks). ` ক্ষমা` still went from 6 pieces to 4. Adding space-prefixed versions (` ক্ষ`) might avoid this; not tested.

## Experiment B: do `tokenizer.json` edits survive? (measured)
Edited the saved `tokenizer.json`: (a) the split pattern treats marks (`\p{M}`, e.g. hasanta and vowel signs) as letters, (b) a normalizer step that deletes ZWNJ. Checked with `ক্ষমা` and `ক` + ZWNJ + `ষ`.

| Loader | Class loaded | Pattern edit kept | ZWNJ step kept |
|---|---|---|---|
| `AutoTokenizer` (default) | `Qwen2Tokenizer` | **No** (`ক` / `্ষম` / `া`) | **No** |
| `PreTrainedTokenizerFast.from_pretrained` | `TokenizersBackend` | Yes (one chunk) | Yes |
| `AutoTokenizer` after setting `"tokenizer_class": "PreTrainedTokenizerFast"` | `TokenizersBackend` | Yes | Yes |

With the class changed, special token IDs, `chat_template` and the IDs of a rendered Bengali chat message were unchanged.

Also measured: the pattern edit alone does not change the output. `ক্ষমা` becomes one chunk but still encodes as the same 5 pieces, because Qwen has no merges for Bengali conjuncts. The pattern route needs new merges as well.

## Recommendation for the Phase 2 plan
1. **Use added tokens for Bengali pieces** in the Qwen (byte-level BPE) merger, mined from a real corpus and including 3-letter clusters and common syllables. Keep the token-for-token reload check as a Phase 2 test.
2. **Do not change Qwen's pre-tokenizer pattern.** It needs new merges too, changes how the model splits existing text, and is dropped by the default loader.
3. **Put Bengali normalization in the saved tokenizer only together with `"tokenizer_class": "PreTrainedTokenizerFast"`** in `tokenizer_config.json`, and test that reload in Phase 2. Also keep a Python normalizer as the source of truth, since other tools may load the files their own way.
4. **For Phase 3:** both Qwen models have 151,936 embedding rows (their `config.json` `vocab_size`) for 151,665 or 151,669 tokens, so the first 267 to 271 new IDs fit without resizing. Those rows are untrained padding and still need initializing. Both have `tie_word_embeddings: true`.

## Not tested (assumptions or open)
- Llama-3 (gated). Its loader class and pattern may behave differently; rerun the script with `HF_TOKEN` and `--models meta-llama/Meta-Llama-3-8B`.
- Whether vLLM, llama.cpp conversion, or `transformers` 4.x honor the class change or added tokens the same way.
- Speed with several thousand added tokens.
- Un-normalized input (decomposed nukta forms) and the `normalized` flag.
- Effect of the class change on tokenizer options that `Qwen2Tokenizer` sets in code (for example `add_prefix_space`). Only the checks above were compared.

## Checks run on the script
In the cloud workspace with the repo's settings (line length 100, `mypy` strict):
- `ruff check notebooks/phase2_conjunct_prototype.py`: All checks passed.
- `mypy --strict --ignore-missing-imports notebooks/phase2_conjunct_prototype.py`: no issues.
- The script is not part of `src/` or `pytest`, and it needs internet, so it is not a test. To rerun on your machine: `.\.venv\Scripts\python.exe notebooks\phase2_conjunct_prototype.py --benchmarks-dir benchmarks --work-dir .prototype_work --output phase2_conjunct_prototype.json` (writes about 90 MB of tokenizer copies into `.prototype_work`).
