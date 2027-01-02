# Phase 2 conjunct prototype: plan (awaiting approval)

Author: Claude, 2027-01-02. Status: **approved by Hasan on 2027-01-02 (Qwen only). Results: [phase2-conjunct-findings.md](phase2-conjunct-findings.md).**

## Goal
Test, with real tokenizers, the two High findings in [`reviews/phase1.md`](../../reviews/phase1.md) before the Phase 2 design is fixed:

1. **Finding 1.** Qwen and Llama-3 cut every conjunct before merges run (`ক্ষ` becomes `ক` + `্ষ`). Does adding conjuncts as **added tokens** (strings matched whole, before that cut) fix this, and does it survive save and reload?
2. **Finding 2.** Does Qwen's tokenizer class throw away changes saved in `tokenizer.json` (normalizer and pre-tokenizer) when reloaded with `AutoTokenizer`?

This is a throwaway experiment. It does not touch `src/`, `tests/` or the CLI, and it is not the Phase 2 miner or merger.

## Scope
- **Models:** `Qwen/Qwen2.5-1.5B` (the Phase 1 baseline, no login needed) and `Qwen/Qwen3-1.7B` (same family, newer). `meta-llama/Meta-Llama-3-8B` only if an `HF_TOKEN` with Llama access is available. Gemma is out of scope (it uses a different file format, handled separately in Phase 2).
- **Only tokenizer files are downloaded** (a few MB). No model weights, no `torch`.
- **Library versions:** `transformers` 5.27.1 (the version in your `.venv`) and 5.20.2 (the version the review used), with the matching `tokenizers`.
- **Text:** the three files in `benchmarks/`. Conjuncts are found with the profiler's own cluster rule, plus ৎ as a last member (review finding 7).

## Experiment A: conjuncts as added tokens (finding 1)
For each model:
1. Load the original tokenizer. Record vocab size, every special token and its ID, and `chat_template`.
2. Collect every distinct conjunct in the benchmarks (for example `ক্ষ`, `ন্ত্র`, `র্ব`).
3. Add them with `tokenizer.add_tokens(..., special_tokens=False)`. Try both `normalized=True` and `normalized=False` (whether the string is matched before or after the NFC cleanup step).
4. Encode every benchmark line in memory. Then `save_pretrained`, reload with `AutoTokenizer.from_pretrained`, and encode again.
5. Also reload the saved `tokenizer.json` directly with `tokenizers.Tokenizer.from_file`, to see whether the file alone carries the change.

Checks, token by token:
- In-memory IDs equal reloaded IDs for every line (no drift after save and reload).
- `decode(encode(line)) == line` for every line (nothing lost or changed).
- Every conjunct occurrence is exactly one token (CIR, the Conjunct Integrity Rate, becomes 100%).
- Old special token IDs and `chat_template` are bit-for-bit unchanged; new IDs come after the old vocab.
- Side effects, measured and shown with examples:
  - **Spaces.** An added token cuts the text around it, so the space before a word may become its own token. `" ক্ষমা"` might go from 3 tokens to 4 instead of fewer.
  - **Overlaps.** `লক্ষ্য` contains both `ক্ষ` and `ক্ষ্য`. Which one wins.
  - **Fertility** (tokens per word) before and after. Added tokens could raise it even while CIR goes up.

## Experiment B: do `tokenizer.json` edits survive reload? (finding 2)
For Qwen (and Llama-3 if available):
1. Edit the saved `tokenizer.json`: (a) change the pre-tokenizer pattern so Bengali marks stay with their letter, (b) add a Bengali normalizer step (for example removing ZWNJ).
2. Reload with `AutoTokenizer`, with `Qwen2TokenizerFast`/`PreTrainedTokenizerFast` directly, and with `tokenizers.Tokenizer.from_file`.
3. Report, per loader and version, whether each edit is kept or silently replaced, with the encoding of `ক্ষমা` as the visible example.

This tells us whether Phase 2 can put its text cleanup inside the saved tokenizer (the "zero train/serve drift" goal) or needs a different route.

## Outputs
- `notebooks/phase2_conjunct_prototype.py`: one script that runs A and B and writes a JSON result file. Checked with `ruff` and `mypy`, even though it sits outside `src/`.
- `docs/antigravity/phase2-conjunct-findings.md`: a short findings note with what was measured (separating measured results from guesses), the versions used, and a recommendation for the Phase 2 design.
- Nothing is committed to git. You decide what to keep.

## Where it runs and what it needs
- I will run it in my cloud workspace. It needs access to `huggingface.co` to download tokenizer files; you will get a card to allow that.
- Llama-3 is gated. If you want it included, an `HF_TOKEN` with Llama-3 access is needed in the environment settings. Without it, Llama-3 is listed as skipped and the note says so.

## Not in this prototype
Subword mining, the normalizer module, Gemma's `.model` file, embeddings, and any change to the Phase 1 code or open findings 3 to 8.
