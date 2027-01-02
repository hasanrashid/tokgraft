# Phase 2 prompt review

Claude, 2027-01-02. Review of [`prompts/phase_2_prompt_as_code_instructions.md`](../prompts/phase_2_prompt_as_code_instructions.md) before any code was written, as AGENTS.md section 1 asks.

**Status: all findings below are closed as "fixed in the prompt".** Hasan approved B1, B2/B3 and B5 on 2027-01-02 and chose Sangraha (option A) for the corpus. Every decision is now in the prompt, inline as "Approved change" notes and collected in its new section 7. The code will be written by Gemini from the prompt.

Line numbers below (`L…`) refer to the prompt as Hasan first saved it, before the approved notes were added; the same text is still there, a few lines lower. Evidence: [`phase2-conjunct-findings.md`](../docs/antigravity/phase2-conjunct-findings.md) and checks run in Hasan's `.venv` (`transformers` 5.27.1, `tokenizers` 0.23.3).

A draft of the normalizer, miner and Byte-Level merger (with passing normalizer tests) is kept on the local branch `claude/phase2-draft-code` as a reference only. It is not pushed. The measured notes in prompt section 7 (B3, B5, B7, C2, C4) come from running it.

---

## 1. What's solid in the prompt
- Full schemas with bounds ([L54-L86](../prompts/phase_2_prompt_as_code_instructions.md#L54-L86)), including `before_audit` / `after_audit` so the improvement is recorded.
- Never shift existing IDs or `added_tokens` ([L124](../prompts/phase_2_prompt_as_code_instructions.md#L124)).
- Reload through `AutoTokenizer` after saving ([L128](../prompts/phase_2_prompt_as_code_instructions.md#L128)).
- Gemma: edit the `ModelProto` **and** regenerate `tokenizer.json` so both loaders agree ([L134](../prompts/phase_2_prompt_as_code_instructions.md#L134)).
- An unreachable-token audit and a parity test between the Python and HF normalizers ([L99](../prompts/phase_2_prompt_as_code_instructions.md#L99), [L141](../prompts/phase_2_prompt_as_code_instructions.md#L141)).
- `sentencepiece_model_pb2` is importable in your `.venv` (checked).

---

## 2. Blocking / high impact

### B1. NFC splits nukta letters; it does not join them ([L90](../prompts/phase_2_prompt_as_code_instructions.md#L90), test at [L164](../prompts/phase_2_prompt_as_code_instructions.md#L164)) — **fixed in prompt**
`য়` (U+09DF), `ড়` (U+09DC) and `ঢ়` (U+09DD) are Unicode "composition exclusions" (letters that NFC always stores as two characters). Checked in your `.venv`, with both Python and the `tokenizers` NFC step:

| Input | Prompt expects | NFC actually gives |
|---|---|---|
| `য` + `়` | `য়` (U+09DF, one character) | `য` + `়` (U+09AF U+09BC) |
| `য়` (U+09DF) | unchanged | `য` + `়` |

So the test "verify NFC nukta consolidation (`য়`)" would fail. The two-part vowel part is correct (`ে` + `া` becomes `ো`).

Joining them with an extra step after NFC does not work either: Qwen's own `tokenizer.json` already runs NFC, which would split them again, so the mined token and the live input would differ.

**Proposal:** keep the NFC (two-character) form as the canonical form everywhere, and change the test to check that both typings end up identical. Every mined token uses that form.

### B2. `continued_bpe` cannot join conjuncts in Qwen or Llama-3 ([L110-L113](../prompts/phase_2_prompt_as_code_instructions.md#L110-L113), [L125](../prompts/phase_2_prompt_as_code_instructions.md#L125)) — **fixed in prompt**
The prompt recommends it for Byte-Level BPE. But their pre-tokenizer (the step that cuts text into chunks before merges run) cuts at the hasanta (`্`) first. Measured: 265 of 265 benchmark conjuncts cut. A merge can only join pieces inside one chunk.
- Example: `ক্ষমা` is cut into `ক` / `্ষম` / `া`. A new merge `ক` + `্ষ` never sees both halves, so a new token `ক্ষ` is **unreachable**. The audit would fail, or the miner must drop every conjunct.
- The prototype measured that changing the split pattern alone changes nothing; it also changes how the model reads existing text.

**Proposal:** build both strategies as written. But for Byte-Level BPE, `direct_add` stores tokens as **added tokens** (whole strings matched before the cut). The prototype showed this keeps 265 of 265 conjuncts whole and survives save and reload. Make `direct_add` the default `mine` strategy for Byte-Level models, and keep `continued_bpe` as the comparison (it can only add pieces inside one chunk, such as `্ষম`). The smoke test runs both, so the report shows the difference in numbers.

### B3. `direct_add` tokens put in `model.vocab` can never be produced ([L123-L126](../prompts/phase_2_prompt_as_code_instructions.md#L123-L126)) — **fixed in prompt**
In BPE a vocab entry is reached only through a merge chain. A token appended to `model.vocab` with no merges is never output.
- Example: append `ক্ষমা` to `model.vocab` with no merge; `encode("ক্ষমা")` still returns the old 5 pieces.

**Proposal:** `direct_add` writes to `added_tokens` (raw Unicode, `special=False`, `normalized=True`), not to `model.vocab`. Only `continued_bpe` writes shifted byte-level strings into `model.vocab` and `model.merges`, as the prompt says.

### B4. Qwen's default loader throws away the injected normalizer ([L127-L128](../prompts/phase_2_prompt_as_code_instructions.md#L127-L128)) — **fixed in prompt**
`AutoTokenizer` loads Qwen as `Qwen2Tokenizer`, which rebuilds its normalizer from code. Measured: a ZWNJ-removal step saved in `tokenizer.json` was silently dropped, yet loading still "works cleanly", so the check at L128 would not notice.
- Example: `ক` + ZWNJ + `ষ` still contains the ZWNJ after reload.

**Proposal:** the merger also sets `"tokenizer_class": "PreTrainedTokenizerFast"` in `tokenizer_config.json` (measured to keep the edits, with special tokens and chat template unchanged). The reload check compares the reloaded normalizer's output and token IDs with the in-memory ones, line by line, not just "loads without error".

### B5. The visual-order fix cannot be copied exactly into the HF normalizer ([L96](../prompts/phase_2_prompt_as_code_instructions.md#L96) vs [L98](../prompts/phase_2_prompt_as_code_instructions.md#L98)) — **fixed in prompt**
Moving a vowel sign after a cluster needs "put group 2 before group 1". Checked in your `.venv`: the `tokenizers` `Replace` step does **not** fill in `$1`/`$2`; `Replace("(a)(b)", "$2$1")` on `xab` gives the literal text `x$2$1`. Lookbehind does work.
- So the HF side can only do it with one literal rule per pair: `িক` to `কি`, `েক` to `কে`, and so on. That is about 3 signs times about 40 consonants, so roughly 120 rules for single consonants. Conjunct clusters (`েক্ষ` to `ক্ষে`) would need thousands of rules.

**Proposal:** `normalize_bengali()` fixes single consonants and clusters. `build_hf_normalizer()` gets generated literal rules for single consonants only. The parity test covers single consonants; cluster cases are listed as known drift in the report. Alternative: make the whole fix mining-only.

### B6. The smoke test mines from the benchmarks and then scores on them ([L182-L188](../prompts/phase_2_prompt_as_code_instructions.md#L182-L188)) — **fixed in prompt** (corpus: Sangraha, download not yet approved)
The Phase 1 review says never to mine from these files ([review](phase1.md#L59)). Mining 500 tokens from 500 words and scoring on the same words will show a large drop in fertility that says nothing about real text.

**Proposal:** keep this run as a smoke test only (it proves the pipeline runs), and say so in the walkthrough. Add a second run with a separate corpus for real numbers, scored on the benchmarks. **Decided:** Sangraha, option A.

---

## 3. Medium

- **M1 (fixed in prompt, narrowed: only characters the tokenizer still splits, see prompt §7 C4). 0.0% byte fallback is not guaranteed** ([L188](../prompts/phase_2_prompt_as_code_instructions.md#L188)). Mined pieces only cover strings in the corpus. A rare letter like `ঌ` (U+098C) still breaks into bytes in Qwen. **Proposal:** `merge` always adds every assigned Bengali character (about 93) as a single-character token, counted separately from `--num-tokens`.
- **M2 (fixed in prompt). SentencePiece pieces also need a chain** ([L133](../prompts/phase_2_prompt_as_code_instructions.md#L133)). Gemma's model type is BPE. A new piece `ক্ষমা` is only produced if it can be built by merging two pieces that are themselves reachable. **Proposal:** the miner adds the missing intermediate pieces, in order, and the unreachable audit runs for Gemma too. Gemma is gated, so real runs need `HF_TOKEN`; tests use a tiny `ModelProto`.
- **M3 (fixed in prompt). Unreachable test is too loose** ([L141](../prompts/phase_2_prompt_as_code_instructions.md#L141)). "ID appears in its own encoding" passes for `[id_of_space, id]`. **Proposal:** reachable means the encoding equals exactly `[id]`; allow a single leading space piece for SentencePiece.
- **M4 (open, follow-up after Phase 2). Leading spaces split off.** An added token at the start of a word splits the space before it into its own token (measured 47 times in the benchmarks). Recorded in the report; space-prefixed variants are a follow-up, not in this phase.
- **M5 (fixed in prompt §7 E2). Phase 3 size.** Qwen has 151,936 embedding rows, so only the first 267 to 271 new IDs fit without resizing. `MergeReport` will include that count as a note in the walkthrough; no schema change.

- **M6 (fixed in prompt §7 B5), found while drafting. Added tokens can cut a conjunct in context.** They are matched leftmost-first on raw text. Example: an added `লক` matches the start of `লক্ষ্য`, leaving `্ষ্য`, so the conjunct `ক্ষ` is cut. Fix: test candidates with the real tokenizer and drop those that often start after a hasanta or end before a mark.
- **M7 (fixed in prompt §7 B3), found while drafting. A character BPE alone misses bare conjuncts.** Mined from the benchmarks, it produced `প্রযুক্তি`, `হয়েছে`, `বে`, but no `ক্ষ`, so `ক্ষমা` stayed at 5 pieces. Fix: always seed the pool with conjunct clusters and syllables.

## 4. Minor
- `MinedToken.score` mixes frequency and rank. Fixed in prompt §7 B6: store estimated tokens saved for `direct_add` and merge rank for `continued_bpe`, and say so in the docstring.
- `ত্‍` (ta + hasanta + ZWJ) to `ৎ` runs before the ZWJ stripping, so the order of steps matters. Tested.
- ZWJ rule: keep ZWJ only in `র` + ZWJ + `্` + `য`; checked that a lookbehind rule does this in `tokenizers`.

---

## 5. Build order (for whoever writes the code)
1. Schemas ([prompt §4A](../prompts/phase_2_prompt_as_code_instructions.md#L54-L86)), plus tests.
2. Normalizer and HF normalizer with the parity test (B1, B5).
3. Miner, both strategies (B2, M2).
4. Byte-Level merger (B3, B4, M1), then SentencePiece merger.
5. Validator (M3) and before/after profiling with Phase 1's `profile_model`.
6. CLI `mine` and `merge`, with `CliRunner` smoke tests.
7. The four checks in CLAUDE.md section 7, the benchmark smoke test, and a real-corpus run. Write `docs/antigravity/phase2-walkthrough.md` with outputs and every deviation.

All tests stay offline with tiny tokenizers built inside the tests. No `torch`.

