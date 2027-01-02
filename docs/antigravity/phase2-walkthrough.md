# Phase 2 walkthrough: normalizer, miner and safe merger

Written by Claude, who implemented Phase 2 after Gemini's quota ran out. Spec: [`prompts/phase_2_prompt_as_code_instructions.md`](../../prompts/phase_2_prompt_as_code_instructions.md), section 7 holds the approved decisions. Review of the prompt: [`reviews/phase2-prompt.md`](../../reviews/phase2-prompt.md).

## What was built

| File | What it does |
|---|---|
| `src/tokgraft/normalizer/bengali.py` | `normalize_bengali()` and `build_hf_normalizer()`: the same cleanup rules in Python and inside the saved `tokenizer.json` |
| `src/tokgraft/miner/engine.py` | `mine_bengali_vocab()`: `direct_add` (whole pieces as added tokens) and `continued_bpe` (new merges) for Byte-Level BPE and SentencePiece |
| `src/tokgraft/surgery/byte_level.py` | Merger for Qwen / Llama-3 (`tokenizer.json`) |
| `src/tokgraft/surgery/sentencepiece.py` | Merger for Gemma (`tokenizer.model` ModelProto plus `tokenizer.json`) |
| `src/tokgraft/surgery/validator.py` | Safety checks: special-token IDs, chat template, round trip and reload, unreachable tokens, Bengali byte fallback, `.model`/`.json` agreement |
| `src/tokgraft/surgery/__init__.py` | `merge_vocabulary()`: runs the merger, the checks and the before/after audit |
| `src/tokgraft/cli.py` | `tokgraft mine` and `tokgraft merge` |
| `src/tokgraft/schemas.py` | `MiningStrategy`, `MinedToken`, `MinedVocabulary`, `SafetyCheckResult`, `MergeReport` |
| `tests/` | `phase2_fixtures.py` builds tiny offline tokenizers (Qwen-like, Gemma-like, WordPiece); `test_normalizer.py`, `test_miner.py`, `test_surgery.py` |

Example of the whole flow, checked on the `direct_add` output below (text encoded with a leading space, as in running text):

| Word | Base Qwen2.5 | After `direct_add` |
|---|---|---|
| ` ক্ষমা` | 6 pieces, 4 of them half-characters | 4: ` ` `ক্ষ` `ম` `া` |
| ` শিক্ষা` | 7 pieces, 6 of them half-characters | 2: ` ` `শিক্ষা` |

## Definition of Done checks (run 2027-01-02, Windows, `.venv`)

```powershell
.\.venv\Scripts\ruff.exe check src tests
```
```
All checks passed!
```

```powershell
.\.venv\Scripts\mypy.exe src tests
```
```
Success: no issues found in 22 source files
```

```powershell
.\.venv\Scripts\pytest.exe -v
```
```
207 passed, 1 skipped
SKIPPED [1] tests\test_surgery.py:127: continued_bpe merges cannot cross the hasanta cut
```
The skip is expected: Qwen's pre-tokenizer cuts words at the hasanta, so `continued_bpe` cannot form conjuncts and its CIR does not improve (see C below).

```powershell
.\.venv\Scripts\tokgraft.exe profile --benchmarks-dir benchmarks --output phase1_audit.json
```
Exit 0. Qwen: fertility 7.81, Bengali byte fallback 61.66%, CIR 0%. BanglaBERT: fertility 1.35, CIR 97.74%. (The regenerated `phase1_audit.json` was not committed.)

### Phase 2 smoke runs on Qwen/Qwen2.5-1.5B

Mined from `benchmarks/` and measured on the same `benchmarks/`, so these numbers show the pipeline works; they are **not** a fair quality score. The real mining corpus (Sangraha) is not downloaded yet.

```powershell
.\.venv\Scripts\tokgraft.exe mine --base-model Qwen/Qwen2.5-1.5B --corpus benchmarks --num-tokens 500 --strategy direct_add --output artifacts/phase2_mined_direct_add.json
.\.venv\Scripts\tokgraft.exe merge --base-model Qwen/Qwen2.5-1.5B --mined artifacts/phase2_mined_direct_add.json --output-dir artifacts/qwen_bn_tok_direct_add --verify-benchmarks benchmarks
```
Same commands with `continued_bpe`.

| | Base | `direct_add` | `continued_bpe` |
|---|---|---|---|
| Mined pieces (500 asked) | | 232 | 228 (42 already in vocab) |
| Fertility (pieces per word) | 7.81 | 4.58 | 4.32 |
| Bytes per token | 2.55 | 4.35 | 4.61 |
| Byte fallback (all text) | 67.19% | 0.00% | 1.84% |
| Bengali byte fallback | 61.66% | 0.00% | 1.12% |
| CIR (conjuncts kept whole) | 0.00% | 70.19% | 0.00% |
| Safety checks | | all PASS | all PASS |
| Vocab size | 151,665 | 151,992 (+327) | 151,929 (+264) |
| Single characters added as fallback guard | | 95 | 36 |

Top mined pieces:
- `direct_add`: `য়`, `য়া`, `প্রযুক্তি`, `ব্যবস্থাপনা`, `বে`, `স্বাধীনতা`, `হয়েছে`, `শিক্ষা`.
- `continued_bpe`: `়`, `ু`, `্র`, `ের`, ` ব`, `্য`, `ার`.

So `direct_add` stays the default: it is the only strategy that keeps conjuncts whole (CIR 0% → 70%), at slightly higher fertility.

## Deviations from the prompt

1. **Fallback characters (C4) changed after measuring.** The draft rule said "add only characters the tokenizer still splits". For `direct_add` that left 13.7–24% Bengali fallback, because single letters between mined pieces stayed as bytes. `direct_add` now adds every NFC Bengali character plus ZWJ and ZWNJ; `continued_bpe` keeps the narrow rule. The prompt's C4 is updated.
   - Example: the ZWJ in `র‍্য` was the last source of fallback (2 half-character tokens in `literary.txt`) until ZWJ/ZWNJ were added.
2. **Existing added tokens go into `model.vocab` before new merges (C3).** Without it, Qwen's `<|endoftext|>` moved from 151643 to 151871. A regression test covers this.
3. **Unreachable check for pieces that start with a vowel sign** tests them after several carrier consonants (`ক`, `ম`, `স`, `ল`, `ঝ`, `ঞ`). With only `ক`, the `direct_add` run reported 6 false failures (`া`, `ী`, `ু`, `ৃ`, `ে`, ...) because the mined syllable `কে` swallows `ক` + `ে`.
4. **SentencePiece:** merges for every split of each new piece, `USER_DEFINED` placeholders for added tokens beyond the proto, and `.model`/`.json` agreement compared only where the base files already agree. Added to prompt D3–D5.
5. **Extra fields:** `SafetyCheckResult.details` and `MergeReport.notes` (approved as E1). `surgery/__init__.py` holds the `merge_vocabulary()` entry point the CLI calls.
6. **New dependency:** `jinja2` (the chat-template check renders the template).
7. **Known risk kept (A5):** removing a ZWNJ next to a hasanta turns an intentionally visible hasanta `ক্‌ষ` into the ligature `ক্ষ`.
8. **Not tested with real Llama-3 or Gemma files.** Both are gated (need `HF_TOKEN`). Gemma is covered by a tiny SentencePiece BPE model built in the tests; Llama-3 shares the Byte-Level BPE code path with Qwen.
9. **No real mining run yet.** Sangraha (`verified/ben/data-0.parquet`, about 392 MB, needs `pyarrow`) is waiting for Hasan's OK to download.
10. **Embedding rows:** Qwen2.5 has 151,936 embedding rows, so only the first 271 new IDs fit. The `direct_add` run adds 327, so Phase 3 must resize the embeddings. The report notes this.

## Real mining run on Sangraha (2027-01-02)

Hasan approved the download. Corpus: `verified/ben/data-0.parquet` from `ai4bharat/sangraha` (391,867,808 bytes, 149,797 documents, about 1,010 MB of text). Every 20th document was taken until 50 MB, giving `data/sangraha_bn_50mb.txt` (7,280 documents, 71,236 lines). `data/` is git-ignored. `pyarrow` was installed into `.venv` for this step only; it is not a tokgraft dependency.

The pieces were mined from Sangraha and scored on `benchmarks/`, so unlike the smoke run above, the scoring text was not used for mining.

```powershell
.\.venv\Scripts\tokgraft.exe mine --base-model Qwen/Qwen2.5-1.5B --corpus data/sangraha_bn_50mb.txt --num-tokens 2000 --strategy direct_add --output artifacts/sangraha_mined_direct_add.json
.\.venv\Scripts\tokgraft.exe merge --base-model Qwen/Qwen2.5-1.5B --mined artifacts/sangraha_mined_direct_add.json --output-dir artifacts/qwen_bn_sangraha_direct_add --verify-benchmarks benchmarks
```
Same commands with `continued_bpe`. Mining took about 24 s (`direct_add`) and 17 s (`continued_bpe`); each merge took about 11 s.

| | Base Qwen2.5 | `direct_add` | `continued_bpe` | BanglaBERT (reference) |
|---|---|---|---|---|
| Pieces mined (2,000 asked) | | 2,000 | 1,928 (302 already in vocab) | |
| Fertility (pieces per word) | 7.81 | 3.77 | 4.06 | 1.35 |
| Bytes per token | 2.55 | 5.29 | 4.91 | 14.75 |
| Bengali byte fallback | 61.66% | 0.00% | 5.70% | 0% |
| CIR (conjuncts kept whole) | 0% | 76.23% | 0% | 97.74% |
| Safety checks | | all PASS | all PASS | |
| Vocab size | 151,665 | 153,760 (+2,095) | 153,612 (+1,947) | |

`direct_add` by slice:

| Slice | Fertility before → after | CIR after |
|---|---|---|
| formal | 8.75 → 3.48 | 90.1% |
| literary | 8.64 → 4.51 | 68.2% |
| colloquial | 6.02 → 3.23 | 73.1% |

Examples with the `direct_add` tokenizer (word encoded with a leading space):

| Word | Base pieces | After | Pieces after |
|---|---|---|---|
| ` স্বাধীনতা` | 11 | 2 | ` ` `স্বাধীনতা` |
| ` করেছিলেন` | 9 | 3 | ` ` `করে` `ছিলেন` |
| ` বাংলাদেশের` | 11 | 4 | ` ` `বাংলাদেশ` `ে` `র` |
| ` ক্ষমা` | 6 | 3 | ` ` `ক্ষম` `া` |

### Findings from this run

1. **The space before each word was its own token.** Base Qwen glues the space to the next piece (` �`), but the mined pieces had no space, so every Bengali word paid one extra token (` করেছিলেন` -> ` ` + `করে` + `ছিলেন`). Fixed in the next section.
2. **`continued_bpe` leaves 5.7% Bengali fallback** because its guard adds only characters that are still split and not inside a new token (19 characters here). `direct_add` stays the default.
3. **Embedding rows:** +2,095 new IDs against room for 271 in Qwen2.5's embedding table, so Phase 3 must resize the embeddings.

## Fix: space-prefixed pieces (approved by Hasan, 2027-01-02)

`direct_add` now also mines pieces that start with a space (` করে`, ` স্বাধীনতা`).

- The miner counts each word twice: after a space, and bare (line start, after `(` or `"`). A space-prefixed candidate's frequency is how often the piece starts a word that follows a space (` করে` counts ` করে`, ` করেন` and ` করেছিলেন`).
- The simulation encodes both forms (` করে` and `করে`) with their own frequencies, so a bare piece is kept only when it still saves tokens after line starts and punctuation.
- Byte-Level BPE: the piece is an added token with the space (` করে`). Checked: `আমি করেছিলেন, করে` -> `আমি` ` করে` `ছিলেন` `,` ` করে`, decodes back exactly, and reloads with the same IDs.
- SentencePiece: ` করে` is stored as the piece `▁করে`. Some SentencePiece models drop a leading space, so the base segmentation and the reachability check use an anchor (`.` + ` করে`).
- New tests: `test_count_word_contexts`, `test_is_space_prefixed_piece`, `test_direct_add_space_joins_the_word`, `test_sentencepiece_stores_space_pieces_with_marker`.

Checks after the fix: ruff passed, mypy found no issues in 22 files, pytest gave 217 passed and 3 skipped (the skips are the `continued_bpe` cases of tests that only apply to `direct_add`), and `tokgraft profile` exited 0.

Same Sangraha run, scored on `benchmarks/`:

| `direct_add` | Base | 2,000 pieces, no space fix | 2,000 pieces, with fix | 4,000 pieces, with fix |
|---|---|---|---|---|
| Fertility (pieces per word) | 7.81 | 3.77 | 3.61 | 2.96 |
| Bytes per token | 2.55 | 5.29 | 5.53 | 6.74 |
| Bengali byte fallback | 61.66% | 0% | 0% | 0% |
| CIR (conjuncts kept whole) | 0% | 76.23% | 68.68% | 72.83% |
| Safety checks | | all PASS | all PASS | all PASS |

With 2,000 pieces, 1,273 are space-prefixed. Lone space tokens in the benchmarks fell from about one per word to 58 of 1,810 tokens; the rest are spaces before a rare first letter (` স` + `্ব…`), where a space-prefixed letter would cut the conjunct and is rejected.

Examples after the fix (2,000 pieces):

| Word | Before fix | After fix |
|---|---|---|
| ` স্বাধীনতা` | ` ` `স্বাধীনতা` | ` স্বাধীনতা` |
| ` করেছিলেন` | ` ` `করে` `ছিলেন` | ` করে` `ছিলেন` |
| ` আমাদের` | ` ` `আমা` `দের` | ` আমা` `দের` |
| ` ক্ষমা` | ` ` `ক্ষম` `া` | ` ক্ষম` `া` |

Trade-off: with a fixed budget of 2,000, the space-prefixed pieces take slots from bare conjunct pieces, so CIR fell from 76% to 69%. A larger budget recovers most of it (4,000 pieces: CIR 73%, fertility 2.96). The budget is a Phase 3 choice, because every new piece needs an embedding row.
