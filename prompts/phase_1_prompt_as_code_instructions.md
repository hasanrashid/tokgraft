# Coding Instructions: `tokgraft` — Phase 1 (Cross-Model Bengali Profiler)

> **How to read Claude's suggestions**
> - The original prompt text is unchanged, except where an accepted suggestion (S2, S4, S7) has been folded into it. Blocks marked **CLAUDE SUGGESTION** (S1 to S9) are proposals from [`reviews/phase1.md`](../reviews/phase1.md).
> - To accept one, change `[ ]` to `[x]`.
> - **Coding agents:** build only the suggestions marked `[x]`. Ignore the others. If an accepted suggestion disagrees with the original text, follow the suggestion.
> - The note marked S10, at the end, is information for Phase 2. Do not build it.


## 1. Role & Objective
Act as a Senior Python & NLP Systems Engineer. Your task is to build **Phase 1** of `tokgraft`: a **read-only, CPU-friendly CLI and Python profiler** that benchmarks how well open-weight LLM tokenizers handle Bengali text across formal, literary, and colloquial registers.

This tool loads **only lightweight tokenizer files** (never model weights or PyTorch checkpoints) and outputs a reproducible "before" scorecard (terminal table + JSON report).

---

## 2. Strict Scope Boundaries
* **IN SCOPE (Build These):**
  * Project packaging (`pyproject.toml`) with editable install and CLI entrypoint (`tokgraft`).
  * Strict Pydantic v2 data schemas (`src/tokgraft/schemas.py`) inheriting from `TokgraftBaseModel` (`extra="forbid"`).
  * Core tokenizer evaluation engine (`src/tokgraft/profiler/engine.py`).
  * Typer + Rich CLI `profile` command (`src/tokgraft/cli.py`), while preserving Phase 2/3 command stubs (`mine`, `merge`, `init-embed`).
  * Starter Bengali benchmark text files (`benchmarks/formal.txt`, `literary.txt`, `colloquial.txt`).
  * Automated unit tests (`tests/test_profiler.py`) and updated scaffold tests (`tests/test_scaffold.py`).
* **OUT OF SCOPE (Do NOT Build Yet):**
  * Do **not** implement Unicode normalization or text cleaning (Phase 2).
  * Do **not** implement BPE/SentencePiece subword mining or vocabulary surgery (Phase 2).
  * Do **not** import `torch`, load model weights, or modify embeddings (Phase 3).

---

## 3. Target Repository Layout
Populate the Phase 1 modules inside the `tokgraft` project structure:

```text
tokgraft/
├── pyproject.toml
├── benchmarks/
│   ├── formal.txt        # News / official Bengali prose (10+ sentences)
│   ├── literary.txt      # Classic / conjunct-heavy (যুক্তবর্ণ) Bengali prose (10+ sentences)
│   └── colloquial.txt    # Everyday spoken / conversational Bengali (10+ sentences)
├── src/tokgraft/
│   ├── __init__.py
│   ├── schemas.py
│   ├── cli.py
│   └── profiler/
│       ├── __init__.py
│       └── engine.py
└── tests/
    ├── test_scaffold.py
    └── test_profiler.py
```

---

## 4. Tech Stack & `pyproject.toml`
* **Python:** `>=3.10`
* **Core Dependencies:** `transformers>=4.45.0`, `tokenizers>=0.20.0`, `sentencepiece>=0.2.0`, `protobuf>=4.25.0`, `typer>=0.12.0`, `pydantic>=2.7.0`, `rich>=13.7.0`
* **Dev Dependencies:** `pytest>=8.0.0`, `pytest-cov>=5.0.0`, `ruff>=0.4.0`, `mypy>=1.10.0`
* **CLI Entrypoint:**
  ```toml
  [project.scripts]
  tokgraft = "tokgraft.cli:app"
  ```

---

## 5. Detailed Implementation Specifications

### A. Data Schemas (`src/tokgraft/schemas.py`)
Define strict Pydantic v2 models inheriting from `TokgraftBaseModel`:
* `TokenizerFamily = Literal["byte_level_bpe", "sentencepiece", "wordpiece", "unknown"]`
1. `SliceMetrics`:
   * `slice_name: str` (e.g., `"formal"`, `"literary"`, `"colloquial"`)
   * `total_words: int` (`>= 1`)
   * `total_tokens: int` (`>= 1`)
   * `total_utf8_bytes: int` (`>= 1`)
   * `fallback_tokens: int` (`>= 0`)
   * `fertility: float` (`total_tokens / total_words`, `> 0.0`)
   * `bytes_per_token: float` (`total_utf8_bytes / total_tokens`, `> 0.0`)
   * `byte_fallback_rate: float` (percentage in `[0.0, 100.0]`)
   * `conjunct_count: int` (`>= 0`)
   * `intact_conjuncts: int` (`>= 0`)
   * `conjunct_integrity_rate: float` (percentage in `[0.0, 100.0]`; `100.0` if `conjunct_count == 0`)
2. `ModelAuditReport`:
   * `model_id: str`
   * `tokenizer_family: TokenizerFamily`
   * `vocab_size: int` (`>= 1`)
   * `slices: list[SliceMetrics]`
   * `overall_fertility: float` (pooled across slices: `sum(total_tokens) / sum(total_words)`)
   * `overall_bpt: float` (pooled across slices: `sum(total_utf8_bytes) / sum(total_tokens)`)
   * `overall_byte_fallback_rate: float` (pooled across slices: `sum(fallback_tokens) / sum(total_tokens) * 100.0`)
   * `overall_cir: float` (pooled across slices: `sum(intact_conjuncts) / sum(conjunct_count) * 100.0`, or `100.0` if total conjuncts is `0`)
   * `notes: list[str]` (empty by default; caveats about the scores)
3. `AuditSummary`:
   * `reports: list[ModelAuditReport]`
   * `skipped_models: dict[str, str]` (maps `model_id` -> clear reason for skipping, e.g., gated repo auth error)

### B. Scoring Engine (`src/tokgraft/profiler/engine.py`)
Implement a clean, modular profiler with the following exact rules:

1. **Tokenizer Loading, Family Detection & Gated Repo Handling:**
   * Load tokenizers via `AutoTokenizer.from_pretrained(model_id, use_fast=True)`.
   * Never download model weights.
   * Detect `tokenizer_family` deterministically by inspecting the fast `backend_tokenizer` JSON config (and tokenizer attributes):
     1. `"wordpiece"` if `model.type == "WordPiece"`.
     2. `"sentencepiece"` if `model.type == "Unigram"`, or decoder contains `"ByteFallback"`, or vocabulary contains hex byte tags (`<0xE0>`), or `vocab_file` ends with `.model`.
     3. `"byte_level_bpe"` if `model.type == "BPE"` and `"ByteLevel"` appears in `pre_tokenizer` or `decoder`.
     4. `"unknown"` otherwise.
   * If a model fails to load, classify the error by exception type only, never by message text. Look through the whole chain of wrapped errors, in this order:
     1. `GatedRepoError` or `LocalTokenNotFoundError`: record it in `skipped_models` with `"Requires Hugging Face login / HF_TOKEN"`.
     2. `RepositoryNotFoundError`: record it with `"Model not found, or private. Check the ID"`.
     3. Any other `HfHubHTTPError` with status 401 or 403 (for example an expired token): same as 1. `DisabledRepoError` and `EgressLimitError` do not count, because logging in does not fix them.
     4. Anything else: raise `ModelLoadError`, naming the model and the original error. The CLI prints it on one line and exits with code 1.
   * Skip reasons end with the first line of the original error in brackets (plus the next line if the first ends with `:`). After a skip, continue with the remaining models.

   > **CLAUDE SUGGESTION S1: list the `Metaspace` rule** `[ ]` Accept
   >
   > The code already does this ([engine.py lines 185-193](../src/tokgraft/profiler/engine.py#L185-L193)), but rule 2 above does not say it. Add to rule 2: a tokenizer is also `"sentencepiece"` if its pre-tokenizer or decoder uses `Metaspace` (it writes spaces as `▁`).


   > **CLAUDE SUGGESTION S2: show the real error when a model fails to load** `[x]` Accepted 2027-01-02, built
   >
   > - **Problem:** the old error check treated any 401, or the text "403" anywhere, as "login required".
   > - **Example:** you type `Qwen/Qwen2.5-1.5Bx` by mistake. You are told to log in, not that the name is wrong.
   > - **Change:** check in this order, including errors wrapped inside other errors:
   >   1. `GatedRepoError` or `LocalTokenNotFoundError`: skip the model with "Requires Hugging Face login / HF_TOKEN".
   >   2. `RepositoryNotFoundError`: skip it with "Model not found, or private. Check the ID".
   >   3. Any other 401 or 403 from Hugging Face, such as an expired token: same as 1. (Added when this was accepted.)
   >   4. Anything else: stop with one line naming the model and the original error. Exit code 1.
   > - **Tests:** two tests faked these errors with plain `OSError` text. They now raise the real error types.

2. **Input Validation & Deterministic Slice Order:**
   * Load `.txt` files from `--benchmarks-dir` in canonical order (`formal`, `literary`, `colloquial` first if present, followed by any additional `.txt` files sorted alphabetically).
   * Raise a clear `ValueError` if no `.txt` files exist, or if any benchmark text file is empty or contains no Bengali script characters (`\u0980-\u09FF`).
3. **Metric Definitions:**
   * **Word Count:** Split text into words using whitespace (`text.split()`), ignoring empty strings.
   * **Subword Fertility:** `total_tokens / total_words` (exclude special tokens like BOS/EOS/CLS/SEP by passing `add_special_tokens=False`).
   * **Normalized Bytes-per-Token (BPT):** `len(text.encode("utf-8")) / total_tokens`.
   * **Architecture-Aware Byte-Fallback Rate (%):**
     Calculate `(fallback_tokens / total_tokens) * 100.0` using family-specific detection (memoized per unique token ID `tid` for speed):
     * **SentencePiece (e.g., Gemma):** Token string matches `^<0x[0-9A-Fa-f]{2}>$`.
     * **Byte-Level BPE (e.g., Qwen, Llama):** Decode each unique token ID (`tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)`); count as byte-fallback if the decoded string contains the Unicode replacement character (`\ufffd`), indicating a split/incomplete multi-byte UTF-8 sequence.
     * **WordPiece (e.g., BanglaBERT):** Token ID equals `tokenizer.unk_token_id` (tracks unknown-word fallback rate).
   * **Conjunct Integrity Rate (CIR):**
     * Match full 2+ consonant Bengali conjunct clusters (including NFC dotted/nukta consonants and `ZWJ` *র‍্য*, while excluding `ZWNJ`-separated letters):
       * `CONSONANT = r"[\u0995-\u09B9\u09DC-\u09DF\u09F0\u09F1]\u09BC?"`
       * `JOIN = r"\u200D?\u09CD\u200D?"`
       * `CONJUNCT_RE = rf"{CONSONANT}(?:(?:{JOIN}{CONSONANT})+(?:{JOIN}\u09CE)?|{JOIN}\u09CE)"` (`ৎ` only as the last letter, as in `ভর্ৎসনা`)
     * Tokenize with `return_offsets_mapping=True, add_special_tokens=False`.
     * A conjunct at character span `(c_start, c_end)` is **intact** if and only if:
       1. **Exactly one** non-empty token (`t_end > t_start`) overlaps `(c_start, c_end)` (`t_end > c_start and t_start < c_end`),
       2. That single token covers the full conjunct span (`t_start <= c_start and t_end >= c_end`), and
       3. That token is not `unk_token_id` and is not a broken UTF-8 byte-fallback token (`\ufffd` / `<0x..>`).
     * `CIR = (intact_conjuncts / conjunct_count) * 100.0` (`100.0` when `conjunct_count == 0`).

> **CLAUDE SUGGESTION S3: add Bengali-only scores** `[x]` Accepted 2027-01-02 (keep the all-text scores too), built
>
> - **Problem:** the two rules above count all text. [`project-overview.md` lines 45-46](../project-overview.md#L45-L46) count only Bengali. The code follows this prompt ([engine.py lines 341](../src/tokgraft/profiler/engine.py#L341) and [383](../src/tokgraft/profiler/engine.py#L383)).
> - **Example:** in `ক্ষ।`, the full stop `।` is not in the Bengali range (it is U+0964). Today its 3 bytes are still counted.
> - **Change:** keep the current scores and add two:
>   - `bengali_bytes_per_token` = bytes of Bengali characters / tokens that contain at least one Bengali character.
>   - `bengali_byte_fallback_rate` = Bengali characters touched by a fallback token / all Bengali characters × 100. Count each character once.
> - Store the four counts behind them in `SliceMetrics` (`bengali_bytes`, `bengali_tokens`, `bengali_chars`, `bengali_fallback_chars`), so overall scores are pooled from counts. Show both scores in the CLI table.
> - **Details fixed when built:**
>   - "Bengali character" = a code point in `U+0980–U+09FF`. `।` (U+0964), ZWJ and ZWNJ are outside it.
>   - A token "contains" a Bengali character when its offset span `(t_start, t_end)` covers one. Byte tokens of one letter all share that letter's span, so each counts.
>   - Overall: `overall_bengali_bpt = sum(bengali_bytes) / sum(bengali_tokens)` and `overall_bengali_byte_fallback_rate = sum(bengali_fallback_chars) / sum(bengali_chars) × 100`. A score is `0.0` when its denominator is 0.
>   - CLI columns: `BN BPT` and `BN FB %`, with a one-line legend under the table. The `Vocab` column was dropped so the table fits 80 columns; `vocab_size` is still in the JSON.


> **CLAUDE SUGGESTION S4: count conjuncts that end in `ৎ`** `[x]` Accepted 2027-01-02, built
>
> - **Problem:** `ৎ` (U+09CE) was not in the consonant list.
> - **Example:** `ভর্ৎসনা` found no conjunct before. It now finds `র্ৎ`.
> - **Change:** allow `ৎ` only as the last letter of a conjunct:
>   - `JOIN = r"\u200D?\u09CD\u200D?"`
>   - `CONJUNCT_RE = rf"{CONSONANT}(?:(?:{JOIN}{CONSONANT})+(?:{JOIN}\u09CE)?|{JOIN}\u09CE)"`


> **CLAUDE SUGGESTION S5: report conjuncts that are cut before merging** `[ ]` Accept
>
> - **Why:** some tokenizers split text into chunks before they build tokens. Tokens can never join across chunks.
> - **Example:** with the Qwen splitting pattern, `ক্ষ` becomes `ক` + `্ষ`. It can then never be one token through merge rules. This tells you whether Phase 2 merging can help at all.
> - **Change:** run `tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text)` (this returns the chunks and their positions). A conjunct is "cut" if no single chunk covers it. If there is no pre-tokenizer, count 0.
> - Add `cut_conjuncts` to `SliceMetrics`, and a "Cut %" column to the table. This is read-only, so it stays within Phase 1.
> - Not tested on Gemma yet. Check its result by hand.


### C. CLI (`src/tokgraft/cli.py`)
Implement the `profile` command on the `tokgraft` `typer` app:
* **Command:** `tokgraft profile`
* **Options:**
  * `--models` / `-m`: List of Hugging Face model IDs.
    * **Default:** `["Qwen/Qwen2.5-1.5B", "csebuetnlp/banglabert"]` (open, no-login models so it works out of the box).
    * Support passing gated models like `meta-llama/Meta-Llama-3-8B` or `google/gemma-2-2b`.
  * `--benchmarks-dir` / `-b`: Path to folder of `.txt` slices (default: `benchmarks`).
  * `--output` / `-o`: Optional path to save the `AuditSummary` as formatted JSON (default: `phase1_audit.json`).
* **Output:**
  * Render a clean `rich` table comparing each model's family, Overall Fertility, BPT, Byte-Fallback %, Bengali-only BPT, Bengali-only Byte-Fallback % (S3), and CIR side by side.
  * Print each report's `notes` under the table. For `csebuetnlp/banglabert`: `"BanglaBERT measured without its own text cleanup step"`.
  * Print any skipped models clearly below the table.
  * Save the full per-slice and overall JSON report to `--output`.

> **CLAUDE SUGGESTION S6: keep a full "before" scorecard** `[x]` Accepted 2027-01-02, built except the all-families run (finding 4, still open)
>
> - **Problem:** [`.gitignore` line 31](../.gitignore#L31) (`*_audit.json`) stops `phase1_audit.json` from being saved in git.
> - **Change:** add `!phase1_audit.json` on the next line (`!` means "do not ignore this one").
> - Record in the report: `tokgraft`, `transformers` and `tokenizers` versions, each model's revision (its exact version ID), and a SHA-256 fingerprint of each benchmark file.
> - Run the baseline once with `HF_TOKEN` on all planned families: `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen3-0.6B`, `meta-llama/Meta-Llama-3-8B`, `google/gemma-2-2b`, `google/gemma-3-1b-it`, `csebuetnlp/banglabert`.
> - **As built:** `AuditSummary` has `environment` (`generated_at` in UTC, `python`, and versions of `tokgraft`, `transformers`, `tokenizers`, `huggingface_hub`, `sentencepiece`) and `benchmark_files` (file name → SHA-256 of its bytes). Each `ModelAuditReport` has `revision`: the commit folder name under `snapshots/` in the local Hugging Face cache, or `null` for a local folder. The committed baseline covers the two default models only.


> **CLAUDE SUGGESTION S7: label the BanglaBERT result** `[x]` Accepted 2027-01-02, built
>
> - **Problem:** the [BanglaBERT model card](https://huggingface.co/csebuetnlp/banglabert) says text must be cleaned with its own tool before tokenizing. The profiler does not do this.
> - **Change:** print under the table: "BanglaBERT measured without its own text cleanup step". This keeps text cleanup out of Phase 1. The note is also saved in the JSON report.


### D. Starter Benchmark Slices (`benchmarks/`)
Create three realistic, UTF-8 encoded Bengali `.txt` files (`formal.txt`, `literary.txt`, `colloquial.txt`), each containing at least 10 natural Bengali sentences. Ensure `literary.txt` includes rich conjuncts (e.g., ক্ষ, জ্ঞ, ন্ত্র, স্ট্র, দ্ধ, ত্ত, ম্ব, ড়্গ, র‍্য).

> **CLAUDE SUGGESTION S8: treat the benchmarks as a quick check** `[ ]` Accept
>
> - The three files hold about 500 words in total. That is too few to prove much.
> - **Change:** in `benchmarks/README.md`, record where the sentences came from. State that Phase 2 must not learn new tokens from these files.
> - **Why:** if you learn from the test text, the score looks better than it really is. It is like seeing the exam questions first.


---

## 6. Testing & Verification (`tests/test_profiler.py`)
Write `pytest` unit tests that run **offline** (using lightweight mocks/fakes where appropriate so CI doesn't require internet access):
1. Verify `SliceMetrics`, `ModelAuditReport`, and `AuditSummary` strict schema validation.
2. Verify **CIR** calculation on 2-consonant, 3-consonant (`ন্ত্র`, `স্ট্র`), NFC nukta (`খড়্গ`), and `ZWJ` (`র‍্যাব`) conjuncts—including rejecting partial UTF-8 overlapping byte offsets and `[UNK]` tokens.
3. Verify `tokenizer_family` detection and **Byte-Fallback** detection logic for all three families (`<0xE0>`, `\ufffd`, and `[UNK]`).
4. Verify empty directory, empty file, or non-Bengali text raises a clear `ValueError`.
5. Verify gated-model auth errors are caught and placed into `skipped_models` without crashing.

> **CLAUDE SUGGESTION S9: add tests for the accepted changes** `[ ]` Accept
>
> - One test for each accepted suggestion above. For example, `ভর্ৎসনা` must return `র্ৎ`.
> - One test with a small real tokenizer built with the `tokenizers` library. Today every test uses made-up token positions ([test_profiler.py lines 74-131](../tests/test_profiler.py#L74-L131)).


---

## 7. Definition of Done (Run & Verify)
Before finishing, execute the following commands inside `.venv` and confirm all pass without errors:
1. `.\.venv\Scripts\ruff.exe check src tests`
2. `.\.venv\Scripts\mypy.exe src tests`
3. `.\.venv\Scripts\pytest.exe -v`
4. `.\.venv\Scripts\tokgraft.exe profile --benchmarks-dir benchmarks --output phase1_audit.json`
5. Confirm `phase1_audit.json` is generated and contains valid, non-zero metrics for the default models.


---

## CLAUDE SUGGESTION S10: notes for Phase 2 (information only, do not build)

> These two points affect the Phase 2 design. Details are in [`reviews/phase1.md`](../reviews/phase1.md).
>
> 1. **Merging alone cannot fix conjuncts in Qwen or Llama-3.** With their splitting patterns, all 265 conjunct occurrences in the benchmarks were cut. One option is "added tokens" (whole strings matched before splitting). In a local test, adding `ক্ষ` made it one token. Saving and reloading was not tested.
> 2. **Saved changes may be ignored.** With `transformers` 5.20.2, Qwen's tokenizer class rebuilds its splitting and text cleanup from its own code. Phase 2 must save, reload with `AutoTokenizer`, and compare the tokens.
