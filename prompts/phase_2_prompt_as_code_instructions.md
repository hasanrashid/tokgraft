arkdown
### Coding Instructions: tokgraft — Phase 2 (Bengali Normalizer, Subword Miner & Safe Vocabulary Merger)

#### 1. Role & Objective
Act as a Senior Python & NLP Systems Engineer. Your task is to build **Phase 2** of `tokgraft` on top of the completed Phase 1 profiler.
Phase 2 adds a deterministic Bengali text normalizer, a subword miner (supporting both **continued-BPE** and **direct addition** strategies), and an architecture-aware, collision-free vocabulary merger for **Byte-Level BPE** (Qwen, Llama) and **SentencePiece** (Gemma) tokenizers.

This phase remains **CPU-only and weight-free**: it operates strictly on lightweight tokenizer files (`tokenizer.json`, `tokenizer.model`, `tokenizer_config.json`) and never downloads model weights or imports PyTorch.

---

#### 2. Strict Scope Boundaries
* **IN SCOPE (Build These):**
  * Deterministic Bengali Unicode normalizer (`src/tokgraft/normalizer/`) plus an exportable Hugging Face `tokenizers.normalizers.Sequence` so inference uses the exact same rules as mining.
  * Subword miner (`src/tokgraft/miner/`) extracting 2,000–8,000 candidate Bengali tokens/merges with two selectable strategies: `continued_bpe` and `direct_add`.
  * Collision-free vocabulary merger (`src/tokgraft/surgery/`) supporting Byte-Level BPE (`tokenizer.json`) and SentencePiece (`ModelProto` / `tokenizer.model`), while explicitly rejecting WordPiece models (e.g., BanglaBERT) with a clear error.
  * Automated post-surgery safety checks: special-token ID preservation, chat-template preservation, round-trip decode fidelity, unreachable-token audit, and before-vs-after profiling via Phase 1's `profiler.engine`.
  * Strict Pydantic v2 schemas added to `src/tokgraft/schemas.py` (all inheriting from `TokgraftBaseModel` with `extra="forbid"`).
  * Working `tokgraft mine` and `tokgraft merge` CLI commands in `src/tokgraft/cli.py` (keep `init-embed` as a Phase 3 stub).
  * Offline pytest unit test suites (`tests/test_normalizer.py`, `tests/test_miner.py`, `tests/test_surgery.py`).
* **OUT OF SCOPE (Do NOT Build Yet):**
  * Do **not** import `torch`, `safetensors`, or `peft`.
  * Do **not** load model weights, resize embeddings, or implement `init-embed` (Phase 3).

---

#### 3. Target Repository Additions
Add the following modules alongside the existing Phase 1 layout:

    tokgraft/
    ├── src/tokgraft/
    │   ├── schemas.py             # Extend with Phase 2 schemas
    │   ├── cli.py                 # Wire up `mine` and `merge` commands
    │   ├── normalizer/
    │   │   ├── __init__.py
    │   │   └── bengali.py         # Deterministic cleaner + HF normalizer builder
    │   ├── miner/
    │   │   ├── __init__.py
    │   │   └── engine.py          # Continued-BPE & direct-add Bengali subword miner
    │   └── surgery/
    │       ├── __init__.py
    │       ├── byte_level.py      # Qwen/Llama tokenizer.json merger
    │       ├── sentencepiece.py   # Gemma ModelProto (.model) merger
    │       └── validator.py       # Safety invariants, unreachable-token check & diff
    └── tests/
        ├── test_normalizer.py
        ├── test_miner.py
        └── test_surgery.py

---

#### 4. Detailed Implementation Specifications

##### A. Data Schemas (`src/tokgraft/schemas.py`)
Add strict Pydantic v2 models inheriting from `TokgraftBaseModel`:
* `MiningStrategy = Literal["continued_bpe", "direct_add"]`
1. `MinedToken`:
   * `text: str` (normalized Unicode Bengali string)
   * `score: float` (frequency or rank score)
2. `MinedVocabulary`:
   * `base_model_id: str`
   * `tokenizer_family: TokenizerFamily`
   * `strategy: MiningStrategy`
   * `requested_tokens: int` (`>= 1`)
   * `actual_tokens: int` (`>= 0`)
   * `tokens: list[MinedToken]`
   * `merges: list[tuple[str, str]]` (ordered BPE merge pairs in Unicode or byte-level form; empty for `direct_add` or SentencePiece)
   * `skipped_existing_count: int` (`>= 0`)
3. `SafetyCheckResult`:
   * `special_tokens_preserved: bool`
   * `chat_template_preserved: bool`
   * `round_trip_passed: bool`
   * `unreachable_tokens: list[str]`
   * `bengali_byte_fallback_rate: float`
   * `passed: bool`
4. `MergeReport`:
   * `base_model_id: str`
   * `output_dir: str`
   * `tokenizer_family: TokenizerFamily`
   * `strategy: MiningStrategy`
   * `base_vocab_size: int`
   * `new_vocab_size: int`
   * `added_token_count: int`
   * `safety: SafetyCheckResult`
   * `before_audit: ModelAuditReport | None = None`
   * `after_audit: ModelAuditReport | None = None`

##### B. Bengali Normalizer (`src/tokgraft/normalizer/bengali.py`)
Implement `normalize_bengali(text: str) -> str` and `build_hf_normalizer() -> tokenizers.normalizers.Normalizer`:
1. **NFC Normalization:** Apply `unicodedata.normalize("NFC", text)`. This joins split two-part vowel signs (`ে + া` -> `ো`, `ে + ৗ` -> `ৌ`). **Approved change (2027-01-02, plan B1):** NFC does *not* join nukta letters; `য়` (U+09DF), `ড়` (U+09DC) and `ঢ়` (U+09DD) are Unicode composition exclusions, so NFC always stores them as two characters (`য়` -> `য + ়`). The two-character form is the canonical form everywhere (normalizer, mined tokens, tests). Example: `বড়` typed with U+09DC and `বড়` typed as `ড + ়` both normalize to `ব ড ়`.
2. **ZWJ / ZWNJ & Hasanta Canonicalization:**
   * Convert `ত্‍` (`\u09A4\u09CD\u200D`) to Khanda Ta `ৎ` (`\u09CE`).
   * Strip stray ZWJ (`\u200D`) / ZWNJ (`\u200C`) characters around Hasanta (`\u09CD`) **except** valid Bengali `র‍্য` (`\u09B0\u200D\u09CD\u09AF`) where ZWJ is linguistically required.
   * Collapse duplicate consecutive Hasantas (`\u09CD+` -> `\u09CD`).
3. **Visual-Order Pre-Base Matra Fix:**
   * Reorder legacy keyboard mistakes where a pre-base vowel sign (`ি` `\u09BF`, `ে` `\u09C7`, `ৈ` `\u09C8`) is typed *before* a consonant or conjunct cluster (`C(?:্C)*`) instead of immediately after it, when preceded by whitespace, punctuation, or start-of-string.
4. **Inference-Side Injection:**
   * `build_hf_normalizer()` must return a `tokenizers.normalizers.Sequence` combining `NFC()` and equivalent `Replace(Regex(...), ...)` steps so that when injected into `tokenizer.json`, inference-time normalization produces identical output to `normalize_bengali()`.
   * Write a test proving `normalize_bengali(s)` matches `build_hf_normalizer().normalize_str(s)` across a suite of tricky Bengali edge cases.
   * **Approved change (2027-01-02, plan B5):** the `tokenizers` `Replace` step does not substitute capture groups (`$1`, `$2` come out as literal text), so the visual-order fix can only be exported as one literal rule per pair. `build_hf_normalizer()` includes generated literal rules for **single consonants** only (`িক` -> `কি`, about 3 × 40 rules). Clusters (`েক্ষত` -> `ক্ষেত`) are fixed by `normalize_bengali()` at mining time only; the parity test covers single-consonant cases and lists cluster cases as known drift.

##### C. Subword Miner (`src/tokgraft/miner/engine.py`)
Implement `mine_bengali_vocab(...) -> MinedVocabulary`:
1. **Corpus Loading & Cleaning:**
   * Accept a single `.txt` file or a directory of `.txt` files.
   * Validate non-empty Bengali content (`\u0980-\u09FF`), then normalize every line with `normalize_bengali()`.
2. **Base Vocabulary Inspection:**
   * Load the base tokenizer (`AutoTokenizer.from_pretrained(base_model_id, use_fast=True)`), detect its `tokenizer_family` using Phase 1's detector, and reject `"wordpiece"` with a clear `ValueError` ("WordPiece models like BanglaBERT are baseline-only and do not support BPE/SentencePiece surgery").
   * Extract all existing vocab strings and special tokens to guarantee zero collisions.
3. **Two Mining Strategies:**
   * **Approved change (2027-01-02, plan B2/B3):** Qwen's and Llama-3's pre-tokenizer cuts at the hasanta before merges run (`ক্ষমা` -> `ক` | `্ষম` | `া`), so `continued_bpe` merges can never produce a conjunct such as `ক্ষ`. For Byte-Level BPE, **`direct_add` is the default** and its tokens are stored as **added tokens** (raw Unicode, `special=False`, `normalized=True`), not in `model.vocab`, because a `model.vocab` entry without a merge chain is never produced. `continued_bpe` stays available for comparison. The `mine` CLI default strategy is chosen by tokenizer family (Byte-Level: `direct_add`).
   * Real mining runs must not use `benchmarks/` (see `reviews/phase1.md`); the Definition of Done run on `benchmarks/` is a pipeline smoke test only, and its fertility drop says nothing about real text. The real corpus is the Bengali part of AI4Bharat Sangraha (CC BY 4.0), kept locally and not committed.
   * **`continued_bpe` (Recommended for Byte-Level BPE):**
     * Train a fresh Byte-Level BPE tokenizer (`tokenizers.models.BPE` + `ByteLevel` pre-tokenizer) on the normalized Bengali corpus to collect candidate Bengali subwords and their ordered dependency chain of `(left, right)` merge pairs.
     * Keep only pieces containing Bengali characters (`\u0980-\u09FF`) that are not already in the base vocabulary, preserving topological merge order so every required intermediate pair is included (preventing unreachable tokens).
     * Trim cleanly to at most `num_tokens` new tokens.
   * **`direct_add` (Baseline comparison & SentencePiece default):**
     * Train a Bengali subword model (Unigram or BPE) on the normalized corpus, rank candidate Bengali pieces (whole words, stems, and multi-consonant conjunct clusters) by frequency/score, filter out existing tokens, and return the top `num_tokens` pieces without BPE merge-chain injection.
4. **Output:** Return `MinedVocabulary` and serialize to clean indented JSON.

##### D. Collision-Free Vocabulary Merger (`src/tokgraft/surgery/`)
Implement a unified entry function `merge_vocabulary(...) -> MergeReport` that dispatches by `tokenizer_family`:

1. **Byte-Level BPE Merger (`byte_level.py` — Qwen, Llama):**
   * Load the serialized `tokenizer.json` graph directly via `json.loads(base_tokenizer.backend_tokenizer.to_str())`.
   * Convert each new Bengali UTF-8 token and merge pair through the exact GPT-2 / HF `ByteLevel` byte-to-unicode table (never inject raw unshifted UTF-8 into a Byte-Level BPE vocab).
   * Append new tokens to `model.vocab` starting at `max_existing_id + 1` — **never overwrite or shift any existing token ID or any `added_tokens` entry**.
   * For `continued_bpe`: append valid new `(left, right)` pairs to `model.merges` only when both `left`, `right`, and `left + right` exist in the final vocab, preserving merge order.
   * For `direct_add`: register new tokens cleanly without breaking existing `added_tokens` special flags. **Approved change (plan B3):** write them as `added_tokens` entries (raw Unicode), and set `"tokenizer_class": "PreTrainedTokenizerFast"` in `tokenizer_config.json` so `AutoTokenizer` keeps the injected normalizer (measured: `Qwen2Tokenizer` silently drops it otherwise).
   * Inject `build_hf_normalizer()` at the front of the tokenizer's `normalizer` (wrapping any existing normalizer inside a `Sequence` so base behavior on English/code is preserved).
   * Save the updated `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` to `output_dir`, then reload via `AutoTokenizer.from_pretrained(output_dir, use_fast=True)` to verify clean loading.

2. **SentencePiece Merger (`sentencepiece.py` — Gemma):**
   * Locate `tokenizer.model` from the base tokenizer directory/cache.
   * Parse it using `sentencepiece.sentencepiece_model_pb2.ModelProto`.
   * Check existing `piece` strings; append each new normalized Bengali token as a `ModelProto.SentencePiece` (`type = NORMAL`, using the SentencePiece `▁` prefix where appropriate and assigning scores slightly below the lowest existing normal piece score so existing English tokens are never displaced).
   * Write the updated `tokenizer.model` into `output_dir`, copy/update `tokenizer_config.json` and `special_tokens_map.json`, and regenerate/save the matching fast `tokenizer.json` so both slow and fast loaders stay in sync.

3. **Post-Surgery Validator (`validator.py`):**
   Run all five automated checks on the reloaded merged tokenizer and populate `SafetyCheckResult`:
   * **Special Token IDs:** Verify every special token string and every `added_tokens_decoder` entry maps to the exact same ID before and after surgery.
   * **Chat Template:** If the base tokenizer has a `chat_template`, render a standard 2-turn test conversation (`[{"role": "user", "content": "বাংলা পরীক্ষা"}, {"role": "assistant", "content": "ঠিক আছে।"}]`) and assert all role/control delimiters match the base template without error.
   * **Round-Trip Fidelity:** On normalized Bengali test sentences, assert `merged.decode(merged.encode(s, add_special_tokens=False), skip_special_tokens=False) == s` (allowing SentencePiece's standard leading-space rule).
   * **Unreachable-Token Audit:** Encode every newly added token's normalized text with the reloaded merged tokenizer; record any added token whose newly assigned ID does **not** appear in its own encoding as unreachable (target: 0 unreachable tokens for `continued_bpe`).
   * **Before vs. After Scorecard:** If `--verify-benchmarks` is provided, run Phase 1's profiler on the base tokenizer and the merged tokenizer over the normalized benchmark slices and attach `before_audit` and `after_audit` to `MergeReport`.

##### E. CLI (`src/tokgraft/cli.py`)
Replace the Phase 2 stubs with full Typer + Rich commands:
* **`tokgraft mine`:**
  * `--base-model / -m`: Hugging Face model ID or local tokenizer path (default: `Qwen/Qwen2.5-1.5B`).
  * `--corpus / -c`: Path to Bengali `.txt` file or directory of `.txt` files (required).
  * `--num-tokens / -n`: Number of Bengali tokens to mine (default: `2000`).
  * `--strategy / -s`: `continued_bpe` or `direct_add` (default: `continued_bpe`).
  * `--output / -o`: Output JSON path for `MinedVocabulary` (default: `mined_bn.json`).
* **`tokgraft merge`:**
  * `--base-model / -m`: Base Hugging Face model ID or local tokenizer path (required).
  * `--mined / -i`: Path to `mined_bn.json` produced by `tokgraft mine` (required).
  * `--output-dir / -o`: Directory to save the upgraded tokenizer (required).
  * `--verify-benchmarks / -b`: Optional benchmark folder (e.g., `benchmarks`) to run before-vs-after profiling and print a side-by-side Rich comparison table (Fertility, BPT, Byte-Fallback %, CIR) plus safety check pass/fail badges.
  * `--report / -r`: Optional path to save `MergeReport` JSON (default: `<output-dir>/merge_report.json`).

---

#### 5. Testing & Verification (Offline CI)
Write fast, completely offline pytest suites using synthetic local tokenizers (tiny `tokenizers.Tokenizer` Byte-Level BPE fixtures and a tiny `sentencepiece` `ModelProto` fixture):
1. `tests/test_normalizer.py`:
   * Verify two-part vowel consolidation (`ো`, `ৌ`) and that both typings of nukta letters (`য়` U+09DF and `য + ়`) normalize to the same two-character NFC form (plan B1).
   * Verify `ত্‍` -> `ৎ`, duplicate hasanta cleanup, preservation of `র‍্য`, and visual-order matra fixes (`িক` -> `কি`, `েক` -> `কে`).
   * Verify parity between `normalize_bengali()` and `build_hf_normalizer().normalize_str()`.
2. `tests/test_miner.py`:
   * Verify both `continued_bpe` and `direct_add` produce valid `MinedVocabulary` schemas, skip existing tokens, and reject WordPiece models.
   * Verify `continued_bpe` preserves merge-pair dependency order.
3. `tests/test_surgery.py`:
   * Verify Byte-Level BPE surgery preserves all special token IDs, chat template rendering, round-trip fidelity, and passes the unreachable-token audit with 0 unreachable tokens.
   * Verify SentencePiece `ModelProto` surgery appends new Bengali pieces cleanly without shifting existing control/byte IDs or corrupting `tokenizer.model`.
   * Verify CLI smoke tests via `typer.testing.CliRunner` for `mine` and `merge`.

---

#### 6. Definition of Done (Run & Verify)
Execute all commands inside `.venv` and confirm everything passes with zero errors:
1. `.\.venv\Scripts\ruff.exe check src tests`
2. `.\.venv\Scripts\mypy.exe src tests`
3. `.\.venv\Scripts\pytest.exe -v`
4. End-to-end smoke test on `Qwen/Qwen2.5-1.5B` using your `benchmarks/` folder:
   * `.\.venv\Scripts\tokgraft.exe mine --base-model Qwen/Qwen2.5-1.5B --corpus benchmarks --num-tokens 500 --strategy continued_bpe --output phase2_mined.json` (smoke test; repeat with `--strategy direct_add`, the Byte-Level default, and with the Sangraha corpus for real numbers)
   * `.\.venv\Scripts\tokgraft.exe merge --base-model Qwen/Qwen2.5-1.5B --mined phase2_mined.json --output-dir artifacts/qwen_bn_tok --verify-benchmarks benchmarks`
5. Confirm `merge_report.json` shows:
   * `safety.passed == true` (special tokens intact, chat template intact, round-trip passed, 0 unreachable tokens),
   * `after_audit.overall_fertility` is substantially lower than `before_audit.overall_fertility`, and
   * `after_audit.overall_byte_fallback_rate` drops to `0.0%` on the normalized Bengali benchmarks.