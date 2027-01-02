# Phase 1 review (Claude, 2027-01-01)

**Verdict:** the code follows the Phase 1 prompt and passes its checks. Do not start Phase 2 yet: findings 1 and 2 undermine its current design.

Scope: `project-overview.md`, the Phase 1 prompt, source, tests, benchmarks and `phase1_audit.json`. No Gemini plan or Antigravity plan was in the repo, so neither was reviewed.

**Update 2027-01-02:** findings 6, 7 and 8 are fixed. See the [walkthrough](../docs/antigravity/phase1-walkthrough.md).

**Update 2027-01-02:** findings 3 and 5 are fixed. Bengali-only scores were added next to the all-text ones. See the [walkthrough](../docs/antigravity/phase1-bengali-metrics-walkthrough.md).

**Update:** these findings are now in the Phase 1 prompt as suggestions awaiting approval (S1 to S9), with findings 1 and 2 noted for Phase 2 (S10).

## Fix the design before Phase 2

### 1. Qwen and Llama-3 cut every conjunct before merging starts (High, open)
Their pre-tokenizer (the step that cuts text into chunks before merges apply) treats hasanta and vowel signs as non-letters. `ক্ষ` becomes `ক` + `্ষ`, and merges cannot join across that cut.

- Measured with the Qwen2 and Llama-3 patterns from `transformers` 5.20.2: **265 of 265** conjunct occurrences in the three benchmarks are cut. This explains the 0.00% CIR for Qwen.
- So the [overview's Llama-3 rule](../project-overview.md#L61) ("merge rules must span Consonant + Hasanta + Consonant + Matra") cannot be met with merge rules alone.

Options:
- **Added tokens** (matched before the cut). In a local in-memory test, adding `ক্ষ` and `ন্ত্র` made each a single token. Only listed strings benefit. Save and reload is not yet tested.
- **Change the pre-tokenizer pattern** to keep marks with letters. In a local toy BPE this gave 100% CIR (trained on the benchmarks themselves, so it only shows it is possible). It changes how the base model sees existing text, and see finding 2.

Suggested: prototype added tokens first, including save, reload and a token-for-token check.

### 2. Qwen's tokenizer class can discard edits saved in `tokenizer.json` (High, open)
In `transformers` 5.20.2, `Qwen2Tokenizer` rebuilds the normalizer (NFC) and pre-tokenizer from its own code. A saved `tokenizer.json` with a changed pre-tokenizer reloaded with the original splitting.

This conflicts with the overview's "Zero Train/Serve Drift" plan to register Bengali normalization in the saved file. Phase 2 needs a reload test through `AutoTokenizer`. Your `.venv` has 5.27.1, which I could not install, so rerun this check there.

## Fix in Phase 1

### 3. Two metrics differ from the overview (High, fixed)
The prompt and code disagree with the overview, and the code follows the prompt.

| Metric | Overview | Prompt and code |
|---|---|---|
| Bytes per token | [Bengali bytes](../project-overview.md#L45) | [all bytes](../src/tokgraft/profiler/engine.py#L341), including spaces and punctuation (5.5% to 8.5% of each benchmark) |
| Byte fallback % | [share of Bengali text](../project-overview.md#L46) | [share of all tokens](../src/tokgraft/profiler/engine.py#L383) |

Decide which definition you want, then update the overview or [the prompt](../prompts/phase_1_prompt_as_code_instructions.md#L139) and the code. Phase 2's "zero Bengali byte fallbacks" target needs the Bengali-only version.

### 4. The baseline covers two of the planned model families (Medium, open)
The [roadmap](../project-overview.md#L123) lists Qwen-2.5/3, Llama-3, Gemma-2/3 and BanglaBERT. The audit has only Qwen2.5-1.5B and BanglaBERT. Run the others with `HF_TOKEN` set before drawing Phase 2 targets.

### 5. The "before" scorecard is not kept (Medium, fixed)
[`.gitignore` line 31](../.gitignore#L31) excludes `*_audit.json`, so `phase1_audit.json` is not committed. The report also records no library versions, model revision or benchmark hash. Commit a baseline copy and add those fields.

### 6. Other errors are reported as "login required" (Medium, fixed)
**Fixed:** [`_skip_reason`](../src/tokgraft/profiler/engine.py#L506) now checks error types only, including wrapped errors. Login problems and unknown IDs are skipped with different reasons. Anything else stops with one line and exit code 1.

Original finding: the error check matched any 401 status, and text such as "403" anywhere in the message. Simulated examples that were both classed as gated: a mistyped model ID that returns 401, and a local `Permission denied: '.../4031f'`. Match specific exception types and show the original message.

### 7. Conjuncts ending in ৎ are not counted (Medium, fixed)
**Fixed:** [the conjunct pattern](../src/tokgraft/profiler/engine.py#L37) now allows ৎ as the last letter, so `ভর্ৎসনা` gives `র্ৎ`.

Original finding: `ভর্ৎসনা` returned no conjunct, because ৎ (U+09CE) was outside the consonant range. The current benchmarks contain none, so today's numbers are unaffected. Allow ৎ as the last member of a cluster and add a test.

### 8. BanglaBERT runs without its required normalizer (Medium, fixed)
**Fixed:** the result is now labelled as measured without its own text cleanup step, in the CLI and in the JSON report. The cleanup step itself is still not run.

Original finding: its [model card](https://huggingface.co/csebuetnlp/banglabert) says text must first pass through the `csebuetnlp` normalizer. The profiler skips that step, so label this reference number as un-normalized or add the step for this model.

## Smaller points
- Benchmarks total about 500 words with no recorded source. Treat results as a smoke test, and never mine subwords from these files. (open)
- [Family detection](../src/tokgraft/profiler/engine.py#L185) adds a `Metaspace` rule the prompt does not list. Add it to the prompt. (open)
- Tests use hand-written fake offsets. Add one test with a small real tokenizer built with `tokenizers`. (open)

## What is solid
- Read-only scope was respected: no normalization, mining or weight handling.
- The CIR rule requiring exactly one overlapping token correctly rejects partial-byte splits.
- Overall scores are pooled from counts, not averaged across slices.

## Checks run
On a copy of the working tree, Linux, Python 3.10, `transformers` 5.20.2, `tokenizers` 0.23.3: `ruff` clean, `mypy` clean, 26 of 26 tests passed. Hugging Face was unreachable, so the real model numbers in `phase1_audit.json` were not reproduced.
