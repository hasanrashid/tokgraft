# Phase 1 follow-up plan: Bengali-only metrics and a kept baseline

**Status:** approved by Hasan on 2027-01-02 and built. See the [walkthrough](phase1-bengali-metrics-walkthrough.md).
Closes review findings #3 and #5 in `reviews/phase1.md`, and prompt suggestions S3 and S6.
Builds on the branch from the "Ship Phase 1 profiler PR" work, which must be committed first.

## 1. Decision

Hasan chose on 2027-01-02: **add Bengali-only scores next to the current all-text ones** (suggestion S3), rather than replace them. The overview's definitions and Phase 2's "zero Bengali byte fallbacks" target get a direct metric, and today's numbers stay comparable.

## 2. New metric definitions

"Bengali character" means a code point in `U+0980–U+09FF`. Note that `।` (U+0964) and `॥` are outside it, so they do not count.

| Score | Formula | Example |
|---|---|---|
| `bengali_bytes_per_token` | UTF-8 bytes of Bengali characters / tokens whose character span contains at least one Bengali character | `ক্ষ।` has 9 Bengali bytes. If it tokenizes as `ক`, `্ষ`, `।`, then BPT = 9 / 2 = 4.5 (today: 12 / 3 = 4.0). |
| `bengali_byte_fallback_rate` | Bengali characters covered by at least one fallback token / all Bengali characters × 100. Each character counted once. | If `ক` is split into 3 byte tokens, `ক` counts once as a fallback character, not three times. |

Why count characters, not tokens, for fallback: a byte-level tokenizer can spend 3 tokens on one Bengali letter, so a token-based rate over-weights the worst letters. The overview defines it as the share of Bengali text.

Token-to-character mapping uses the `offset_mapping` the profiler already requests. A byte token that covers part of a character still has that character's span, so it counts.

### Schema changes (`schemas.py`)
`SliceMetrics` gains four counts and two scores, so overall scores are pooled from counts (project rule 2):
- `bengali_bytes`, `bengali_tokens`, `bengali_chars`, `bengali_fallback_chars` (ints, `>= 0`)
- `bengali_bytes_per_token`, `bengali_byte_fallback_rate` (floats)
- validators: `bengali_fallback_chars <= bengali_chars`, `bengali_tokens <= total_tokens`, `bengali_bytes <= total_utf8_bytes`

`ModelAuditReport` gains `overall_bengali_bpt` and `overall_bengali_byte_fallback_rate`, pooled as `sum(bengali_bytes) / sum(bengali_tokens)` and `sum(bengali_fallback_chars) / sum(bengali_chars) × 100`.

### CLI table
Two new columns: "BN BPT" and "BN Byte-FB %".

## 3. Reproducibility fields (finding #5)

`AuditSummary` gains:
- `environment`: versions of `tokgraft`, `transformers`, `tokenizers`, `huggingface_hub`, and Python (from `importlib.metadata` and `sys.version`).
- `benchmark_files`: `{file name: SHA-256 of the file's bytes}` for every slice used.
- `generated_at`: UTC timestamp.

`ModelAuditReport` gains `revision: str | None`, the exact Hugging Face commit the tokenizer came from. It is read from the snapshot folder name of the downloaded `tokenizer_config.json` (no extra network call). `None` when the tokenizer was loaded from a local folder. The loader stays injectable, so tests stay offline.

All new fields are strict Pydantic fields on `TokgraftBaseModel` (`extra="forbid"`).

## 4. Baseline scorecard

- `.gitignore`: add `!phase1_audit.json` right after `*_audit.json`.
- Run `tokgraft profile --benchmarks-dir benchmarks --output phase1_audit.json` on your machine and commit the result.
- Default models only (Qwen2.5-1.5B and BanglaBERT). Finding #4 (Llama, Gemma with `HF_TOKEN`) stays a separate task.

## 5. Prompt and overview updates

- `prompts/phase_1_prompt_as_code_instructions.md`: mark S3 and the S6 parts covered here as `[x]`, and add the formulas above to section 5 so the prompt stays the source of truth.
- `project-overview.md`: no change needed; it already defines both metrics as Bengali-only.

## 6. Tests (all offline, fakes only)

1. `ক্ষ।` with a fake tokenizer: checks `bengali_bytes`, `bengali_tokens` and both new scores against hand-computed values.
2. One Bengali letter split into 3 byte-fallback tokens: counts as 1 fallback character.
3. Text with Latin words and digits: those do not change the Bengali counts.
4. Pooling: overall Bengali scores equal pooled counts, not the average of slice rates.
5. Schema rejects `bengali_fallback_chars > bengali_chars`.
6. Report has `environment`, a correct SHA-256 for a temp benchmark file, and `revision` parsed from a fake snapshot path (and `None` for a local folder).
7. `.gitignore` does not ignore `phase1_audit.json` (checked with `git check-ignore` logic or a pattern test).

## 7. Done when

- `ruff check src tests`, `mypy src tests`, `pytest -v` all pass in `.venv`.
- `tokgraft profile` produces `phase1_audit.json` with the new fields, and it is committed.
- `docs/antigravity/phase1-bengali-metrics-walkthrough.md` records the commands and their output.
- A PR is open. It targets `phase-1-profiler` until PR 1 merges, so only this work shows in its diff.
