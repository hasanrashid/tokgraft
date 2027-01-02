# Walkthrough: Bengali-only metrics and a kept baseline

Date: 2027-01-02. Plan: [`phase1-bengali-metrics-plan.md`](phase1-bengali-metrics-plan.md). Branch: `phase1-bengali-metrics`, built on `phase-1-profiler`.
Closes review findings 3 and 5, and prompt suggestions S3 and S6 (except the all-families run, which is finding 4).

## What changed

| Area | Change |
|---|---|
| [`schemas.py`](../../src/tokgraft/schemas.py) | `SliceMetrics` gets `bengali_bytes`, `bengali_tokens`, `bengali_chars`, `bengali_fallback_chars` and the two Bengali-only scores, with checks that no count exceeds its total. `ModelAuditReport` gets `overall_bengali_bpt`, `overall_bengali_byte_fallback_rate` and `revision`. New `RunEnvironment`. `AuditSummary` gets `environment` and `benchmark_files`. |
| [`engine.py`](../../src/tokgraft/profiler/engine.py) | `count_bengali_metrics` maps tokens to characters through their offsets. Overall scores are pooled from counts. `load_benchmark_files` returns each file's SHA-256 from the same bytes it scores. `default_revision_resolver` reads the commit from the Hugging Face cache path, with no network call. `collect_run_environment` records versions. |
| [`cli.py`](../../src/tokgraft/cli.py) | New `BN BPT` and `BN FB %` columns and a one-line legend. |
| [`.gitignore`](../../.gitignore) | `!phase1_audit.json`, so the baseline is kept. |
| [`phase1_audit.json`](../../phase1_audit.json) | Baseline for the two default models. |
| Prompt and review | S3 and S6 marked accepted with the details as built. Findings 3 and 5 marked fixed. |

## Results

The all-text scores match the earlier uncommitted `phase1_audit.json` exactly (Qwen 7.81 / 2.55 / 67.19% / 0.00%, BanglaBERT 1.35 / 14.75 / 0.00% / 97.74%), so existing numbers did not move.

| Model | BPT (all text) | BN BPT | FB % (tokens) | BN FB % (Bengali chars) |
|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | 2.55 | 2.45 | 67.19% | 61.66% |
| csebuetnlp/banglabert | 14.75 | 15.02 | 0.00% | 0.00% |

Why Qwen's Bengali BPT is lower than its all-text BPT: many Qwen tokens hold a space plus the start of a Bengali word. They count as Bengali tokens, but the space's byte is not a Bengali byte. So the Bengali-only number is the stricter one.

Example of the character-based fallback rate: if `ক` becomes 3 byte tokens and `খ` stays whole, FB % is 3 of 4 tokens = 75%, while BN FB % is 1 of 2 letters = 50%.

## Tests added

All offline. In [`tests/test_profiler.py`](../../tests/test_profiler.py):
- `ক্ষ।`: Bengali BPT ignores the danda (9 bytes / 2 tokens = 4.5; all-text 12 / 3 = 4.0).
- A letter split into 3 byte tokens counts as 1 fallback character.
- Latin words and ASCII digits do not change Bengali counts; Bengali digit `৩` does.
- A real byte-level BPE built with `tokenizers` (no merges), to check that byte tokens carry their letter's offsets.
- Overall Bengali scores are pooled from counts (25%, where averaging slices would give 50%).
- Report holds the environment, the SHA-256 of each benchmark file and the revision.
- `default_revision_resolver` reads `snapshots/<commit>`, and returns `None` for a local folder or an empty cache.
- `.gitignore` keeps `phase1_audit.json`.
- Existing schema tests now fill the new fields and check the new limits.

## Deviations from the prompt and plan

1. The `Vocab` column was dropped from the CLI table, and `Byte-FB %` is now `FB %`, so the eight columns fit in an 80-column terminal. `vocab_size` is still in the JSON.
2. `huggingface_hub` and `sentencepiece` versions are recorded too, beyond the three S6 names.
3. The checks and the baseline were run in a Linux cloud container, not the Windows `.venv`. Library versions match the Windows `.venv` (`transformers` 5.27.1, `tokenizers` 0.23.3, `huggingface_hub` 2.9.0); Python is 3.13.18 instead of 3.12.10. The Python version is saved in the report.
4. The baseline covers the two default models only. Finding 4 (Llama, Gemma and Qwen3 with `HF_TOKEN`) stays open.

## Checks

Run on Linux, Python 3.13.18, `transformers` 5.27.1, `tokenizers` 0.23.3, `huggingface_hub` 2.9.0. Hugging Face was reachable. `HF_TOKEN` was not set.

```text
$ ruff check src tests
All checks passed!
exit=0
$ mypy src tests
Success: no issues found in 13 source files
exit=0
$ pytest -v
============================= test session starts ==============================
platform linux -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0
rootdir: <repo>
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.17.0, huggingface_hub-2.9.0, cov-7.1.0
collected 54 items

tests/test_profiler.py ......................................            [ 70%]
tests/test_scaffold.py ................                                  [100%]

============================== 54 passed in 1.49s ==============================
exit=0
$ tokgraft profile --benchmarks-dir benchmarks --output phase1_audit.json
                      tokgraft Phase 1 — Cross-Model Bengali Tokenizer Audit                       
┏━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━┓
┃ Model                 ┃ Family         ┃ Fertility ┃   BPT ┃   FB % ┃ BN BPT ┃ BN FB % ┃  CIR % ┃
┡━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━┩
│ Qwen/Qwen2.5-1.5B     │ byte_level_bpe │      7.81 │  2.55 │ 67.19% │   2.45 │  61.66% │  0.00% │
│ csebuetnlp/banglabert │ wordpiece      │      1.35 │ 14.75 │  0.00% │  15.02 │   0.00% │ 97.74% │
└───────────────────────┴────────────────┴───────────┴───────┴────────┴────────┴─────────┴────────┘
BN = Bengali text only (U+0980..U+09FF). FB %: byte-fallback tokens / all tokens. BN BPT: Bengali bytes per token that touches Bengali. BN FB %: share of Bengali characters in fallback tokens.
Note: BanglaBERT measured without its own text cleanup step

Saved audit report to phase1_audit.json
exit=0
```
